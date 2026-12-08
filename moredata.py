import os
import re
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

# ------------------------------------------------------------
# 추가 학습용 손모양 사진 촬영 프로그램
#
# - 화면 중앙의 사각형 안쪽만 잘라서 저장합니다.
# - m / n / t 키를 누르면 해당 알파벳 폴더에 M1.jpg, M2.jpg ... 형태로 저장됩니다.
# - 손이 검출되지 않으면(박스가 빨간색) 저장하지 않습니다.
# - 종료: ESC 또는 q
#
# 평가용 사진을 따로 찍고 싶으면 SAVE_ROOT 를 바꿔서 실행하세요.
#   학습용: dataset/customdata
#   평가용: dataset/customdata_test
# ------------------------------------------------------------

# 실행 위치와 상관없이 이 파일이 있는 폴더를 기준으로 동작하게 고정
# (MediaPipe는 한글이 포함된 절대경로의 모델 파일을 열지 못하므로 상대경로를 사용)
os.chdir(os.path.dirname(os.path.abspath(__file__)))
SAVE_ROOT = os.path.join("dataset", "customdata")
TASK_MODEL_PATH = os.path.join("saved_model", "hand_landmarker.task")

LETTERS = ["M", "N", "T"]   # 촬영할 알파벳
BOX_RATIO = 0.5             # 화면 짧은 변 대비 박스 크기 (줄이려면 값을 낮추세요)
COOLDOWN_SEC = 0.3          # 키를 꾹 눌렀을 때 연속 저장 방지

# 1. 저장 폴더 준비
for letter in LETTERS:
    os.makedirs(os.path.join(SAVE_ROOT, letter), exist_ok=True)


def next_filename(letter):
    """폴더 안의 기존 파일을 보고 다음 번호 파일명 반환 (M1.jpg, M2.jpg ...)"""
    folder = os.path.join(SAVE_ROOT, letter)
    pattern = re.compile(rf"^{letter}(\d+)\.jpg$", re.IGNORECASE)
    numbers = []
    for name in os.listdir(folder):
        m = pattern.match(name)
        if m:
            numbers.append(int(m.group(1)))
    next_num = max(numbers) + 1 if numbers else 1
    return os.path.join(folder, f"{letter}{next_num}.jpg")


def count_images(letter):
    folder = os.path.join(SAVE_ROOT, letter)
    return len([f for f in os.listdir(folder) if f.lower().endswith(".jpg")])


def save_image(path, image_bgr):
    """한글 경로에서도 저장되도록 imencode + tofile 사용"""
    ok, buf = cv2.imencode(".jpg", image_bgr)
    if ok:
        buf.tofile(path)
    return ok


# 2. MediaPipe 초기화 (학습/웹캠과 동일한 설정)
base_options = python.BaseOptions(model_asset_path=TASK_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.3
)
detector = vision.HandLandmarker.create_from_options(options)

# 3. 웹캠 시작
cap = cv2.VideoCapture(0)
last_save_time = 0.0
message = ""
message_until = 0.0

print(f"저장 위치: {SAVE_ROOT}")
print("키 안내: m / n / t = 촬영, ESC 또는 q = 종료")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("웹캠 프레임을 읽을 수 없습니다.")
        break

    # 거울 모드 (실시간 인식 때와 같은 방향으로 저장)
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # 중앙 정사각형 박스 좌표
    side = int(min(h, w) * BOX_RATIO)
    x1 = (w - side) // 2
    y1 = (h - side) // 2
    x2, y2 = x1 + side, y1 + side

    # 박스 안쪽만 잘라서 손 검출 (저장될 이미지와 동일한 입력)
    crop = frame[y1:y2, x1:x2].copy()
    crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)
    result = detector.detect(mp_image)
    hand_found = bool(result.hand_landmarks)

    # 화면 표시 (저장되는 crop에는 그림이 들어가지 않음)
    display = frame.copy()
    box_color = (0, 255, 0) if hand_found else (0, 0, 255)
    cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 3)

    if hand_found:
        pts = [(int(lm.x * side) + x1, int(lm.y * side) + y1)
               for lm in result.hand_landmarks[0]]
        for pt in pts:
            cv2.circle(display, pt, 4, (0, 0, 255), -1)

    # 상단 정보창
    cv2.rectangle(display, (10, 10), (w - 10, 80), (0, 0, 0), -1)
    counts = "  ".join(f"{l}:{count_images(l)}" for l in LETTERS)
    cv2.putText(display, f"Saved  {counts}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(display, "Press m / n / t to capture   (ESC: quit)", (20, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    # 저장 결과 메시지
    if time.time() < message_until:
        cv2.putText(display, message, (x1, y2 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    elif not hand_found:
        cv2.putText(display, "No hand in box", (x1, y2 + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    cv2.imshow("More Data Capture", display)

    key = cv2.waitKey(1) & 0xFF
    if key == 27 or key == ord('q'):   # ESC 또는 q
        break

    if key != 255:
        letter = chr(key).upper()
        if letter in LETTERS:
            now = time.time()
            if now - last_save_time < COOLDOWN_SEC:
                continue
            if not hand_found:
                message = f"{letter}: not saved (no hand)"
                message_until = now + 1.0
            else:
                path = next_filename(letter)
                if save_image(path, crop):
                    last_save_time = now
                    message = f"Saved {os.path.basename(path)}"
                    message_until = now + 1.0
                    print(f"저장: {path}")
                else:
                    message = "Save failed"
                    message_until = now + 1.0

cap.release()
cv2.destroyAllWindows()
detector.close()

print("\n촬영 종료. 현재 장수:")
for letter in LETTERS:
    print(f"  {letter}: {count_images(letter)}장")