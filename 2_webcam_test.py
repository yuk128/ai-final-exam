import os
from collections import deque, Counter
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import joblib

# 1. 저장된 모델 및 라벨 경로 설정
MODEL_DIR = "saved_model"
MODEL_PATH = os.path.join(MODEL_DIR, "sign_model.pkl")
LABELS_PATH = os.path.join(MODEL_DIR, "class_names.txt")
TASK_MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")

# 2. 모델과 클래스 이름 불러오기
model = joblib.load(MODEL_PATH)
with open(LABELS_PATH, "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f.readlines()]

# 3. MediaPipe HandLandmarker 초기화
base_options = python.BaseOptions(model_asset_path=TASK_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.3
)
detector = vision.HandLandmarker.create_from_options(options)

# 손가락 뼈대 연결 선 정의 (시각화용)
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # 엄지
    (0, 5), (5, 6), (6, 7), (7, 8),        # 검지
    (5, 9), (9, 10), (10, 11), (11, 12),   # 중지
    (9, 13), (13, 14), (14, 15), (15, 16), # 약지
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # 새끼
]

def extract_normalized_landmarks(hand_landmarks):
    """학습 때와 완전히 동일한 방식으로 손목(0번) 기준 정규화"""
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])
    wrist = coords[0]
    coords = coords - wrist
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords = coords / max_val
    return coords.flatten().reshape(1, -1)

# 4. 웹캠 열기 및 떨림 방지 버퍼 초기화
cap = cv2.VideoCapture(0)
pred_history = deque(maxlen=10)  # 최근 10프레임 예측 기록 저장 (숫자를 키울수록 더 묵직하게 고정됨)

print("웹캠을 시작합니다. 종료하려면 화면을 클릭한 상태에서 'q'를 누르세요.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("웹캠 프레임을 읽을 수 없습니다.")
        break

    # 거울 모드로 좌우 반전 (보기 편하게)
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    # MediaPipe 입력용 RGB 변환
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    detection_result = detector.detect(mp_image)

    predicted_text = "No Hand"
    confidence_text = ""

    if detection_result.hand_landmarks:
        hand_landmarks = detection_result.hand_landmarks[0]

        # 1) 좌표 정규화 후 AI 모델로 예측
        features = extract_normalized_landmarks(hand_landmarks)
        probas = model.predict_proba(features)[0]
        pred_idx = np.argmax(probas)

        # 2) 최근 10프레임 다수결로 떨림 방지 (Smoothing)
        pred_history.append(pred_idx)
        stable_idx = Counter(pred_history).most_common(1)[0][0]
        stable_proba = probas[stable_idx] * 100

        predicted_text = f"Sign: {class_names[stable_idx]}"
        confidence_text = f"({stable_proba:.1f}%)"

        # 3) 화면에 손 관절 점과 뼈대 선 그리기
        points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
        for start_idx, end_idx in HAND_CONNECTIONS:
            cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)
        for pt in points:
            cv2.circle(frame, pt, 5, (0, 0, 255), -1)
    else:
        # 손이 화면에서 벗어나면 버퍼 초기화
        pred_history.clear()

    # 화면 좌측 상단에 결과 텍스트 출력
    cv2.rectangle(frame, (10, 10), (350, 70), (0, 0, 0), -1)
    cv2.putText(frame, f"{predicted_text} {confidence_text}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)

    cv2.imshow("Sign Language Recognition Test", frame)

    # 'q' 키를 누르면 종료
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
detector.close()