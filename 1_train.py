import os
import urllib.request
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# 1. 경로 및 학습 설정
DATA_DIR = os.path.join("dataset", "asl_alphabet_train", "asl_alphabet_train")
MODEL_DIR = "saved_model"
TARGET_CLASSES = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
STEP_INTERVAL = 10           # 10장마다 하나씩 추출
MAX_IMAGES_PER_CLASS = 300   # 클래스당 총 300장 사용

os.makedirs(MODEL_DIR, exist_ok=True)

# 2. MediaPipe HandLandmarker 초기화
TASK_MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
if not os.path.exists(TASK_MODEL_PATH):
    print("MediaPipe 손 인식 모델 다운로드 중...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
    urllib.request.urlretrieve(url, TASK_MODEL_PATH)

base_options = python.BaseOptions(model_asset_path=TASK_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.3
)
detector = vision.HandLandmarker.create_from_options(options)

def extract_normalized_landmarks(image_bgr):
    """손 관절 21개 좌표를 추출하고 원본 + 좌우반전(거울모드 대응) 좌표 반환"""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    
    detection_result = detector.detect(mp_image)
    if not detection_result.hand_landmarks:
        return None, None
    
    hand_landmarks = detection_result.hand_landmarks[0]
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks])
    
    # 손목 원점 이동 및 최대 거리 스케일 정규화
    coords = coords - coords[0]
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords = coords / max_val
        
    flipped_coords = coords.copy()
    flipped_coords[:, 0] = -flipped_coords[:, 0]
    
    return coords.flatten(), flipped_coords.flatten()

# 3. 10장마다 하나씩 총 300장 추출
X = []
y = []

print(f"{STEP_INTERVAL}장 간격으로 클래스당 {MAX_IMAGES_PER_CLASS}장 데이터 추출 시작...")

for idx, class_name in enumerate(TARGET_CLASSES):
    class_path = os.path.join(DATA_DIR, class_name)
    all_files = sorted(os.listdir(class_path))
    img_files = all_files[::STEP_INTERVAL][:MAX_IMAGES_PER_CLASS]
    
    valid_count = 0
    for img_name in img_files:
        img_path = os.path.join(class_path, img_name)
        img_array = np.fromfile(img_path, np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if img is None:
            continue
            
        orig_lm, flip_lm = extract_normalized_landmarks(img)
        if orig_lm is not None:
            X.append(orig_lm)
            y.append(idx)
            X.append(flip_lm)
            y.append(idx)
            valid_count += 1
            
    print(f" [{idx+1:2d}/26] '{class_name}' 완료: {len(img_files)}장 중 {valid_count}장 인식 (증강 포함 {valid_count*2}개)")

detector.close()

X = np.array(X)
y = np.array(y)

# 4. 신경망(MLP) 모델 학습
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"\n총 {len(X)}개 샘플로 신경망(MLP) 모델 학습 중...")
model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"최종 테스트 정확도: {acc * 100:.2f}%")

# 5. 모델 및 라벨 저장
joblib.dump(model, os.path.join(MODEL_DIR, "sign_model.pkl"))
with open(os.path.join(MODEL_DIR, "class_names.txt"), "w", encoding="utf-8") as f:
    for name in TARGET_CLASSES:
        f.write(name + "\n")

print("\n모델 저장 완료! 바로 기존 2_webcam_test.py를 실행해 보세요.")