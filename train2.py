import os
import re
import sys
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------
# 재학습 프로그램 (Kaggle 데이터 + 직접 촬영한 사진)
#
# - Kaggle 데이터를 더 촘촘한 간격으로 추출 (기본 3장 간격, 클래스당 최대 1000장)
# - dataset/customdata/M|N|T 사진 중 번호 1~40 = 학습용, 41 이상 = 평가용
# - 내 사진을 K배 복제해서 학습 비중을 높임 (K 를 바꿔가며 비교)
# - 결과 모델: saved_model/handmodel2.pkl  (기존 sign_model.pkl 은 건드리지 않음)
# ------------------------------------------------------------

# 한글 경로 문제 방지: 이 파일이 있는 폴더로 이동 후 상대경로만 사용
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# 1. 설정
DATA_DIR = os.path.join("dataset", "asl_alphabet_train", "asl_alphabet_train")
CUSTOM_DIR = os.path.join("dataset", "customdata")
MODEL_DIR = "saved_model"
TASK_MODEL_PATH = os.path.join(MODEL_DIR, "hand_landmarker.task")
OLD_MODEL_PATH = os.path.join(MODEL_DIR, "sign_model.pkl")
NEW_MODEL_PATH = os.path.join(MODEL_DIR, "handmodel2.pkl")

TARGET_CLASSES = [chr(i) for i in range(ord('A'), ord('Z') + 1)]
STEP_INTERVAL = 3             # 기존 10 -> 3 (더 많은 데이터)
MAX_IMAGES_PER_CLASS = 1000   # 클래스당 최대 사용 장수
TRAIN_MAX_NUM = 40            # 내 사진: 번호 40 이하 = 학습용, 41 이상 = 평가용

K_LIST = [0, 5, 10]           # 내 사진 복제 배수 (0 = 내 사진을 쓰지 않은 비교용)
K_FINAL = 5                   # 이 값으로 학습한 모델을 handmodel2.pkl 로 저장

FEATURE_CACHE = os.path.join(
    MODEL_DIR, f"kaggle_features_step{STEP_INTERVAL}_max{MAX_IMAGES_PER_CLASS}.npz"
)
FILE_PATTERN = re.compile(r"^([A-Za-z])(\d+)\.(jpg|jpeg|png)$", re.IGNORECASE)

assert K_FINAL in K_LIST, "K_FINAL 은 K_LIST 안에 있어야 합니다."
os.makedirs(MODEL_DIR, exist_ok=True)

# 2. MediaPipe 초기화 (기존과 동일한 설정)
base_options = python.BaseOptions(model_asset_path=TASK_MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.3
)
detector = vision.HandLandmarker.create_from_options(options)


def load_image(path):
    """한글 경로에서도 읽히도록 fromfile + imdecode 사용"""
    img_array = np.fromfile(path, np.uint8)
    return cv2.imdecode(img_array, cv2.IMREAD_COLOR)


def extract_landmarks(image_bgr):
    """손목 기준 정규화한 63차원 벡터(원본, 좌우반전) 반환. 손이 없으면 (None, None)"""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    result = detector.detect(mp_image)
    if not result.hand_landmarks:
        return None, None

    coords = np.array([[lm.x, lm.y, lm.z] for lm in result.hand_landmarks[0]])
    coords = coords - coords[0]
    max_val = np.max(np.abs(coords))
    if max_val > 0:
        coords = coords / max_val

    flipped = coords.copy()
    flipped[:, 0] = -flipped[:, 0]
    return coords.flatten(), flipped.flatten()


# 3. Kaggle 데이터 좌표 추출 (한 번 뽑으면 캐시 파일로 저장)
def build_kaggle_features():
    if os.path.exists(FEATURE_CACHE):
        data = np.load(FEATURE_CACHE)
        print(f"저장된 Kaggle 좌표를 불러왔습니다: {FEATURE_CACHE}")
        return data["orig"], data["flip"], data["y"]

    print(f"Kaggle 데이터 추출 시작 ({STEP_INTERVAL}장 간격, 클래스당 최대 {MAX_IMAGES_PER_CLASS}장)")
    print("시간이 몇 분 걸릴 수 있습니다. 한 번 추출하면 다음부터는 바로 불러옵니다.\n")

    origs, flips, ys = [], [], []
    for idx, class_name in enumerate(TARGET_CLASSES):
        class_path = os.path.join(DATA_DIR, class_name)
        all_files = sorted(os.listdir(class_path))
        img_files = all_files[::STEP_INTERVAL][:MAX_IMAGES_PER_CLASS]

        valid = 0
        for img_name in img_files:
            img = load_image(os.path.join(class_path, img_name))
            if img is None:
                continue
            orig, flip = extract_landmarks(img)
            if orig is not None:
                origs.append(orig)
                flips.append(flip)
                ys.append(idx)
                valid += 1
        print(f" [{idx+1:2d}/26] '{class_name}': {len(img_files)}장 중 {valid}장 인식")

    origs, flips, ys = np.array(origs), np.array(flips), np.array(ys)
    np.savez(FEATURE_CACHE, orig=origs, flip=flips, y=ys)
    print(f"\n좌표 저장 완료: {FEATURE_CACHE}")
    return origs, flips, ys


# 4. 내 사진 불러오기 (번호로 학습용/평가용 분리)
def load_custom():
    if not os.path.isdir(CUSTOM_DIR):
        print(f"내 사진 폴더가 없습니다: {CUSTOM_DIR}")
        sys.exit(1)

    tr_o, tr_f, tr_y = [], [], []
    te_x, te_y, te_names = [], [], []
    undetected = []

    for folder in sorted(os.listdir(CUSTOM_DIR)):
        folder_path = os.path.join(CUSTOM_DIR, folder)
        letter = folder.upper()
        if not os.path.isdir(folder_path):
            continue
        if letter not in TARGET_CLASSES:
            print(f"  (건너뜀) 알파벳 폴더가 아님: {folder}")
            continue
        label = TARGET_CLASSES.index(letter)

        for fname in sorted(os.listdir(folder_path)):
            m = FILE_PATTERN.match(fname)
            if not m:
                continue
            num = int(m.group(2))
            img = load_image(os.path.join(folder_path, fname))
            if img is None:
                continue
            orig, flip = extract_landmarks(img)
            if orig is None:
                undetected.append(f"{letter}/{fname}")
                continue

            if num <= TRAIN_MAX_NUM:
                tr_o.append(orig)
                tr_f.append(flip)
                tr_y.append(label)
            else:
                te_x.append(orig)
                te_y.append(label)
                te_names.append(f"{letter}{num}")

    if undetected:
        print(f"  손 미검출로 제외된 내 사진 {len(undetected)}장: {', '.join(undetected)}")

    return (np.array(tr_o), np.array(tr_f), np.array(tr_y),
            np.array(te_x), np.array(te_y), te_names)


# 5. 평가 도구
def report_custom(model, title):
    """내 평가용 사진 결과 출력, 정확도 반환"""
    pred = model.predict(X_ctest)
    acc = np.mean(pred == y_ctest) * 100
    print(f"\n[{title}] 내 평가용 사진 정확도: {acc:.1f}% ({int(np.sum(pred == y_ctest))}/{len(y_ctest)})")
    for label in sorted(set(y_ctest)):
        mask = y_ctest == label
        ok = int(np.sum(pred[mask] == label))
        wrong = [TARGET_CLASSES[p] for p in pred[mask] if p != label]
        wrong_text = ""
        if wrong:
            counts = {}
            for w in wrong:
                counts[w] = counts.get(w, 0) + 1
            wrong_text = "  오인식: " + ", ".join(f"{k}x{v}" for k, v in counts.items())
        print(f"   {TARGET_CLASSES[label]}: {ok}/{int(mask.sum())}{wrong_text}")
    return acc


def report_kaggle_per_class(model):
    pred = model.predict(Xk_test)
    line = []
    for label, name in enumerate(TARGET_CLASSES):
        mask = yk_test == label
        if mask.sum() > 0:
            line.append(f"{name}:{np.mean(pred[mask] == label) * 100:.0f}")
    print("   클래스별 정확도(%) " + " ".join(line))


# ============================================================
# 실행
# ============================================================
orig_k, flip_k, y_k = build_kaggle_features()

print("\n내 사진 불러오는 중...")
Xc_o, Xc_f, yc, X_ctest, y_ctest, ctest_names = load_custom()
detector.close()

if len(yc) == 0 or len(y_ctest) == 0:
    print("내 사진의 학습용 또는 평가용 데이터가 비어 있습니다. 폴더와 파일 번호를 확인하세요.")
    sys.exit(1)

X_ctrain = np.vstack([Xc_o, Xc_f])
y_ctrain = np.concatenate([yc, yc])

# Kaggle 데이터는 '이미지 단위'로 80:20 분할 (원본과 반전본이 서로 다른 쪽에 들어가지 않도록)
idx_all = np.arange(len(y_k))
tr_idx, te_idx = train_test_split(idx_all, test_size=0.2, random_state=42, stratify=y_k)
Xk_train = np.vstack([orig_k[tr_idx], flip_k[tr_idx]])
yk_train = np.concatenate([y_k[tr_idx], y_k[tr_idx]])
Xk_test = np.vstack([orig_k[te_idx], flip_k[te_idx]])
yk_test = np.concatenate([y_k[te_idx], y_k[te_idx]])

print("\n===== 데이터 구성 =====")
print(f"Kaggle 학습용 : {len(yk_train)}개 (반전 포함)")
print(f"Kaggle 평가용 : {len(yk_test)}개")
print(f"내 사진 학습용: 원본 {len(yc)}장 -> 반전 포함 {len(y_ctrain)}개")
print(f"내 사진 평가용: {len(y_ctest)}장 ({', '.join(ctest_names)})")

# 기존 모델(sign_model.pkl)의 내 사진 평가 결과 (비교 기준)
old_acc = None
if os.path.exists(OLD_MODEL_PATH):
    old_model = joblib.load(OLD_MODEL_PATH)
    old_acc = report_custom(old_model, "기존 모델 sign_model.pkl")
else:
    print(f"\n(기존 모델이 없어 비교를 건너뜁니다: {OLD_MODEL_PATH})")

# K 값별 학습
results = []
trained = {}
for k in K_LIST:
    X_train = np.vstack([Xk_train, np.tile(X_ctrain, (k, 1))])
    y_train = np.concatenate([yk_train, np.tile(y_ctrain, k)])

    print(f"\n===== 학습: 내 사진 {k}배 복제 (총 {len(y_train)}개) =====")
    model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=42)
    model.fit(X_train, y_train)

    kaggle_acc = np.mean(model.predict(Xk_test) == yk_test) * 100
    print(f"Kaggle 평가용 정확도: {kaggle_acc:.2f}%")
    report_kaggle_per_class(model)
    custom_acc = report_custom(model, f"K={k}")

    results.append((k, kaggle_acc, custom_acc))
    trained[k] = model

# 요약 표
print("\n===== 요약 (보고서 표용) =====")
print(f"{'내 사진 복제 배수':<18}{'Kaggle 평가':>14}{'내 사진 평가':>16}")
if old_acc is not None:
    print(f"{'기존 모델':<18}{'-':>14}{old_acc:>15.1f}%")
for k, kaggle_acc, custom_acc in results:
    label = f"K={k}" + (" (내 사진 없음)" if k == 0 else "")
    print(f"{label:<18}{kaggle_acc:>13.2f}%{custom_acc:>15.1f}%")

# 최종 모델 저장
joblib.dump(trained[K_FINAL], NEW_MODEL_PATH)
print(f"\nK={K_FINAL} 모델을 저장했습니다: {NEW_MODEL_PATH}")
print("webcam.py 의 모델 경로를 handmodel2.pkl 로 바꾸면 새 모델을 확인할 수 있습니다.")