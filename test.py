"""
카메라 없이 테스트시 사용할수 있습니다.
촬영한 손모양을 img폴더에 추가후 실행하면 됩니다.
"""
import argparse
import sys
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE = Path(__file__).resolve().parent
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args():
    p = argparse.ArgumentParser(description="img 폴더 이미지의 지문자 인식 결과를 출력")
    p.add_argument("--dir", default=str(BASE / "img"), help="이미지 폴더 (기본: img)")
    p.add_argument("--model", default=str(BASE / "saved_model" / "handmodel2.pkl"),
                   help="분류 모델 경로 (기본: saved_model/handmodel2.pkl)")
    p.add_argument("--landmarker", default=str(BASE / "saved_model" / "hand_landmarker.task"),
                   help="MediaPipe 모델 경로")
    p.add_argument("--classes", default=str(BASE / "saved_model" / "class_names.txt"),
                   help="클래스 이름 파일 (한 줄에 글자 하나)")
    return p.parse_args()


def read_image(path: Path):
    """한글 경로에서도 읽히도록 cv2.imread 대신 imdecode를 사용한다."""
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def create_landmarker(task_path: str):
    # 경로에 한글이 있어도 되도록 파일 내용을 직접 읽어 전달한다.
    with open(task_path, "rb") as f:
        buf = f.read()
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_buffer=buf),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,  # 학습 때와 동일한 값
    )
    return vision.HandLandmarker.create_from_options(options)


def extract_features(landmarker, bgr):
    """이미지에서 63차원 정규화 벡터를 만든다. 손을 못 찾으면 None."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = landmarker.detect(mp_img)
    if not result.hand_landmarks:
        return None
    pts = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]], dtype=np.float32)
    pts -= pts[0]                      # 손목(0번)을 원점으로
    scale = np.abs(pts).max()
    if scale > 0:
        pts /= scale                   # -1 ~ 1 범위로 정규화
    return pts.flatten().reshape(1, -1)


def label_of(cls, class_names):
    """model.classes_의 값을 알파벳 문자열로 바꾼다."""
    if isinstance(cls, (int, np.integer)):
        return class_names[int(cls)]
    return str(cls)


def main():
    args = parse_args()
    img_dir = Path(args.dir)

    if not img_dir.is_dir():
        sys.exit(f"[오류] 이미지 폴더를 찾을 수 없습니다: {img_dir}")
    for label, p in (("모델", args.model), ("랜드마크 모델", args.landmarker),
                     ("클래스 이름", args.classes)):
        if not Path(p).exists():
            sys.exit(f"[오류] {label} 파일이 없습니다: {p}")

    files = sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMAGE_EXTS)
    if not files:
        sys.exit(f"[오류] {img_dir} 안에 이미지 파일이 없습니다.")

    model = joblib.load(args.model)
    class_names = [l.strip() for l in Path(args.classes).read_text(encoding="utf-8").splitlines()
                   if l.strip()]
    landmarker = create_landmarker(args.landmarker)

    print(f"모델: {Path(args.model).name} | 이미지 폴더: {img_dir} | 이미지 {len(files)}장")
    print("-" * 72)

    detected = 0
    for f in files:
        bgr = read_image(f)
        if bgr is None:
            print(f"{f.name:<24} 이미지를 읽을 수 없음")
            continue

        vec = extract_features(landmarker, bgr)
        if vec is None:
            print(f"{f.name:<24} 손을 검출하지 못함")
            continue
        detected += 1

        proba = model.predict_proba(vec)[0]
        best = int(np.argmax(proba))
        name = label_of(model.classes_[best], class_names)
        print(f"{f.name:<24} 예측: {name} ({proba[best] * 100:5.1f}%)")

    print("-" * 72)
    print(f"전체 {len(files)}장 | 손 검출 {detected}장 | 검출 실패 {len(files) - detected}장")


if __name__ == "__main__":
    main()