"""저조도 프레임 보정: 평균 밝기가 낮을 때만 감마 + CLAHE 적용 (밝은 프레임은 그대로)."""
import cv2
import numpy as np

DARK_THRESHOLD = 50          # 평균 밝기(0~255). 학습 영상은 모두 50 이상이라 영향을 받지 않는다
_LUT = np.array([((i / 255.0) ** 0.5) * 255 for i in range(256)], np.uint8)
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))


def enhance_if_dark(bgr, threshold=DARK_THRESHOLD):
    if cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).mean() >= threshold:
        return bgr
    lab = cv2.cvtColor(cv2.LUT(bgr, _LUT), cv2.COLOR_BGR2LAB)
    lab[..., 0] = _CLAHE.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
