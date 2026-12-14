from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from ..config import MODEL_DIR

YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_FILE = "face_detection_yunet_2023mar.onnx"

# Mould over a face drags confidence down, so the usual 0.9 finds nothing here.
SCORE_THRESHOLD = 0.5
FACE_MARGIN = 0.45


def model_path(download: bool = True) -> Path | None:
    target = MODEL_DIR / YUNET_FILE
    if target.exists():
        return target
    if not download:
        return None

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(YUNET_URL, timeout=30) as response:
            data = response.read()
    except Exception:
        return None
    if len(data) < 10_000:
        return None
    target.write_bytes(data)
    return target


def find_faces(image: np.ndarray, download: bool = True) -> list[tuple[int, int, int, int]]:
    path = model_path(download=download)
    if path is None:
        return []

    height, width = image.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(path), "", (width, height), score_threshold=SCORE_THRESHOLD)
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None:
        return []

    boxes = []
    for face in faces:
        x, y, w, h = (int(round(v)) for v in face[:4])
        boxes.append((max(0, x), max(0, y), min(width, x + w), min(height, y + h)))
    return boxes


def protect_mask(image: np.ndarray, margin: float = FACE_MARGIN, download: bool = True) -> np.ndarray:
    """White where a learned inpainter must not paint, seeded from detected faces.

    LaMa replaces rather than restores, so a masked face comes back as a stranger.
    Faces are kept whole here and handed to a face model later instead.
    """
    height, width = image.shape[:2]
    mask = np.zeros((height, width), np.uint8)

    for x0, y0, x1, y1 in find_faces(image, download=download):
        pad_x = int((x1 - x0) * margin)
        pad_y = int((y1 - y0) * margin)
        cv2.rectangle(
            mask,
            (max(0, x0 - pad_x), max(0, y0 - pad_y)),
            (min(width, x1 + pad_x), min(height, y1 + pad_y)),
            255,
            -1,
        )
    return mask
