from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def encode(image: np.ndarray, suffix: str, quality: int = 95) -> bytes:
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if suffix == ".jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 6]
    ok, buffer = cv2.imencode(suffix, image, params)
    if not ok:
        raise RuntimeError(f"failed to encode {suffix}")
    return buffer.tobytes()


def write(image: np.ndarray, path: Path, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # imwrite cannot handle non-ASCII paths on Windows, so encode then write bytes.
    path.write_bytes(encode(image, path.suffix, quality))


def read(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    if not path.exists():
        return None
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)
