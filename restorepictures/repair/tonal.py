from __future__ import annotations

import cv2
import numpy as np


def remove_dust(image: np.ndarray, strength: int = 3) -> np.ndarray:
    """Inpaint scanner dust and fine scratches found by median deviation."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    median = cv2.medianBlur(gray, 2 * strength + 1)
    deviation = cv2.absdiff(gray, median)

    threshold = float(deviation.mean() + 4.0 * deviation.std())
    _, spots = cv2.threshold(deviation, threshold, 255, cv2.THRESH_BINARY)
    spots = cv2.dilate(spots, np.ones((3, 3), np.uint8))

    if not spots.any():
        return image
    return cv2.inpaint(image, spots, 3, cv2.INPAINT_TELEA)


def denoise(image: np.ndarray, strength: int = 5) -> np.ndarray:
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)


def correct_fade(image: np.ndarray, low: float = 0.5, high: float = 99.5) -> np.ndarray:
    """Stretch each channel to full range, undoing fading and colour casts together."""
    out = np.empty_like(image, dtype=np.float32)
    for channel in range(3):
        plane = image[:, :, channel].astype(np.float32)
        lo, hi = np.percentile(plane, (low, high))
        if hi - lo < 1.0:
            out[:, :, channel] = plane
            continue
        out[:, :, channel] = (plane - lo) * (255.0 / (hi - lo))
    return np.clip(out, 0, 255).astype(np.uint8)


def local_contrast(image: np.ndarray, clip: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(lightness), a, b)), cv2.COLOR_LAB2BGR)


def sharpen(image: np.ndarray, amount: float = 0.6, radius: int = 3) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (2 * radius + 1, 2 * radius + 1), 0)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
