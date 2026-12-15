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


def correct_fade(image: np.ndarray, low: float = 0.5, high: float = 99.5,
                 ignore: np.ndarray | None = None, cast_strength: float = 0.7) -> np.ndarray:
    """Undo fading and the colour cast, separately, so neither disturbs the other.

    Stretching each RGB channel to its own full range is what a scanner's "auto
    colour" does, and on a mould-damaged print it is wrong three times over: the
    stains sit at both ends of the histogram, so they and not the picture decide
    the limits; forcing all three channels to one range swings a blue cast
    straight through neutral into pink; and the per-channel gains pull colours
    apart, which makes the mould louder than the photograph.

    Brightness and colour are therefore handled apart, in Lab. Lightness is
    stretched to recover the fade. The cast is removed by shifting the colour
    axes toward neutral, which cannot overshoot and leaves saturation alone.
    Damaged pixels are excluded from both measurements.
    """
    kept = None if ignore is None else np.equal(ignore, 0)
    if kept is not None and kept.sum() < 0.05 * kept.size:
        kept = None  # too little left to measure; fall back to the whole frame

    lightness, green_red, blue_yellow = cv2.split(
        cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
    )
    sample = (lambda plane: plane[kept] if kept is not None else plane)

    lo, hi = np.percentile(sample(lightness), (low, high))
    if hi - lo >= 1.0:
        lightness = (lightness - lo) * (255.0 / (hi - lo))

    for plane in (green_red, blue_yellow):
        # 128 is neutral on both axes; the median of the surviving picture is
        # where the cast has put it.
        plane -= (float(np.median(sample(plane))) - 128.0) * cast_strength

    merged = cv2.merge([np.clip(p, 0, 255).astype(np.uint8)
                        for p in (lightness, green_red, blue_yellow)])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def local_contrast(image: np.ndarray, clip: float = 2.0) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(lightness), a, b)), cv2.COLOR_LAB2BGR)


def sharpen(image: np.ndarray, amount: float = 0.6, radius: int = 3) -> np.ndarray:
    blurred = cv2.GaussianBlur(image, (2 * radius + 1, 2 * radius + 1), 0)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
