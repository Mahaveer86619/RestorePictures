from __future__ import annotations

import cv2
import numpy as np

PAPER_LIGHTNESS = 185
PAPER_CHROMA = 32
PAPER_FRACTION = 0.6
PAPER_FLATNESS = 16.0
MAX_TRIM = 0.18


def _planes(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    chroma = np.hypot(a.astype(np.float32) - 128.0, b.astype(np.float32) - 128.0)
    return lightness, chroma


def _is_paper(line_l: np.ndarray, line_c: np.ndarray) -> bool:
    """Bright and neutral is not enough: sunlit concrete is both.

    Unexposed paper is also flat, while any real subject carries shadow detail,
    so the standard deviation along the line is what separates them.
    """
    bright = np.logical_and(np.greater(line_l, PAPER_LIGHTNESS), np.less(line_c, PAPER_CHROMA))
    if bright.mean() <= PAPER_FRACTION:
        return False
    return float(line_l.std()) < PAPER_FLATNESS


def find_content(image: np.ndarray) -> tuple[int, int, int, int]:
    """Box of actual photograph, excluding the print's paper border."""
    lightness, chroma = _planes(image)
    height, width = lightness.shape
    limit_y, limit_x = int(height * MAX_TRIM), int(width * MAX_TRIM)

    top = 0
    while top < limit_y and _is_paper(lightness[top], chroma[top]):
        top += 1
    bottom = height
    while bottom > height - limit_y and _is_paper(lightness[bottom - 1], chroma[bottom - 1]):
        bottom -= 1
    left = 0
    while left < limit_x and _is_paper(lightness[:, left], chroma[:, left]):
        left += 1
    right = width
    while right > width - limit_x and _is_paper(lightness[:, right - 1], chroma[:, right - 1]):
        right -= 1

    if right - left < width * 0.5 or bottom - top < height * 0.5:
        return 0, 0, width, height
    return left, top, right, bottom


def trim(image: np.ndarray, extra: int = 0) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    left, top, right, bottom = find_content(image)
    left, top = left + extra, top + extra
    right, bottom = right - extra, bottom - extra
    if right - left < 10 or bottom - top < 10:
        return image, (0, 0, image.shape[1], image.shape[0])
    return image[top:bottom, left:right], (left, top, right, bottom)
