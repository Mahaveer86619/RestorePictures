from __future__ import annotations

import cv2
import numpy as np

MIN_AREA_RATIO = 0.01
INSET_RATIO = 0.004


def _background_mask(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # With the lid shut the empty bed scans as near-white, so anything darker is content.
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)

    span = max(image.shape[:2])
    kernel_size = max(3, (span // 100) | 1)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)


def _rectify(image: np.ndarray, rect) -> np.ndarray:
    box = cv2.boxPoints(rect).astype(np.float32)
    width, height = rect[1]
    if width < 1 or height < 1:
        return image

    ordered = box[np.argsort(np.arctan2(*(box - box.mean(axis=0)).T[::-1]))]
    target_w, target_h = int(round(width)), int(round(height))
    destination = np.array(
        [[0, 0], [target_w - 1, 0], [target_w - 1, target_h - 1], [0, target_h - 1]],
        dtype=np.float32,
    )

    # boxPoints starts at the lowest point, so align the source corners to the same winding.
    start = np.argmin(ordered.sum(axis=1))
    ordered = np.roll(ordered, -start, axis=0)

    matrix = cv2.getPerspectiveTransform(ordered, destination)
    warped = cv2.warpPerspective(image, matrix, (target_w, target_h), flags=cv2.INTER_LANCZOS4)

    if warped.shape[0] > warped.shape[1] and width > height:
        warped = cv2.rotate(warped, cv2.ROTATE_90_CLOCKWISE)
    return warped


def _inset(image: np.ndarray) -> np.ndarray:
    pad = int(round(min(image.shape[:2]) * INSET_RATIO))
    if pad <= 0:
        return image
    return image[pad:-pad, pad:-pad]


def find_photos(image: np.ndarray, min_area_ratio: float = MIN_AREA_RATIO) -> list[np.ndarray]:
    """Locate each photo on a flatbed scan and return it deskewed and cropped."""
    mask = _background_mask(image)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    page_area = image.shape[0] * image.shape[1]
    found = []
    for contour in contours:
        if cv2.contourArea(contour) < page_area * min_area_ratio:
            continue
        cropped = _inset(_rectify(image, cv2.minAreaRect(contour)))
        if cropped.size:
            found.append(cropped)

    found.sort(key=lambda a: a.shape[0] * a.shape[1], reverse=True)
    return found
