import cv2
import numpy as np
import pytest


@pytest.fixture
def print_photo() -> np.ndarray:
    """A small synthetic 'print': textured dark half over a smooth bright half."""
    rng = np.random.default_rng(0)
    image = np.zeros((400, 300, 3), np.uint8)
    image[:200] = (40, 50, 45)
    image[:200] += rng.integers(0, 25, (200, 300, 3), dtype=np.uint8)
    image[200:] = (205, 200, 195)
    # Real photographs carry shadow detail even in bright areas; a perfectly flat
    # half would be indistinguishable from the paper margin.
    for _ in range(18):
        x, y = int(rng.integers(0, 300)), int(rng.integers(205, 395))
        cv2.circle(image, (x, y), int(rng.integers(10, 30)), (150, 150, 145), -1)
    return image


@pytest.fixture
def bed_scan(print_photo: np.ndarray) -> np.ndarray:
    """The same print laid on an empty white bed, rotated a few degrees."""
    h, w = print_photo.shape[:2]
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), 4.0, 1.0)
    cos, sin = abs(rot[0, 0]), abs(rot[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    rot[0, 2] += nw / 2 - w / 2
    rot[1, 2] += nh / 2 - h / 2
    tilted = cv2.warpAffine(print_photo, rot, (nw, nh), borderValue=(252, 252, 252))

    bed = np.full((1000, 800, 3), 252, np.uint8)
    bed[150:150 + nh, 200:200 + nw] = tilted
    return bed
