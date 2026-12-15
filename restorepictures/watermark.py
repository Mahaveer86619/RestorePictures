from __future__ import annotations

import numpy as np

from . import remote

# Gemini stamps a four-pointed sparkle into the bottom-right corner. Measured
# across its output it lands roughly 9-11% of the width in from the right edge
# and 12-15% of the height up from the bottom, and is about 40px across on a
# 1250px frame. The box below covers that spread with room to spare rather than
# trying to find the mark: it is faint over a light background and detection
# there is far less reliable than inpainting a corner that is usually scenery.
LEFT, RIGHT = 0.19, 0.02
TOP, BOTTOM = 0.22, 0.03


def box(shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """The corner to repaint, as x0, y0, x1, y1."""
    height, width = shape[:2]
    return (
        int(width * (1 - LEFT)), int(height * (1 - TOP)),
        int(width * (1 - RIGHT)), int(height * (1 - BOTTOM)),
    )


def mask_for(image: np.ndarray) -> np.ndarray:
    mask = np.zeros(image.shape[:2], np.uint8)
    x0, y0, x1, y1 = box(image.shape[:2])
    mask[y0:y1, x0:x1] = 255
    return mask


def remove(image: np.ndarray, inpaint_url: str) -> np.ndarray:
    """Repaint the corner the watermark sits in.

    This is the one job LaMa is unambiguously good at: a small hole with plenty
    of surrounding context, which is the opposite of the large mould regions it
    only ever smeared.
    """
    return remote.inpaint(inpaint_url, image, mask_for(image))
