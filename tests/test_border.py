import cv2
import numpy as np

from restorepictures.analysis import border


def _print_on_paper(content, pad=60):
    h, w = content.shape[:2]
    page = np.full((h + 2 * pad, w + 2 * pad, 3), 238, np.uint8)
    page[pad:pad + h, pad:pad + w] = content
    return page


def test_paper_border_is_found(print_photo):
    page = _print_on_paper(print_photo, pad=60)
    left, top, right, bottom = border.find_content(page)
    assert abs(left - 60) <= 6 and abs(top - 60) <= 6
    assert abs(right - (60 + print_photo.shape[1])) <= 6


def test_image_without_border_is_left_alone(print_photo):
    left, top, right, bottom = border.find_content(print_photo)
    assert (left, top, right, bottom) == (0, 0, print_photo.shape[1], print_photo.shape[0])


def test_bright_textured_content_is_mostly_kept():
    """Guards the failure that would cut sunlit floor off the bottom of a photograph.

    Trimming a few flat edge rows is tolerable; losing a meaningful slice is not.
    """
    rng = np.random.default_rng(3)
    floor = np.full((400, 300, 3), 215, np.uint8)
    for _ in range(40):
        x, y = rng.integers(0, 280), rng.integers(0, 380)
        cv2.circle(floor, (int(x), int(y)), int(rng.integers(8, 26)), (120, 125, 130), -1)

    left, top, right, bottom = border.find_content(floor)
    kept = (right - left) * (bottom - top) / (300 * 400)
    assert kept > 0.85, f"trimmed too much, kept only {kept:.0%}"


def test_trim_never_returns_an_empty_image(print_photo):
    out, box = border.trim(print_photo)
    assert out.size > 0
    assert out.shape[0] > 10 and out.shape[1] > 10
