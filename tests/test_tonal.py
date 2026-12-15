import cv2
import numpy as np

from restorepictures.repair import tonal


def cast(image: np.ndarray) -> float:
    """How far from neutral the picture sits: positive is pink, negative blue."""
    return float(image[:, :, 2].mean()) - float(image[:, :, 0].mean())


def saturation(image: np.ndarray) -> float:
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1].mean())


def blue_cast_print(rng=None) -> np.ndarray:
    rng = rng or np.random.default_rng(1)
    image = rng.integers(70, 180, (240, 320, 3), dtype=np.uint8)
    image[:, :, 0] = np.clip(image[:, :, 0].astype(int) + 30, 0, 255)  # blue up
    image[:, :, 2] = np.clip(image[:, :, 2].astype(int) - 20, 0, 255)  # red down
    return image


def test_a_cast_is_pulled_toward_neutral_not_through_it():
    image = blue_cast_print()
    before = cast(image)
    assert before < -20

    after = cast(tonal.correct_fade(image))
    assert abs(after) < abs(before), "the cast must get smaller"
    assert after <= 1.0, f"a blue cast must not come out pink (got {after:+.1f})"


def test_the_damage_does_not_decide_the_tone():
    """Magenta mould at both ends of the histogram used to set the levels."""
    image = blue_cast_print()
    mould = np.zeros(image.shape[:2], np.uint8)
    mould[40:160, 40:200] = 255
    stained = image.copy()
    stained[mould > 0] = (190, 20, 200)

    ignored = tonal.correct_fade(stained, ignore=mould)
    measured_on_damage = tonal.correct_fade(stained)
    clean = tonal.correct_fade(image)

    kept = mould == 0
    assert abs(cast(ignored[kept].reshape(1, -1, 3)) - cast(clean[kept].reshape(1, -1, 3))) < \
           abs(cast(measured_on_damage[kept].reshape(1, -1, 3)) - cast(clean[kept].reshape(1, -1, 3)))


def test_a_mask_covering_everything_falls_back_to_the_whole_frame():
    image = blue_cast_print()
    everything = np.full(image.shape[:2], 255, np.uint8)
    assert tonal.correct_fade(image, ignore=everything).shape == image.shape


def test_correcting_tone_does_not_make_colours_lurid():
    image = blue_cast_print()
    assert saturation(tonal.correct_fade(image)) < saturation(image) * 1.25


def test_a_flat_frame_survives_the_stretch():
    flat = np.full((64, 64, 3), 128, np.uint8)
    out = tonal.correct_fade(flat)
    assert out.shape == flat.shape
    assert out.dtype == np.uint8
