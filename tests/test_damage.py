import numpy as np

from restorepictures.analysis import damage


def test_clean_print_reports_little_damage(print_photo):
    report = damage.build_mask(print_photo)
    assert report.region_coverage < 0.05
    assert "light" in report.verdict or "moderate" in report.verdict


def test_smooth_bright_area_is_not_called_mould(print_photo):
    """Pale cloth and sunlit concrete are bright and grey but not textured."""
    report = damage.build_mask(print_photo)
    lower_half = report.region[200:]
    assert (lower_half > 0).mean() < 0.02


def test_textured_crust_is_flagged(print_photo):
    rng = np.random.default_rng(1)
    damaged = print_photo.copy()
    patch = rng.integers(140, 255, (120, 120, 3), dtype=np.uint8)
    damaged[30:150, 30:150] = patch

    before = damage.build_mask(print_photo).region_coverage
    after = damage.build_mask(damaged).region_coverage
    assert after > before


def test_masks_are_binary_and_sized(print_photo):
    report = damage.build_mask(print_photo)
    for mask in (report.fine, report.region):
        assert mask.shape == print_photo.shape[:2]
        assert set(np.unique(mask)).issubset({0, 255})


def test_repair_is_a_noop_without_fine_damage(print_photo):
    report = damage.build_mask(print_photo)
    report.fine = np.zeros_like(report.fine)
    assert np.array_equal(damage.repair_fine(print_photo, report), print_photo)
