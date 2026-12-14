import numpy as np

from restorepictures import crop


def test_box_round_trips(tmp_path):
    box = crop.Box(10, 20, 100, 200)
    crop.save(tmp_path, "scan", box)
    assert crop.load(tmp_path, "scan") == box


def test_missing_crop_is_none(tmp_path):
    assert crop.load(tmp_path, "nothing") is None


def test_corrupt_crop_is_ignored(tmp_path):
    crop.path_for(tmp_path, "scan").write_text("not json", encoding="utf-8")
    assert crop.load(tmp_path, "scan") is None


def test_clear_removes_it(tmp_path):
    crop.save(tmp_path, "scan", crop.Box(0, 0, 10, 10))
    crop.clear(tmp_path, "scan")
    assert crop.load(tmp_path, "scan") is None


def test_apply_cuts_the_right_pixels():
    image = np.zeros((100, 80, 3), np.uint8)
    image[30:60, 10:40] = 255
    out = crop.Box(10, 30, 30, 30).apply(image)
    assert out.shape[:2] == (30, 30)
    assert (out == 255).all()


def test_box_is_clamped_to_the_image():
    image = np.zeros((50, 40, 3), np.uint8)
    out = crop.Box(30, 30, 500, 500).apply(image)
    assert out.shape[0] <= 50 and out.shape[1] <= 40
    assert out.size > 0


def test_negative_origin_is_clamped():
    image = np.zeros((50, 40, 3), np.uint8)
    box = crop.Box(-20, -20, 30, 30).clamp(image.shape[:2])
    assert box.x >= 0 and box.y >= 0
