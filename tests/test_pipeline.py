import numpy as np

from restorepictures import io, pipeline
from restorepictures.config import Options


def _write_scan(tmp_path, image, name="scan.png"):
    raw = tmp_path / "raw-input"
    raw.mkdir(exist_ok=True)
    io.write(image, raw / name)
    return raw


def test_process_writes_image_mask_and_overlay(tmp_path, print_photo):
    raw = _write_scan(tmp_path, print_photo)
    out = tmp_path / "out"

    results = pipeline.process_dir(raw, out, Options(masks_in=None))
    assert len(results) == 1

    assert (out / "scan.png").exists()
    assert (out / "scan_mask.png").exists()
    assert (out / "scan_overlay.jpg").exists()


def test_output_keeps_the_full_frame(tmp_path, print_photo):
    raw = _write_scan(tmp_path, print_photo)
    out = tmp_path / "out"
    pipeline.process_dir(raw, out, Options(masks_in=None))

    written = io.read(out / "scan.png")
    assert written.shape[:2] == print_photo.shape[:2]


def test_hand_mask_overrides_the_auto_one(tmp_path, print_photo):
    raw = _write_scan(tmp_path, print_photo)
    out = tmp_path / "out"
    masks = tmp_path / "masks"
    masks.mkdir()

    hand = np.zeros(print_photo.shape[:2], np.uint8)
    hand[:100, :100] = 255
    io.write(hand, masks / "scan_mask.png")

    result = pipeline.process_dir(raw, out, Options(masks_in=masks))[0]
    assert result.note == "used hand-edited mask"

    written = io.read(out / "scan_mask.png", flags=0)
    assert (written > 127).sum() == (hand > 127).sum()


def test_hand_mask_is_resized_when_dimensions_differ(tmp_path, print_photo):
    raw = _write_scan(tmp_path, print_photo)
    out = tmp_path / "out"
    masks = tmp_path / "masks"
    masks.mkdir()

    small = np.zeros((50, 40), np.uint8)
    small[:25] = 255
    io.write(small, masks / "scan_mask.png")

    pipeline.process_dir(raw, out, Options(masks_in=masks))
    written = io.read(out / "scan_mask.png", flags=0)
    assert written.shape[:2] == print_photo.shape[:2]


def test_contrast_and_sharpen_are_off_by_default():
    options = Options()
    assert not options.contrast
    assert not options.sharpen
