import numpy as np

from restorepictures import crop


def _landscape():
    """A wide image with a bright stripe down its left edge, to track orientation."""
    image = np.zeros((100, 300, 3), np.uint8)
    image[:, :30] = 255
    return image


def test_quarter_turn_swaps_the_reported_size():
    quad = crop.Quad.from_rect(0, 0, 300, 100)
    assert quad.size() == (300, 100)
    assert quad.turned(90).size() == (100, 300)
    assert quad.turned(270).size() == (100, 300)
    assert quad.turned(180).size() == (300, 100)


def test_turning_right_puts_the_left_edge_on_top():
    out = crop.Quad.from_rect(0, 0, 300, 100).turned(90).apply(_landscape())
    assert out.shape[:2] == (300, 100)
    assert out[:30].mean() > 200, "the bright stripe should now be along the top"


def test_turning_left_puts_the_left_edge_on_the_bottom():
    out = crop.Quad.from_rect(0, 0, 300, 100).turned(270).apply(_landscape())
    assert out.shape[:2] == (300, 100)
    assert out[-30:].mean() > 200


def test_half_turn_moves_the_stripe_to_the_right():
    out = crop.Quad.from_rect(0, 0, 300, 100).turned(180).apply(_landscape())
    assert out.shape[:2] == (100, 300)
    assert out[:, -30:].mean() > 200
    assert out[:, :30].mean() < 40


def test_no_turn_leaves_the_image_alone():
    image = _landscape()
    out = crop.Quad.from_rect(0, 0, 300, 100).apply(image)
    assert np.array_equal(out, image)


def test_rotation_round_trips_through_the_file(tmp_path):
    quad = crop.Quad(((0, 0), (10, 0), (10, 20), (0, 20)), rotate=270)
    crop.save(tmp_path, "scan", quad)
    assert crop.load(tmp_path, "scan").rotate == 270


def test_rotation_survives_clamping():
    assert crop.Quad.from_rect(0, 0, 10, 10).turned(90).clamp((100, 100)).rotate == 90


def test_rotation_applies_to_warped_quads_too():
    """Straighten and turn must compose, not fight."""
    image = np.zeros((400, 400, 3), np.uint8)
    image[:, :40] = 255
    tilted = crop.Quad(((20, 10), (380, 30), (370, 390), (10, 370)), rotate=90)
    out = tilted.apply(image)
    straight = crop.Quad(((20, 10), (380, 30), (370, 390), (10, 370))).apply(image)
    assert out.shape[0] == straight.shape[1]
    assert out.shape[1] == straight.shape[0]
