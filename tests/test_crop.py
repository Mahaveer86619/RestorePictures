import cv2
import numpy as np

from restorepictures import crop


def test_quad_round_trips(tmp_path):
    quad = crop.Quad(((10, 20), (110, 20), (110, 220), (10, 220)))
    crop.save(tmp_path, "scan", quad)
    assert crop.load(tmp_path, "scan").points == quad.points


def test_missing_and_corrupt_are_none(tmp_path):
    assert crop.load(tmp_path, "nothing") is None
    crop.path_for(tmp_path, "scan").write_text("not json", encoding="utf-8")
    assert crop.load(tmp_path, "scan") is None


def test_old_rectangle_files_still_load(tmp_path):
    """Crops saved before corners existed must not be lost."""
    crop.path_for(tmp_path, "scan").write_text(
        '{"x": 10, "y": 20, "width": 100, "height": 200}', encoding="utf-8"
    )
    quad = crop.load(tmp_path, "scan")
    assert quad is not None
    assert quad.size() == (100, 200)
    assert quad.is_upright()


def test_corners_are_ordered_whatever_order_they_arrive_in():
    corners = [(10, 20), (110, 20), (110, 220), (10, 220)]
    expected = crop.Quad(tuple(corners)).ordered()
    for shift in range(4):
        rotated = corners[shift:] + corners[:shift]
        assert np.allclose(crop.Quad(tuple(rotated)).ordered(), expected)


def test_upright_quad_slices_exactly():
    image = np.zeros((100, 80, 3), np.uint8)
    image[30:60, 10:40] = 255
    out = crop.Quad.from_rect(10, 30, 30, 30).apply(image)
    assert out.shape[:2] == (30, 30)
    assert (out == 255).all()


def test_rotated_print_comes_out_square():
    """A print lying askew on the bed should straighten, not come out as a parallelogram."""
    page = np.full((600, 600, 3), 240, np.uint8)
    card = np.zeros((200, 300, 3), np.uint8)
    card[:, :] = (40, 90, 200)
    cv2.rectangle(card, (0, 0), (299, 199), (255, 255, 255), 6)

    angle = 12.0
    centre = (300, 300)
    matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
    placed = np.full_like(page, 240)
    placed[200:400, 150:450] = card
    rotated = cv2.warpAffine(placed, matrix, (600, 600), borderValue=(240, 240, 240))

    corners = np.array([[150, 200], [450, 200], [450, 400], [150, 400]], np.float32)
    moved = cv2.transform(corners.reshape(-1, 1, 2), matrix).reshape(-1, 2)

    out = crop.Quad(tuple(map(tuple, moved))).apply(rotated)
    assert abs(out.shape[1] - 300) <= 3
    assert abs(out.shape[0] - 200) <= 3

    # The white border should land on the edges, not run diagonally across.
    inner = out[20:-20, 20:-20]
    assert inner.mean() < 200, "interior should be the card colour, not page background"


def test_quad_is_clamped_into_the_image():
    image = np.zeros((50, 40, 3), np.uint8)
    out = crop.Quad(((-30, -30), (500, -30), (500, 500), (-30, 500))).apply(image)
    assert out.size > 0
    assert out.shape[0] <= 50 and out.shape[1] <= 40


def test_clear_removes_it(tmp_path):
    crop.save(tmp_path, "scan", crop.Quad.from_rect(0, 0, 10, 10))
    crop.clear(tmp_path, "scan")
    assert crop.load(tmp_path, "scan") is None
