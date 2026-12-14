import numpy as np

from restorepictures.analysis import detect


def test_bed_scan_is_recognised(bed_scan):
    assert detect.looks_like_bed_scan(bed_scan)


def test_cropped_print_is_not_a_bed_scan(print_photo):
    assert not detect.looks_like_bed_scan(print_photo)


def test_cropped_print_is_returned_untouched(print_photo):
    # Splitting an already-cropped print would discard bright content at its edge.
    assert detect.find_photos(print_photo) == []


def test_print_is_recovered_from_the_bed(bed_scan, print_photo):
    found = detect.find_photos(bed_scan)
    assert len(found) == 1

    want = print_photo.shape[0] * print_photo.shape[1]
    got = found[0].shape[0] * found[0].shape[1]
    assert 0.9 < got / want < 1.1


def test_bright_content_at_the_edge_survives(bed_scan):
    """The regression that cut a third off the bottom of a photograph."""
    found = detect.find_photos(bed_scan)[0]
    bottom = found[int(found.shape[0] * 0.8):]
    assert bottom.mean() > 150


def test_two_prints_split_into_two(print_photo):
    bed = np.full((1000, 800, 3), 252, np.uint8)
    h, w = print_photo.shape[:2]
    bed[60:60 + h, 40:40 + w] = print_photo
    bed[520:520 + h, 420:420 + w] = print_photo
    assert len(detect.find_photos(bed)) == 2
