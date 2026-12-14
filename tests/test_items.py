import numpy as np

from restorepictures import io
from restorepictures.web.items import Store, safe_name


def _store(tmp_path, print_photo, count=1):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    raw.mkdir()
    masks.mkdir()
    for i in range(count):
        io.write(print_photo, raw / f"scan{i}.png")
    store = Store(raw_dir=raw, mask_dir=masks)
    store.load()
    return store


def test_files_already_on_disk_are_adopted(tmp_path, print_photo):
    store = _store(tmp_path, print_photo, count=3)
    assert len(store.items) == 3


def test_duplicate_shares_the_source_with_a_new_name(tmp_path, print_photo):
    """Two prints on one sheet: same scan, different crops, two outputs."""
    store = _store(tmp_path, print_photo)
    original = next(iter(store.items.values()))
    copy = store.duplicate(original.name)

    assert copy.name != original.name
    assert copy.source == original.source
    assert len(store.items) == 2


def test_duplicates_keep_getting_fresh_names(tmp_path, print_photo):
    store = _store(tmp_path, print_photo)
    first = next(iter(store.items.values())).name
    names = {store.duplicate(first).name for _ in range(4)}
    assert len(names) == 4


def test_index_survives_a_reload(tmp_path, print_photo):
    store = _store(tmp_path, print_photo)
    original = next(iter(store.items.values()))
    store.duplicate(original.name)

    reloaded = Store(raw_dir=store.raw_dir, mask_dir=store.mask_dir)
    reloaded.load()
    assert len(reloaded.items) == 2


def test_removing_an_item_deletes_its_masks(tmp_path, print_photo):
    store = _store(tmp_path, print_photo)
    name = next(iter(store.items.values())).name
    mask = store.mask_dir / f"{name}_mask.png"
    io.write(np.zeros((10, 10), np.uint8), mask)

    assert store.remove(name)
    assert not mask.exists()
    assert name not in store.items


def test_names_are_made_safe():
    assert "/" not in safe_name("../../etc/passwd")
    assert safe_name("my photo (1).png").isascii()
    assert safe_name("") == "scan"
