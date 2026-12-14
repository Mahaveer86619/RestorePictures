import json
import threading

from restorepictures import io
from restorepictures.web.items import Store


def test_concurrent_adds_do_not_lose_items(tmp_path, print_photo):
    """Mass upload posts many files at once; none may be dropped."""
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    raw.mkdir()
    masks.mkdir()
    store = Store(raw_dir=raw, mask_dir=masks)
    store.load()

    count = 40
    for i in range(count):
        io.write(print_photo, raw / f"shot{i}.png")

    barrier = threading.Barrier(count)

    def add(i):
        barrier.wait()
        store.add(f"shot{i}.png", created=float(i))

    threads = [threading.Thread(target=add, args=(i,)) for i in range(count)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(store.items) == count
    assert len({i.name for i in store.items.values()}) == count


def test_index_stays_valid_json_under_load(tmp_path, print_photo):
    """A torn write would lose every crop and mark on disk."""
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    raw.mkdir()
    masks.mkdir()
    io.write(print_photo, raw / "shot.png")
    store = Store(raw_dir=raw, mask_dir=masks)
    store.load()

    errors = []

    def churn():
        for i in range(60):
            try:
                store.add("shot.png", created=float(i))
                store.save()
            except Exception as exc:
                errors.append(exc)

    def reader():
        for _ in range(120):
            try:
                text = store.index_path.read_text(encoding="utf-8")
            except (FileNotFoundError, PermissionError):
                # Windows denies the open for an instant during os.replace. That is a
                # failed read, not a damaged file, and a retry gets the new contents.
                continue
            try:
                if text:
                    json.loads(text)
            except ValueError as exc:
                errors.append(exc)

    threads = [threading.Thread(target=churn) for _ in range(3)]
    threads += [threading.Thread(target=reader) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"index was unreadable during concurrent writes: {errors[:3]}"
    json.loads(store.index_path.read_text(encoding="utf-8"))


def test_duplicate_names_stay_unique_under_threads(tmp_path, print_photo):
    raw, masks = tmp_path / "raw", tmp_path / "masks"
    raw.mkdir()
    masks.mkdir()
    io.write(print_photo, raw / "sheet.png")
    store = Store(raw_dir=raw, mask_dir=masks)
    store.load()
    original = next(iter(store.items.values())).name

    made = []
    lock = threading.Lock()

    def dup():
        item = store.duplicate(original)
        with lock:
            made.append(item.name)

    threads = [threading.Thread(target=dup) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(set(made)) == len(made) == 12
