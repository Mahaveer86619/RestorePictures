from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .. import crop as cropping
from ..io import IMAGE_SUFFIXES, PDF_SUFFIXES

INDEX_NAME = "items.json"
REPLACE_ATTEMPTS = 8
SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def safe_name(value: str) -> str:
    cleaned = SAFE.sub("_", value).strip("._-")
    return cleaned[:120] or "scan"


@dataclass
class Item:
    """One photograph to produce, pointing at the scan it comes from."""

    name: str
    source: str
    label: str = ""
    created: float = 0.0
    width: int = 0
    height: int = 0

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "source": self.source,
            "label": self.label,
            "created": self.created,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class Store:
    """The item index, shared across request threads.

    Uploads arrive concurrently from the browser while polling reads the same
    dict, so every mutation takes the lock and the index is written atomically.
    A torn items.json would lose the user's crops and marks.
    """

    raw_dir: Path
    mask_dir: Path
    items: dict[str, Item] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    @property
    def index_path(self) -> Path:
        return self.mask_dir / INDEX_NAME

    def snapshot(self) -> list[Item]:
        with self._lock:
            return list(self.items.values())

    def get(self, name: str) -> Item | None:
        with self._lock:
            return self.items.get(name)

    def load(self) -> None:
        with self._lock:
            self._load_locked()

    def _load_locked(self) -> None:
        self.items = {}
        if self.index_path.exists():
            try:
                raw = json.loads(self.index_path.read_text(encoding="utf-8"))
                for entry in raw.get("items", []):
                    item = Item(**entry)
                    if (self.raw_dir / item.source).exists():
                        self.items[item.name] = item
            except (ValueError, TypeError):
                pass
        self._adopt_orphans()

    def scan_files(self) -> list[Path]:
        """Every uploaded scan on disk, whatever has been cropped out of it."""
        suffixes = PDF_SUFFIXES | IMAGE_SUFFIXES
        if not self.raw_dir.exists():
            return []
        return sorted(
            p for p in self.raw_dir.iterdir() if p.is_file() and p.suffix.lower() in suffixes
        )

    def photos_of(self, source_name: str) -> list[Item]:
        with self._lock:
            return [i for i in self.items.values() if i.source == source_name]

    def _adopt_orphans(self) -> None:
        """Files dropped into raw-input by hand should still appear in the UI."""
        known = {i.source for i in self.items.values()}
        for path in self.scan_files():
            if path.name in known:
                continue
            name = self.unique_name(safe_name(path.stem))
            self.items[name] = Item(name=name, source=path.name, created=path.stat().st_mtime)
        self._save_locked()

    def save(self) -> None:
        with self._lock:
            self._save_locked()

    def _save_locked(self) -> None:
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        payload = {"items": [i.as_dict() for i in self.items.values()]}
        # Write then replace, so a crash or a racing reader never sees half a file.
        temp = self.index_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        temp.write_text(json.dumps(payload, indent=1), encoding="utf-8")

        # Windows refuses the replace while any reader holds the destination open,
        # so retry briefly rather than losing the index.
        for attempt in range(REPLACE_ATTEMPTS):
            try:
                os.replace(temp, self.index_path)
                return
            except PermissionError:
                if attempt == REPLACE_ATTEMPTS - 1:
                    temp.unlink(missing_ok=True)
                    raise
                time.sleep(0.01 * (attempt + 1))

    def unique_name(self, base: str) -> str:
        if base not in self.items:
            return base
        for letter in "bcdefghijklmnopqrstuvwxyz":
            candidate = f"{base}-{letter}"
            if candidate not in self.items:
                return candidate
        index = 2
        while f"{base}-{index}" in self.items:
            index += 1
        return f"{base}-{index}"

    def add(self, source_name: str, created: float, label: str = "", size: tuple[int, int] = (0, 0)) -> Item:
      with self._lock:
        name = self.unique_name(safe_name(Path(source_name).stem))
        item = Item(name=name, source=source_name, label=label, created=created,
                    width=size[0], height=size[1])
        self.items[name] = item
        self.save()
        return item

    def duplicate(self, name: str) -> Item | None:
      """A second photograph from the same sheet, to be cropped differently."""
      with self._lock:
        original = self.items.get(name)
        if original is None:
            return None
        base = name.split("-")[0]
        new_name = self.unique_name(base)
        item = Item(name=new_name, source=original.source, label=original.label,
                    created=original.created, width=original.width, height=original.height)
        self.items[new_name] = item
        self.save()
        return item

    def remove(self, name: str) -> bool:
      with self._lock:
        if name not in self.items:
            return False
        del self.items[name]
        for suffix in ("_mask.png", "_protect.png"):
            (self.mask_dir / f"{name}{suffix}").unlink(missing_ok=True)
        cropping.clear(self.mask_dir, name)
        self.save()
        return True

    def path_of(self, name: str) -> Path | None:
        item = self.get(name)
        if item is None:
            return None
        return self.raw_dir / item.source
