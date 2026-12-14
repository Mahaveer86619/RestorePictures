from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from .. import crop as cropping
from ..io import IMAGE_SUFFIXES, PDF_SUFFIXES

INDEX_NAME = "items.json"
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

    def as_dict(self) -> dict:
        return {"name": self.name, "source": self.source, "label": self.label, "created": self.created}


@dataclass
class Store:
    raw_dir: Path
    mask_dir: Path
    items: dict[str, Item] = field(default_factory=dict)

    @property
    def index_path(self) -> Path:
        return self.mask_dir / INDEX_NAME

    def load(self) -> None:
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

    def _adopt_orphans(self) -> None:
        """Files dropped into raw-input by hand should still appear in the UI."""
        known = {i.source for i in self.items.values()}
        suffixes = PDF_SUFFIXES | IMAGE_SUFFIXES
        for path in sorted(self.raw_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in suffixes:
                continue
            if path.name in known:
                continue
            name = self.unique_name(safe_name(path.stem))
            self.items[name] = Item(name=name, source=path.name, created=path.stat().st_mtime)
        self.save()

    def save(self) -> None:
        self.mask_dir.mkdir(parents=True, exist_ok=True)
        payload = {"items": [i.as_dict() for i in self.items.values()]}
        self.index_path.write_text(json.dumps(payload, indent=1), encoding="utf-8")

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

    def add(self, source_name: str, created: float, label: str = "") -> Item:
        name = self.unique_name(safe_name(Path(source_name).stem))
        item = Item(name=name, source=source_name, label=label, created=created)
        self.items[name] = item
        self.save()
        return item

    def duplicate(self, name: str) -> Item | None:
        """A second photograph from the same sheet, to be cropped differently."""
        original = self.items.get(name)
        if original is None:
            return None
        base = name.split("-")[0]
        new_name = self.unique_name(base)
        item = Item(name=new_name, source=original.source, label=original.label, created=original.created)
        self.items[new_name] = item
        self.save()
        return item

    def remove(self, name: str) -> bool:
        if name not in self.items:
            return False
        del self.items[name]
        for suffix in ("_mask.png", "_protect.png"):
            (self.mask_dir / f"{name}{suffix}").unlink(missing_ok=True)
        cropping.clear(self.mask_dir, name)
        self.save()
        return True

    def path_of(self, name: str) -> Path | None:
        item = self.items.get(name)
        if item is None:
            return None
        return self.raw_dir / item.source
