from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    height: int

    def clamp(self, shape: tuple[int, int]) -> "Box":
        height, width = shape
        x = max(0, min(self.x, width - 1))
        y = max(0, min(self.y, height - 1))
        return Box(x, y, max(1, min(self.width, width - x)), max(1, min(self.height, height - y)))

    def apply(self, image: np.ndarray) -> np.ndarray:
        box = self.clamp(image.shape[:2])
        return image[box.y : box.y + box.height, box.x : box.x + box.width]

    def as_dict(self) -> dict:
        return {"x": self.x, "y": self.y, "width": self.width, "height": self.height}


def path_for(mask_dir: Path, stem: str) -> Path:
    return mask_dir / f"{stem}_crop.json"


def load(mask_dir: Path, stem: str) -> Box | None:
    target = path_for(mask_dir, stem)
    if not target.exists():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        return Box(int(raw["x"]), int(raw["y"]), int(raw["width"]), int(raw["height"]))
    except (ValueError, KeyError, TypeError):
        return None


def save(mask_dir: Path, stem: str, box: Box) -> None:
    mask_dir.mkdir(parents=True, exist_ok=True)
    path_for(mask_dir, stem).write_text(json.dumps(box.as_dict()), encoding="utf-8")


def clear(mask_dir: Path, stem: str) -> None:
    path_for(mask_dir, stem).unlink(missing_ok=True)
