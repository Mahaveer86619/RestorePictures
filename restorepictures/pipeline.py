from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import io
from .analysis import damage, detect
from .config import Options
from .repair import tonal


@dataclass
class Result:
    source: Path
    outputs: list[Path] = field(default_factory=list)
    photos_found: int = 0
    fine_coverage: float = 0.0
    region_coverage: float = 0.0
    verdict: str = ""
    note: str = ""


def apply_steps(image: np.ndarray, options: Options, ignore: np.ndarray | None = None) -> np.ndarray:
    """`ignore` is the damage: tone must be measured from the surviving picture."""
    if options.dust:
        image = tonal.remove_dust(image)
    if options.denoise:
        image = tonal.denoise(image)
    if options.fade:
        image = tonal.correct_fade(image, ignore=ignore)
    if options.contrast:
        image = tonal.local_contrast(image)
    if options.sharpen:
        image = tonal.sharpen(image)
    return image


def _hand_mask(stem: str, shape: tuple[int, int], masks_in: Path | None) -> np.ndarray | None:
    if masks_in is None:
        return None
    candidate = masks_in / f"{stem}_mask.png"
    mask = io.read(candidate, flags=cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape[:2] != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8) * 255


def process_file(path: Path, out_dir: Path, options: Options) -> Result:
    result = Result(source=path)

    for source in io.load(path):
        photos = detect.find_photos(source.image) if options.split else []
        if not photos:
            photos = [source.image]
            if options.split:
                result.note = "whole page; no bed border to crop from"
        result.photos_found += len(photos)

        for index, photo in enumerate(photos, start=1):
            suffix = f"_{index}" if len(photos) > 1 else ""
            stem = f"{source.stem}{suffix}"

            report = damage.build_mask(photo)
            result.fine_coverage = max(result.fine_coverage, report.fine_coverage)
            result.region_coverage = max(result.region_coverage, report.region_coverage)
            result.verdict = report.verdict

            hand = _hand_mask(stem, photo.shape[:2], options.masks_in)
            if hand is not None:
                report.region = hand
                result.note = "used hand-edited mask"
                result.region_coverage = float((hand > 0).sum()) / hand.size

            working = damage.repair_fine(photo, report) if options.repair else photo
            working = apply_steps(working, options, ignore=report.region)

            target = out_dir / f"{stem}.{options.fmt}"
            io.write(working, target, options.quality)
            result.outputs.append(target)

            if options.emit_mask:
                io.write(report.region, out_dir / f"{stem}_mask.png")
                result.outputs.append(out_dir / f"{stem}_mask.png")

            if options.emit_overlay:
                io.write(damage.overlay(photo, report), out_dir / f"{stem}_overlay.jpg", 88)
                result.outputs.append(out_dir / f"{stem}_overlay.jpg")

    return result


def process_dir(in_dir: Path, out_dir: Path, options: Options) -> list[Result]:
    return [process_file(p, out_dir, options) for p in io.discover(in_dir)]
