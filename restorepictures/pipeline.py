from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import damage, detect, ingest, restore


@dataclass
class Options:
    split: bool = True
    repair: bool = True
    dust: bool = True
    denoise: bool = False
    fade: bool = True
    # Both amplify mould and emulsion damage far more than detail, so they are opt-in.
    contrast: bool = False
    sharpen: bool = False
    emit_mask: bool = True
    emit_overlay: bool = True
    masks_in: Path | None = None
    quality: int = 95
    fmt: str = "png"


@dataclass
class Result:
    source: Path
    outputs: list[Path] = field(default_factory=list)
    photos_found: int = 0
    fine_coverage: float = 0.0
    region_coverage: float = 0.0
    verdict: str = ""
    note: str = ""


def apply_steps(image: np.ndarray, options: Options) -> np.ndarray:
    if options.dust:
        image = restore.remove_dust(image)
    if options.denoise:
        image = restore.denoise(image)
    if options.fade:
        image = restore.correct_fade(image)
    if options.contrast:
        image = restore.local_contrast(image)
    if options.sharpen:
        image = restore.sharpen(image)
    return image


def _encode(image: np.ndarray, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix == ".jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 6]
    ok, buffer = cv2.imencode(path.suffix, image, params)
    if not ok:
        raise RuntimeError(f"failed to encode {path}")
    # imwrite cannot handle non-ASCII paths on Windows, so encode then write bytes.
    path.write_bytes(buffer.tobytes())


def _load_hand_mask(stem: str, shape: tuple[int, int], masks_in: Path | None) -> np.ndarray | None:
    if masks_in is None:
        return None
    candidate = masks_in / f"{stem}_mask.png"
    if not candidate.exists():
        return None
    mask = cv2.imdecode(np.frombuffer(candidate.read_bytes(), np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape[:2] != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8) * 255


def process_file(path: Path, out_dir: Path, options: Options) -> Result:
    result = Result(source=path)

    for source in ingest.load(path):
        photos = detect.find_photos(source.image) if options.split else []
        if not photos:
            photos = [source.image]
            if options.split:
                result.note = "no photo border detected; processed whole page"
        result.photos_found += len(photos)

        for index, photo in enumerate(photos, start=1):
            suffix = f"_{index}" if len(photos) > 1 else ""
            stem = f"{source.stem}{suffix}"

            report = damage.build_mask(photo)
            hand = _load_hand_mask(stem, photo.shape[:2], options.masks_in)
            if hand is not None:
                report.region = hand
                result.note = "used hand-edited mask"

            result.fine_coverage = max(result.fine_coverage, report.fine_coverage)
            result.region_coverage = max(result.region_coverage, report.region_coverage)
            result.verdict = report.verdict

            working = damage.repair_fine(photo, report) if options.repair else photo
            working = apply_steps(working, options)

            target = out_dir / f"{stem}.{options.fmt}"
            _encode(working, target, options.quality)
            result.outputs.append(target)

            if options.emit_mask:
                mask_path = out_dir / f"{stem}_mask.png"
                _encode(report.region, mask_path, options.quality)
                result.outputs.append(mask_path)

            if options.emit_overlay:
                overlay_path = out_dir / f"{stem}_overlay.jpg"
                _encode(damage.overlay(photo, report), overlay_path, 88)
                result.outputs.append(overlay_path)

    return result


def process_dir(in_dir: Path, out_dir: Path, options: Options) -> list[Result]:
    return [process_file(p, out_dir, options) for p in ingest.discover(in_dir)]
