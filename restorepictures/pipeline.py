from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import detect, ingest, restore


@dataclass
class Options:
    split: bool = True
    dust: bool = True
    denoise: bool = False
    fade: bool = True
    # Both amplify mould and emulsion damage far more than detail, so they are opt-in.
    contrast: bool = False
    sharpen: bool = False
    quality: int = 95
    fmt: str = "png"


@dataclass
class Result:
    source: Path
    outputs: list[Path] = field(default_factory=list)
    photos_found: int = 0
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


def _write(image: np.ndarray, path: Path, options: Options) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if options.fmt == "jpg":
        params = [cv2.IMWRITE_JPEG_QUALITY, options.quality]
    else:
        params = [cv2.IMWRITE_PNG_COMPRESSION, 6]
    # imwrite cannot handle non-ASCII paths on Windows, so encode then write bytes.
    ok, buffer = cv2.imencode(f".{options.fmt}", image, params)
    if not ok:
        raise RuntimeError(f"failed to encode {path}")
    path.write_bytes(buffer.tobytes())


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
            target = out_dir / f"{source.stem}{suffix}.{options.fmt}"
            _write(apply_steps(photo, options), target, options)
            result.outputs.append(target)

    return result


def process_dir(in_dir: Path, out_dir: Path, options: Options) -> list[Result]:
    return [process_file(p, out_dir, options) for p in ingest.discover(in_dir)]
