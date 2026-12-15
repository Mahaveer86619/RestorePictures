from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import crop as cropping
from . import io, remote
from .analysis import damage, detect, subject
from .config import Options
from .pipeline import apply_steps


@dataclass
class Restored:
    source: Path
    final: Path | None = None
    width: int = 0
    height: int = 0
    faces: int = 0
    fine_coverage: float = 0.0
    region_coverage: float = 0.0
    protected: float = 0.0
    cropped: dict | None = None
    steps: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _load_overlay(path: Path, shape: tuple[int, int]) -> np.ndarray | None:
    mask = io.read(path, flags=cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    if mask.shape[:2] != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return (mask > 127).astype(np.uint8) * 255


def build_protect(image: np.ndarray, stem: str, options: Options) -> tuple[np.ndarray, int]:
    """Union of detected faces and any hand-painted protection."""
    height, width = image.shape[:2]
    mask = np.zeros((height, width), np.uint8)
    faces = 0

    if options.protect_faces:
        found = subject.find_faces(image)
        faces = len(found)
        if found:
            mask = subject.protect_mask(image)

    if options.masks_in is not None:
        hand = _load_overlay(options.masks_in / f"{stem}_protect.png", (height, width))
        if hand is not None:
            mask = np.maximum(mask, hand)

    return mask, faces


def _blend_faces(base: np.ndarray, restored: np.ndarray, detect_on: np.ndarray) -> np.ndarray:
    """Keep the face model's work on faces and nothing else.

    IOPaint's face plugins upsample the background as well, which rewrites the
    whole frame and leaves tile seams across sky and walls. Only the feathered
    face regions are taken.
    """
    if restored.shape[:2] != base.shape[:2]:
        restored = cv2.resize(restored, (base.shape[1], base.shape[0]), interpolation=cv2.INTER_AREA)

    weight = subject.face_blend_mask(detect_on)
    if not weight.any():
        return base

    alpha = weight[:, :, None]
    return np.clip(base * (1.0 - alpha) + restored * alpha, 0, 255).astype(np.uint8)


def restore_one(
    path: Path, options: Options, out_dir: Path, final_dir: Path, name: str | None = None
) -> Restored:
    """Restore one photograph.

    `name` lets a single scan produce several photographs: give each its own name
    and its own crop, and two prints on one sheet come out as two files.
    """
    result = Restored(source=path)

    source = next(io.load(path), None)
    if source is None:
        result.warnings.append("no image inside the file")
        return result

    photos = detect.find_photos(source.image) if options.split else []
    image = photos[0] if photos else source.image
    if photos:
        result.steps.append(f"cropped {len(photos)} print(s) from the bed")
    stem = name or source.stem

    # The scanner already drops the bed, so any white left is part of the picture.
    # Cropping is the user's call, made in the UI and stored alongside the masks.
    if options.masks_in is not None:
        box = cropping.load(options.masks_in, stem)
        if box is not None:
            image = box.apply(image)
            result.cropped = box.as_dict()
            result.steps.append(f"corners applied, straightened to {image.shape[1]} x {image.shape[0]}")

    report = damage.build_mask(image)
    result.fine_coverage = report.fine_coverage
    result.region_coverage = report.region_coverage
    result.steps.append(f"damage found: fine {report.fine_coverage:.1%}, regions {report.region_coverage:.1%}")

    hand = _load_overlay((options.masks_in or Path()) / f"{stem}_mask.png", image.shape[:2])
    if hand is not None:
        report.region = hand
        result.steps.append("using hand-edited damage mask")

    protect, faces = build_protect(image, stem, options)
    result.faces = faces
    if protect.any():
        keep = np.greater(protect, 127)
        report.region[keep] = 0
        report.fine[keep] = 0
        result.protected = float(keep.sum()) / keep.size
        result.steps.append(f"protected {result.protected:.1%} ({faces} face(s) + hand-painted)")

    working = damage.repair_fine(image, report) if options.repair else image
    # Tone is measured from what survived: the stains sit at both ends of the
    # histogram and would otherwise set the levels for the whole picture.
    working = apply_steps(working, options, ignore=np.maximum(report.region, report.fine))
    result.steps.append("fine damage inpainted, tone corrected")

    io.write(working, out_dir / f"{stem}.{options.fmt}", options.quality)
    io.write(report.region, out_dir / f"{stem}_mask.png")
    io.write(protect, out_dir / f"{stem}_protect.png")
    io.write(damage.overlay(image, report), out_dir / f"{stem}_overlay.jpg", 88)

    if options.inpaint_url:
        if not remote.available(options.inpaint_url):
            result.warnings.append(f"inpaint server unreachable at {options.inpaint_url}; mould left in place")
        else:
            try:
                working = remote.inpaint(options.inpaint_url, working, report.region)
                result.steps.append("mould inpainted in one pass")
            except remote.InpaintError as exc:
                # A large frame can exhaust the card at full size; Resize still
                # blends, unlike Crop, so it is the right thing to fall back to.
                try:
                    working = remote.inpaint(
                        options.inpaint_url, working, report.region, strategy="Resize"
                    )
                    result.steps.append("mould inpainted at reduced size (frame too big for one pass)")
                except remote.InpaintError:
                    result.warnings.append(str(exc))

            if options.face_plugin and faces:
                try:
                    restored = remote.run_plugin(options.inpaint_url, options.face_plugin, working)
                    working = _blend_faces(working, restored, image)
                    result.steps.append(f"{faces} face(s) restored with {options.face_plugin}")
                except remote.InpaintError as exc:
                    result.warnings.append(f"face restore skipped: {exc}")
            elif options.face_plugin and not faces:
                result.steps.append("no face detected; face restore skipped")

            if options.upscale_plugin:
                before = working.shape[:2]
                try:
                    working = remote.run_plugin(
                        options.inpaint_url, options.upscale_plugin, working, scale=options.upscale_scale
                    )
                    if options.upscale_keep_size:
                        working = cv2.resize(
                            working, (before[1], before[0]), interpolation=cv2.INTER_AREA
                        )
                        result.steps.append(f"cleaned with {options.upscale_plugin}, size unchanged")
                    else:
                        result.steps.append(
                            f"enlarged with {options.upscale_plugin} to "
                            f"{working.shape[1]} x {working.shape[0]}"
                        )
                except remote.InpaintError as exc:
                    result.warnings.append(f"enhance skipped: {exc}")

    result.height, result.width = working.shape[:2]
    target = final_dir / f"{stem}.{options.fmt}"
    io.write(working, target, options.quality)
    result.final = target
    return result


def restore_dir(in_dir: Path, out_dir: Path, final_dir: Path, options: Options) -> list[Restored]:
    return [restore_one(p, options, out_dir, final_dir) for p in io.discover(in_dir)]
