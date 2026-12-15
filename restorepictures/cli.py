from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from . import finish, io, review, web
from .analysis import damage, detect
from .config import (
    FACE_PLUGIN,
    UPSCALE_PLUGIN,
    UPSCALE_SCALE,
    FINAL_DIR,
    FINISHED_DIR,
    INPAINT_URL,
    MASK_DIR,
    OUT_DIR,
    RAW_DIR,
    REVIEW_HOST,
    REVIEW_PORT,
    Options,
)
from .pipeline import apply_steps, process_dir

COMPARE_HEIGHT = 700


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="restorepictures", description="Restore scanned photographs.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("process", help="restore every scan in the input directory")
    run.add_argument("--input", type=Path, default=RAW_DIR)
    run.add_argument("--output", type=Path, default=OUT_DIR)
    run.add_argument("--masks", type=Path, default=MASK_DIR, help="hand-edited masks to prefer")
    run.add_argument("--ignore-masks", action="store_true", help="use auto masks even if edited ones exist")
    run.add_argument("--format", dest="fmt", choices=("png", "jpg"), default="png")
    run.add_argument("--quality", type=int, default=95, help="JPEG quality when --format jpg")
    run.add_argument("--no-split", action="store_true", help="keep the whole page, skip photo detection")
    run.add_argument("--no-repair", action="store_true", help="skip inpainting of fine damage")
    run.add_argument("--no-dust", action="store_true")
    run.add_argument("--no-fade", action="store_true")
    run.add_argument("--no-mask", action="store_true", help="do not write the region mask")
    run.add_argument("--no-overlay", action="store_true", help="do not write the review overlay")
    run.add_argument("--contrast", action="store_true", help="local contrast; harsh on damaged prints")
    run.add_argument("--sharpen", action="store_true", help="unsharp mask; harsh on damaged prints")
    run.add_argument("--denoise", action="store_true", help="slow; only helps genuinely grainy scans")

    done = sub.add_parser("restore", help="scan in, finished photograph out")
    done.add_argument("--input", type=Path, default=RAW_DIR)
    done.add_argument("--output", type=Path, default=OUT_DIR, help="working files")
    done.add_argument("--final", type=Path, default=FINAL_DIR, help="finished images")
    done.add_argument("--masks", type=Path, default=MASK_DIR)
    done.add_argument("--inpaint-url", default=INPAINT_URL, help="IOPaint server base URL")
    done.add_argument("--face-plugin", default=FACE_PLUGIN, choices=("RestoreFormer", "GFPGAN"))
    done.add_argument("--no-gpu", action="store_true", help="skip inpainting and face restore entirely")
    done.add_argument("--no-face", action="store_true", help="inpaint, but leave faces as they are")
    done.add_argument("--enhance", action="store_true", help=f"finish with {UPSCALE_PLUGIN}")
    done.add_argument("--enhance-scale", type=float, default=UPSCALE_SCALE)
    done.add_argument("--keep-size", action="store_true", help="enhance without enlarging")
    done.add_argument("--no-protect-faces", action="store_true")
    done.add_argument("--format", dest="fmt", choices=("png", "jpg"), default="png")
    done.add_argument("--quality", type=int, default=95)

    ui = sub.add_parser("ui", help="open the upload, crop, mark and restore interface")


    ui.add_argument("--input", type=Path, default=RAW_DIR)


    ui.add_argument("--output", type=Path, default=OUT_DIR)


    ui.add_argument("--final", type=Path, default=FINAL_DIR)
    ui.add_argument("--finished", type=Path, default=FINISHED_DIR)


    ui.add_argument("--masks", type=Path, default=MASK_DIR)


    ui.add_argument("--inpaint-url", default=INPAINT_URL)


    ui.add_argument("--face-plugin", default=FACE_PLUGIN, choices=("RestoreFormer", "GFPGAN"))


    ui.add_argument("--no-gpu", action="store_true")
    ui.add_argument("--enhance", action="store_true", help=f"finish with {UPSCALE_PLUGIN} (small gain, ~10s per photo)")
    ui.add_argument("--enlarge", action="store_true", help="let enhance double the pixel count")


    ui.add_argument("--host", default=REVIEW_HOST)


    ui.add_argument("--port", type=int, default=REVIEW_PORT)


    ui.add_argument("--no-browser", action="store_true")


    


    look = sub.add_parser("review", help="open the mask editor in a browser")
    look.add_argument("--output", type=Path, default=OUT_DIR)
    look.add_argument("--masks", type=Path, default=MASK_DIR)
    look.add_argument("--host", default=REVIEW_HOST)
    look.add_argument("--port", type=int, default=REVIEW_PORT)
    look.add_argument("--no-browser", action="store_true")

    stage = sub.add_parser("stage", help="lay out image/mask pairs for a learned inpainter")
    stage.add_argument("--output", type=Path, default=OUT_DIR)
    stage.add_argument("--masks", type=Path, default=MASK_DIR)
    stage.add_argument("--into", type=Path, default=OUT_DIR / "staged")

    show = sub.add_parser("inspect", help="report what a scan file contains")
    show.add_argument("path", type=Path)

    scan = sub.add_parser("analyse", help="report how much of a scan is damaged")
    scan.add_argument("paths", type=Path, nargs="+")

    diff = sub.add_parser("compare", help="write a side-by-side of raw crop versus restored")
    diff.add_argument("path", type=Path)
    diff.add_argument("--output", type=Path, default=OUT_DIR / "compare.jpg")

    return parser


def _first_photo(path: Path) -> np.ndarray | None:
    source = next(io.load(path), None)
    if source is None:
        return None
    photos = detect.find_photos(source.image)
    return photos[0] if photos else source.image


def _inspect(path: Path) -> int:
    if not path.exists():
        print(f"not found: {path}", file=sys.stderr)
        return 1
    for source in io.load(path):
        height, width = source.image.shape[:2]
        print(f"{source.stem}: {width} x {height} px ({width * height / 1e6:.1f} MP)")
        for dpi in (300, 600):
            print(f"  at {dpi} dpi -> {width / dpi:.2f} x {height / dpi:.2f} in")
    return 0


def _analyse(paths: list[Path]) -> int:
    present = [p for p in paths if p.exists()]
    for missing in (p for p in paths if not p.exists()):
        print(f"not found: {missing}", file=sys.stderr)
    if not present:
        return 1

    for path in present:
        photo = _first_photo(path)
        if photo is None:
            print(f"{path.name}: no image inside", file=sys.stderr)
            continue
        report = damage.build_mask(photo)
        height, width = photo.shape[:2]
        print(f"{path.name}  {width} x {height} ({width * height / 1e6:.1f} MP)")
        print(f"  fine damage   {report.fine_coverage:6.2%}  repaired here")
        print(f"  mould regions {report.region_coverage:6.2%}  needs a learned inpainter")
        print(f"  total         {report.total_coverage:6.2%}")
        print(f"  verdict       {report.verdict}")
    return 0


def _restore(args) -> int:
    if not args.input.exists():
        print(f"input directory not found: {args.input}", file=sys.stderr)
        return 1

    options = Options(
        masks_in=args.masks,
        fmt=args.fmt,
        quality=args.quality,
        protect_faces=not args.no_protect_faces,
        inpaint_url=None if args.no_gpu else (args.inpaint_url or None),
        face_plugin=None if (args.no_gpu or args.no_face) else args.face_plugin,
        upscale_plugin=UPSCALE_PLUGIN if (args.enhance and not args.no_gpu) else None,
        upscale_scale=args.enhance_scale,
        upscale_keep_size=args.keep_size,
    )

    results = finish.restore_dir(args.input, args.output, args.final, options)
    if not results:
        print(f"no scans found in {args.input}")
        return 1

    failed = False
    for result in results:
        print(f"\n{result.source.name}")
        for step in result.steps:
            print(f"  - {step}")
        for warning in result.warnings:
            print(f"  ! {warning}", file=sys.stderr)
            failed = True
        if result.final:
            print(f"  => {result.final}  ({result.width} x {result.height})")
    return 1 if failed else 0


def _stage(out_dir: Path, mask_dir: Path, into: Path) -> int:
    """IOPaint's batch mode pairs an image with a mask of the same filename."""
    images_dir, masks_dir = into / "images", into / "masks"
    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    staged = 0
    for auto in sorted(out_dir.glob("*_mask.png")):
        stem = auto.name[: -len("_mask.png")]
        image = out_dir / f"{stem}.png"
        if not image.exists():
            image = out_dir / f"{stem}.jpg"
        if not image.exists():
            continue

        edited = mask_dir / f"{stem}_mask.png"
        chosen = edited if edited.exists() else auto

        (images_dir / f"{stem}.png").write_bytes(image.read_bytes())
        (masks_dir / f"{stem}.png").write_bytes(chosen.read_bytes())
        print(f"{stem}  mask={'hand-edited' if chosen is edited else 'auto'}")
        staged += 1

    if not staged:
        print(f"nothing to stage in {out_dir} - run 'process' first", file=sys.stderr)
        return 1

    print(f"\nstaged {staged} pair(s) in {into}")
    print("next:  iopaint run --model=lama --device=cuda \\")
    print(f"         --image={images_dir} --mask={masks_dir} --output={into / 'inpainted'}")
    return 0


def _fit(image: np.ndarray) -> np.ndarray:
    scale = COMPARE_HEIGHT / image.shape[0]
    return cv2.resize(image, (int(image.shape[1] * scale), COMPARE_HEIGHT), interpolation=cv2.INTER_AREA)


def _compare(path: Path, out: Path, options: Options) -> int:
    if not path.exists():
        print(f"not found: {path}", file=sys.stderr)
        return 1

    photo = _first_photo(path)
    if photo is None:
        print(f"no image inside: {path}", file=sys.stderr)
        return 1

    report = damage.build_mask(photo)
    restored = apply_steps(damage.repair_fine(photo, report), options)

    before, after = _fit(photo), _fit(restored)
    gap = np.full((COMPARE_HEIGHT, 20, 3), 40, np.uint8)
    canvas = np.hstack([before, gap, after])
    cv2.putText(canvas, "BEFORE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    cv2.putText(canvas, "AFTER", (before.shape[1] + 30, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 0), 2)

    io.write(canvas, out, 90)
    print(f"wrote {out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.command == "inspect":
        return _inspect(args.path)
    if args.command == "analyse":
        return _analyse(args.paths)
    if args.command == "compare":
        return _compare(args.path, args.output, Options())
    if args.command == "restore":
        return _restore(args)
    if args.command == "stage":
        return _stage(args.output, args.masks, args.into)
    if args.command == "ui":

        options = Options(

            masks_in=args.masks,

            inpaint_url=None if args.no_gpu else (args.inpaint_url or None),

            face_plugin=None if args.no_gpu else args.face_plugin,

        )

        return web.serve(args.input, args.output, args.final, args.finished, args.masks,

                         options, args.host, args.port, not args.no_browser)

    if args.command == "review":
        return review.serve(args.output, args.masks, args.host, args.port, not args.no_browser)

    if not args.input.exists():
        print(f"input directory not found: {args.input}", file=sys.stderr)
        return 1

    options = Options(
        split=not args.no_split,
        repair=not args.no_repair,
        dust=not args.no_dust,
        denoise=args.denoise,
        fade=not args.no_fade,
        contrast=args.contrast,
        sharpen=args.sharpen,
        emit_mask=not args.no_mask,
        emit_overlay=not args.no_overlay,
        masks_in=None if args.ignore_masks else args.masks,
        quality=args.quality,
        fmt=args.fmt,
    )

    results = process_dir(args.input, args.output, options)
    if not results:
        print(f"no scans found in {args.input}")
        return 1

    for result in results:
        print(f"{result.source.name}: {result.photos_found} photo(s)  {result.verdict}")
        print(f"  fine {result.fine_coverage:.2%}  regions {result.region_coverage:.2%}")
        if result.note:
            print(f"  note: {result.note}")
        for out in result.outputs:
            print(f"  -> {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
