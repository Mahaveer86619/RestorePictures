from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from . import damage, detect, ingest
from .pipeline import Options, apply_steps, process_dir

ROOT = Path(__file__).resolve().parent.parent
COMPARE_HEIGHT = 700


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="restorepictures", description="Restore scanned photographs.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("process", help="restore every scan in the input directory")
    run.add_argument("--input", type=Path, default=ROOT / "raw")
    run.add_argument("--output", type=Path, default=ROOT / "processed")
    run.add_argument("--masks", type=Path, default=None, help="directory of hand-edited <stem>_mask.png")
    run.add_argument("--format", dest="fmt", choices=("png", "jpg"), default="png")
    run.add_argument("--quality", type=int, default=95, help="JPEG quality when --format jpg")
    run.add_argument("--no-split", action="store_true", help="keep the full page instead of cropping photos out")
    run.add_argument("--no-repair", action="store_true", help="skip inpainting of fine damage")
    run.add_argument("--no-dust", action="store_true")
    run.add_argument("--no-fade", action="store_true")
    run.add_argument("--no-mask", action="store_true", help="do not write the region mask")
    run.add_argument("--no-overlay", action="store_true", help="do not write the review overlay")
    run.add_argument("--contrast", action="store_true", help="local contrast; harsh on damaged prints")
    run.add_argument("--sharpen", action="store_true", help="unsharp mask; harsh on damaged prints")
    run.add_argument("--denoise", action="store_true", help="slow; only helps genuinely grainy scans")

    show = sub.add_parser("inspect", help="report what a scan file contains")
    show.add_argument("path", type=Path)

    scan = sub.add_parser("analyse", help="report how much of a scan is damaged")
    scan.add_argument("paths", type=Path, nargs="+")

    diff = sub.add_parser("compare", help="write a side-by-side of raw crop versus restored")
    diff.add_argument("path", type=Path)
    diff.add_argument("--output", type=Path, default=ROOT / "processed" / "compare.jpg")

    return parser


def _first_photo(path: Path) -> np.ndarray | None:
    source = next(ingest.load(path), None)
    if source is None:
        return None
    photos = detect.find_photos(source.image)
    return photos[0] if photos else source.image


def _inspect(path: Path) -> int:
    if not path.exists():
        print(f"not found: {path}", file=sys.stderr)
        return 1
    for source in ingest.load(path):
        height, width = source.image.shape[:2]
        print(f"{source.stem}: {width} x {height} px ({width * height / 1e6:.1f} MP)")
        for dpi in (300, 600):
            print(f"  at {dpi} dpi -> {width / dpi:.2f} x {height / dpi:.2f} in")
    return 0


def _analyse(paths: list[Path]) -> int:
    missing = [p for p in paths if not p.exists()]
    for p in missing:
        print(f"not found: {p}", file=sys.stderr)
    if len(missing) == len(paths):
        return 1

    for path in (p for p in paths if p.exists()):
        photo = _first_photo(path)
        if photo is None:
            print(f"{path.name}: no image inside", file=sys.stderr)
            continue
        report = damage.build_mask(photo)
        height, width = photo.shape[:2]
        print(f"{path.name}  {width} x {height} ({width * height / 1e6:.1f} MP)")
        print(f"  fine damage   {report.fine_coverage:6.2%}  repairable here")
        print(f"  mould regions {report.region_coverage:6.2%}  needs a learned inpainter")
        print(f"  total         {report.total_coverage:6.2%}")
        print(f"  verdict       {report.verdict}")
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

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes())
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
        masks_in=args.masks,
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
