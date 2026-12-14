from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from . import detect, ingest
from .pipeline import Options, apply_steps, process_dir

ROOT = Path(__file__).resolve().parent.parent
COMPARE_HEIGHT = 700


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="restorepictures", description="Restore scanned photographs.")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("process", help="restore every scan in the input directory")
    run.add_argument("--input", type=Path, default=ROOT / "raw")
    run.add_argument("--output", type=Path, default=ROOT / "processed")
    run.add_argument("--format", dest="fmt", choices=("png", "jpg"), default="png")
    run.add_argument("--quality", type=int, default=95, help="JPEG quality when --format jpg")
    run.add_argument("--no-split", action="store_true", help="keep the full page instead of cropping photos out")
    run.add_argument("--no-dust", action="store_true")
    run.add_argument("--no-fade", action="store_true")
    run.add_argument("--contrast", action="store_true", help="local contrast; harsh on damaged prints")
    run.add_argument("--sharpen", action="store_true", help="unsharp mask; harsh on damaged prints")
    run.add_argument("--denoise", action="store_true", help="slow; only helps genuinely grainy scans")

    show = sub.add_parser("inspect", help="report what a scan file contains")
    show.add_argument("path", type=Path)

    diff = sub.add_parser("compare", help="write a side-by-side of raw crop versus restored")
    diff.add_argument("path", type=Path)
    diff.add_argument("--output", type=Path, default=ROOT / "processed" / "compare.jpg")

    return parser


def _inspect(path: Path) -> int:
    if not path.exists():
        print(f"not found: {path}", file=sys.stderr)
        return 1
    for source in ingest.load(path):
        height, width = source.image.shape[:2]
        megapixels = (width * height) / 1_000_000
        print(f"{source.stem}: {width} x {height} px ({megapixels:.1f} MP)")
        for dpi in (300, 600):
            print(f"  at {dpi} dpi -> {width / dpi:.2f} x {height / dpi:.2f} in")
    return 0


def _fit(image: np.ndarray) -> np.ndarray:
    scale = COMPARE_HEIGHT / image.shape[0]
    return cv2.resize(image, (int(image.shape[1] * scale), COMPARE_HEIGHT), interpolation=cv2.INTER_AREA)


def _compare(path: Path, out: Path, options: Options) -> int:
    if not path.exists():
        print(f"not found: {path}", file=sys.stderr)
        return 1

    source = next(ingest.load(path), None)
    if source is None:
        print(f"no image inside: {path}", file=sys.stderr)
        return 1

    photos = detect.find_photos(source.image) or [source.image]
    before = _fit(photos[0])
    after = _fit(apply_steps(photos[0], options))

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

    if args.command == "compare":
        return _compare(args.path, args.output, Options())

    if not args.input.exists():
        print(f"input directory not found: {args.input}", file=sys.stderr)
        return 1

    options = Options(
        split=not args.no_split,
        dust=not args.no_dust,
        denoise=args.denoise,
        fade=not args.no_fade,
        contrast=args.contrast,
        sharpen=args.sharpen,
        quality=args.quality,
        fmt=args.fmt,
    )

    results = process_dir(args.input, args.output, options)
    if not results:
        print(f"no scans found in {args.input}")
        return 1

    for result in results:
        print(f"{result.source.name}: {result.photos_found} photo(s)")
        if result.note:
            print(f"  note: {result.note}")
        for out in result.outputs:
            print(f"  -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
