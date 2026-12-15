"""Lay out an AI handoff bundle for every photograph that has been restored.

The generative pass cannot be automated - image generation is not on the Gemini
free tier - so the machine's job ends at preparing the parcel: the restored
photograph, the same frame with the destroyed areas tinted, the mask, and the
prompt. Run with --watch alongside the queue and the parcels appear as each
photograph finishes.

    python tools/bundle_all.py --watch 60
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from restorepictures import handoff, io  # noqa: E402
from restorepictures.config import FINAL_DIR, OUT_DIR  # noqa: E402


def build_one(name: str, final: Path, out_dir: Path, into: Path) -> bool:
    restored = io.read(final)
    if restored is None:
        return False
    # The mask the run actually used, not a fresh guess at a frame the inpainter
    # has already smoothed flat.
    used = io.read(out_dir / f"{name}_mask.png", flags=cv2.IMREAD_GRAYSCALE)
    bundle = handoff.build(name, restored, mask=used)

    folder = into / name
    folder.mkdir(parents=True, exist_ok=True)
    io.write(bundle.restored, folder / "1_photograph.png")
    io.write(bundle.tinted, folder / "2_damage_marked.png")
    io.write(bundle.mask, folder / "3_mask.png")
    (folder / "prompt.txt").write_text(bundle.prompt, encoding="utf-8")
    print(f"  {name}  {bundle.damaged_fraction * 100:5.1f}% marked")
    return True


def sweep(final_dir: Path, out_dir: Path, into: Path) -> tuple[int, int]:
    made = skipped = 0
    for final in sorted(final_dir.glob("*.png")):
        name = final.stem
        marker = into / name / "prompt.txt"
        # Rebuild when the photograph has been restored again since.
        if marker.exists() and marker.stat().st_mtime >= final.stat().st_mtime:
            skipped += 1
            continue
        if build_one(name, final, out_dir, into):
            made += 1
    return made, skipped


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final", type=Path, default=FINAL_DIR)
    parser.add_argument("--output", type=Path, default=OUT_DIR)
    parser.add_argument("--into", type=Path, default=Path("handoff-outbox"))
    parser.add_argument("--watch", type=int, default=0,
                        help="keep sweeping every N seconds as the queue finishes photographs")
    args = parser.parse_args()
    args.into.mkdir(parents=True, exist_ok=True)

    while True:
        made, skipped = sweep(args.final, args.output, args.into)
        print(f"bundles: {made} written, {skipped} already current  ({time.strftime('%H:%M:%S')})")
        if not args.watch:
            return 0
        time.sleep(args.watch)


if __name__ == "__main__":
    raise SystemExit(main())
