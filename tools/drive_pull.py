"""Pull a link-shared Google Drive folder, with no account and no credentials.

Anything shared as "anyone with the link" can be listed and downloaded without
signing in, which is the whole of the inbound half of this pipeline: scans go
into a Drive folder from wherever they are made, and the machine with the GPU
collects them without holding a token for anyone's account.

Uploading is a different matter and does need OAuth; this only reads.

    python tools/drive_pull.py --folder <id> --into raw-input
"""
from __future__ import annotations

import argparse
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

VIEW = "https://drive.google.com/embeddedfolderview?id={folder}#list"
FETCH = "https://drive.google.com/uc?export=download&id={file}"
ENTRY = re.compile(
    r'<div class="flip-entry" id="entry-([^"]+)"[\s\S]*?flip-entry-title">([^<]+)<'
)
CONFIRM = re.compile(r'name="confirm"\s+value="([^"]+)"')
ATTEMPTS = 3


def _get(url: str, timeout: int = 120) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "restorepictures-drive-pull"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def listing(folder: str) -> list[tuple[str, str]]:
    """Every file in the folder as (id, name). Subfolders come back too."""
    body = _get(VIEW.format(folder=folder)).decode("utf-8", "replace")
    return [(m.group(1), m.group(2)) for m in ENTRY.finditer(body)]


def download(file_id: str, target: Path) -> int:
    body = _get(FETCH.format(file=file_id))
    # Drive puts a scan warning in front of larger files rather than the bytes.
    if body[:1] == b"<":
        token = CONFIRM.search(body.decode("utf-8", "replace"))
        if token is None:
            raise RuntimeError("Drive returned a page instead of the file")
        body = _get(FETCH.format(file=file_id) + f"&confirm={token.group(1)}")

    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".part")
    temp.write_bytes(body)
    temp.replace(target)
    return len(body)


def pull(folder: str, into: Path, suffixes: set[str]) -> tuple[int, int, int]:
    entries = listing(folder)
    wanted = [(i, n) for i, n in entries if Path(n).suffix.lower() in suffixes]
    print(f"{len(entries)} entries in the folder, {len(wanted)} look like scans")

    fetched = skipped = failed = 0
    for index, (file_id, name) in enumerate(wanted, start=1):
        target = into / name
        if target.exists():
            skipped += 1
            continue
        for attempt in range(ATTEMPTS):
            try:
                size = download(file_id, target)
                fetched += 1
                print(f"  [{index}/{len(wanted)}] {name}  {size / 1e6:.1f} MB")
                break
            except (urllib.error.URLError, OSError, RuntimeError) as exc:
                if attempt == ATTEMPTS - 1:
                    failed += 1
                    print(f"  [{index}/{len(wanted)}] {name}  FAILED: {exc}")
                else:
                    time.sleep(2 * (attempt + 1))
    return fetched, skipped, failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, help="Drive folder id, from its share link")
    parser.add_argument("--into", type=Path, required=True)
    parser.add_argument("--suffixes", default=".png,.jpg,.jpeg,.tif,.tiff")
    parser.add_argument("--watch", type=int, default=0,
                        help="keep looking every N seconds for newly added scans")
    args = parser.parse_args()

    suffixes = {s if s.startswith(".") else f".{s}"
                for s in (p.strip().lower() for p in args.suffixes.split(",")) if s}

    while True:
        try:
            fetched, skipped, failed = pull(args.folder, args.into, suffixes)
            print(f"pulled {fetched}, already had {skipped}, failed {failed}")
            if failed and not args.watch:
                return 1
        except (urllib.error.URLError, OSError) as exc:
            print(f"cannot reach Drive: {exc}")
            if not args.watch:
                return 1
        if not args.watch:
            return 0
        time.sleep(args.watch)


if __name__ == "__main__":
    raise SystemExit(main())
