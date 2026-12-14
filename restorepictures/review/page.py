from __future__ import annotations

import base64
import json
import webbrowser
from dataclasses import dataclass
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ..io import writer

ASSETS = Path(__file__).resolve().parent / "assets"
MAX_UPLOAD = 64 * 1024 * 1024

# 1x1 black PNG, stretched by the editor when a layer does not exist yet.
BLANK_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


@dataclass
class Entry:
    stem: str
    image: Path
    auto_mask: Path
    width: int
    height: int
    region: str
    fine: str


def collect(out_dir: Path, mask_dir: Path) -> list[Entry]:
    entries = []
    for mask in sorted(out_dir.glob("*_mask.png")):
        stem = mask.name[: -len("_mask.png")]
        image = out_dir / f"{stem}.png"
        if not image.exists():
            image = out_dir / f"{stem}.jpg"
        if not image.exists():
            continue

        data = writer.read(mask, flags=0)
        if data is None:
            continue
        height, width = data.shape[:2]
        region = (data > 127).mean()

        entries.append(
            Entry(
                stem=stem,
                image=image,
                auto_mask=mask,
                width=width,
                height=height,
                region=f"{region:.1%}",
                fine="-",
            )
        )
    return entries


class Handler(BaseHTTPRequestHandler):
    entries: dict[str, Entry]
    mask_dir: Path

    def log_message(self, *args) -> None:  # noqa: D102 - quieter than the default
        pass

    def _send(self, body: bytes, kind: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _fail(self, code: int, message: str) -> None:
        self._send(message.encode(), "text/plain; charset=utf-8", code)

    def _lookup(self, prefix: str) -> Entry | None:
        stem = self.path[len(prefix):].split("?")[0]
        return self.entries.get(stem)

    def do_GET(self) -> None:
        if self.path.split("?")[0] in ("/", "/index.html"):
            template = (ASSETS / "editor.html").read_text(encoding="utf-8")
            payload = json.dumps(
                [
                    {"stem": e.stem, "width": e.width, "height": e.height, "region": e.region, "fine": e.fine}
                    for e in self.entries.values()
                ]
            )
            page = template.replace("window.__PHOTOS__", payload, 1)
            self._send(page.encode("utf-8"), "text/html; charset=utf-8")
            return

        if self.path.startswith("/image/"):
            entry = self._lookup("/image/")
            if entry is None:
                self._fail(404, "unknown image")
                return
            kind = "image/png" if entry.image.suffix == ".png" else "image/jpeg"
            self._send(entry.image.read_bytes(), kind)
            return

        for prefix, suffix in (("/mask/", "_mask.png"), ("/protect/", "_protect.png")):
            if not self.path.startswith(prefix):
                continue
            entry = self._lookup(prefix)
            if entry is None:
                self._fail(404, "unknown photo")
                return

            auto = entry.auto_mask.parent / f"{entry.stem}{suffix}"
            edited = self.mask_dir / f"{entry.stem}{suffix}"
            wants_auto = "auto=1" in self.path
            source = edited if (edited.exists() and not wants_auto) else auto
            if not source.exists():
                # No protect layer yet is normal; hand back an empty one.
                self._send(BLANK_PNG, "image/png")
                return
            self._send(source.read_bytes(), "image/png")
            return

        self._fail(404, "not found")

    def do_POST(self) -> None:
        for prefix, suffix in (("/save/", "_mask.png"), ("/save-protect/", "_protect.png")):
            if not self.path.startswith(prefix):
                continue
            entry = self._lookup(prefix)
            if entry is None:
                self._fail(404, "unknown photo")
                return

            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > MAX_UPLOAD:
                self._fail(413, "bad length")
                return

            self.mask_dir.mkdir(parents=True, exist_ok=True)
            (self.mask_dir / f"{entry.stem}{suffix}").write_bytes(self.rfile.read(length))
            self._send(b"ok", "text/plain")
            return

        self._fail(404, "not found")


def serve(out_dir: Path, mask_dir: Path, host: str, port: int, open_browser: bool = True) -> int:
    entries = collect(out_dir, mask_dir)
    if not entries:
        print(f"no masks in {out_dir} - run 'process' first")
        return 1

    handler = partial(Handler)
    Handler.entries = {e.stem: e for e in entries}
    Handler.mask_dir = mask_dir

    server = ThreadingHTTPServer((host, port), handler)
    url = f"http://{host}:{port}/"
    print(f"review {len(entries)} photo(s) at {url}")
    print(f"edited masks are written to {mask_dir}")
    print("Ctrl+C to stop")

    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0
