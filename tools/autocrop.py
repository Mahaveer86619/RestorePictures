"""Album auto-cropper: a scratch tool, separate from the restore pipeline.

Scans of a photo album are not prints on a scanner bed. The lid cannot close over
a bound book, so the background is whatever the room is, the album page fills most
of the frame, and the photographs sit mounted inside the page. Bed detection has
nothing to grip on; what separates a photograph from its surroundings here is
colour. Page, mould and the open-lid background are all near-neutral.

Point it at the folder holding your albums, adjust the proposed corners, export.
Every subfolder is an album, bar the ones named with --ignore. Folders that
appear while it is running are picked up on their own. It never writes to the
scan folders.

    python tools/autocrop.py --root "C:/Users/pmaha/Pictures/Scans"
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from restorepictures import io  # noqa: E402
from restorepictures.analysis import subject  # noqa: E402
from restorepictures.crop import Quad  # noqa: E402

WORK = 900
CHROMA = 14.0
MIN_AREA = 0.015
GROW = 0.03
PREVIEW_MAX = 1400
STATE_NAME = "autocrop.json"

# Two albums, two different jobs. MOUNTED is for small vivid prints stuck on a
# page, where colour alone separates them. PAGES is for albums where one print
# fills each page and the prints are too faded for colour to find: there the
# reliable structure is the album against the backdrop, split at the fold.
MOUNTED, PAGES = "mounted", "pages"
MODES = (MOUNTED, PAGES)

BACKDROP_TOLERANCE = 22.0
PAGE_INSET = 0.035


# ---- finding the photographs ------------------------------------------------

def find_quads(image: np.ndarray) -> list[list[list[float]]]:
    """Propose one quad per photograph mounted on the page, biggest first."""
    scale = WORK / max(image.shape[:2])
    small = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)),
                       interpolation=cv2.INTER_AREA)

    _, a, b = cv2.split(cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB))
    chroma = np.hypot(a.astype(np.float32) - 128.0, b.astype(np.float32) - 128.0)
    mask = (cv2.GaussianBlur(chroma, (0, 0), 4) > CHROMA).astype(np.uint8) * 255

    span = max(small.shape[:2])
    speck = max(3, (span // 110) | 1)
    gap = max(3, (span // 20) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((speck, speck), np.uint8))
    # Close hard: a photograph holds neutral patches - a white shirt, a grey sky -
    # that must not break it into separate pieces.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8))

    area = small.shape[0] * small.shape[1]
    found = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < area * MIN_AREA:
            continue
        (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
        if min(w, h) < 40:
            continue
        # Err generous: pulling a corner in is easier than hunting for a lost edge.
        box = cv2.boxPoints(((cx, cy), (w * (1 + GROW), h * (1 + GROW)), angle)) / scale
        found.append((cv2.contourArea(contour), box))

    found.sort(key=lambda f: -f[0])
    return [[[round(float(x), 1), round(float(y), 1)] for x, y in box] for _, box in found]


def _face_confidence(image: np.ndarray) -> float:
    """Summed confidence of faces this detector is sure about.

    The pipeline's own find_faces runs at 0.5 so mould-covered faces still
    register, but at 0.5 it also answers yes to a face lying on its side, which
    is useless as a compass. At 0.8 it either knows which way is up or says
    nothing, and saying nothing is the right answer when it cannot tell.
    """
    path = subject.model_path()
    if path is None:
        return 0.0

    height, width = image.shape[:2]
    detector = cv2.FaceDetectorYN.create(str(path), "", (width, height), score_threshold=0.8)
    detector.setInputSize((width, height))
    _, faces = detector.detect(image)
    if faces is None:
        return 0.0

    floor = min(width, height) * 0.04
    return sum(float(f[14]) for f in faces if min(f[2], f[3]) > floor)


def _largest_component(mask: np.ndarray) -> np.ndarray | None:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if count < 2:
        return None
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return (labels == biggest).astype(np.uint8) * 255


def _album_mask(small: np.ndarray) -> np.ndarray | None:
    """The album, found as whatever is not the surface it is lying on.

    The backdrop is sampled from the edges of the scan rather than assumed to be
    white, because the lid cannot close over a bound book and the colour is
    whatever the room happens to be.
    """
    lab = cv2.cvtColor(cv2.GaussianBlur(small, (7, 7), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    height, width = lab.shape[:2]
    edge = max(4, int(min(height, width) * 0.02))
    border = np.vstack([lab[:edge].reshape(-1, 3), lab[-edge:].reshape(-1, 3),
                        lab[:, :edge].reshape(-1, 3), lab[:, -edge:].reshape(-1, 3)])
    backdrop = np.median(border, axis=0)

    mask = (np.linalg.norm(lab - backdrop, axis=2) > BACKDROP_TOLERANCE).astype(np.uint8) * 255
    k = max(3, (max(height, width) // 70) | 1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k * 2 + 1, k * 2 + 1), np.uint8))
    return _largest_component(mask)


def _fold_row(small: np.ndarray, album: np.ndarray) -> int | None:
    """The row across the album carrying the least picture: the gutter."""
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    mean = cv2.boxFilter(grey, -1, (15, 15))
    rough = np.sqrt(np.maximum(cv2.boxFilter(grey * grey, -1, (15, 15)) - mean * mean, 0))

    rows = np.where(album.any(axis=1))[0]
    if len(rows) == 0:
        return None
    top, bottom = int(rows.min()), int(rows.max())
    lo, hi = int(top + (bottom - top) * 0.3), int(top + (bottom - top) * 0.7)
    if hi <= lo:
        return None
    scores = [float(rough[y][album[y] > 0].mean()) if (album[y] > 0).sum() > 10 else 1e9
              for y in range(lo, hi)]
    return lo + int(np.argmin(scores))


def find_pages(image: np.ndarray) -> list[list[list[float]]]:
    """One box per album page, for albums where a print fills the page."""
    scale = WORK / max(image.shape[:2])
    small = cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)),
                       interpolation=cv2.INTER_AREA)
    album = _album_mask(small)
    if album is None:
        return []

    rows = np.where(album.any(axis=1))[0]
    top, bottom = int(rows.min()), int(rows.max())
    split = _fold_row(small, album)
    bands = [(top, split), (split, bottom)] if split and top < split < bottom else [(top, bottom)]

    out = []
    for y0, y1 in bands:
        band = album[y0:y1]
        cols = np.where(band.any(axis=0))[0]
        within = np.where(band.any(axis=1))[0]
        if len(cols) == 0 or len(within) == 0:
            continue
        x0, x1 = int(cols.min()), int(cols.max())
        ya, yb = y0 + int(within.min()), y0 + int(within.max())
        if min(x1 - x0, yb - ya) < 60:
            continue
        pad_x, pad_y = (x1 - x0) * PAGE_INSET, (yb - ya) * PAGE_INSET
        corners = [[x0 + pad_x, ya + pad_y], [x1 - pad_x, ya + pad_y],
                   [x1 - pad_x, yb - pad_y], [x0 + pad_x, yb - pad_y]]
        out.append([[round(x / scale, 1), round(y / scale, 1)] for x, y in corners])
    return out


def upright_turn(image: np.ndarray, points) -> int:
    """Which quarter turn puts the faces the right way up, or 0 if unsure.

    Album photographs are mounted whichever way fits the page, so most come out
    sideways and turning them by hand is the dullest part of the job.
    """
    try:
        crop = Quad(tuple((float(x), float(y)) for x, y in points)).apply(image)
    except (TypeError, ValueError, IndexError, cv2.error):
        return 0
    if crop.size == 0:
        return 0

    scale = 800 / max(crop.shape[:2])
    if scale < 1:
        crop = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                          interpolation=cv2.INTER_AREA)

    best, best_score = 0, 0.0
    for turn in (0, 90, 180, 270):
        score = _face_confidence(Quad.full(crop.shape[:2]).turned(turn).apply(crop))
        if score > best_score:
            best, best_score = turn, score
    return best


def propose(image: np.ndarray, mode: str = MOUNTED) -> list[dict]:
    boxes = find_pages(image) if mode == PAGES else find_quads(image)
    return [{"points": pts, "rotate": upright_turn(image, pts)} for pts in boxes]


# ---- state ------------------------------------------------------------------

class Album:
    """The scans on disk and the boxes proposed or adjusted for each."""

    def __init__(self, src: Path, out: Path, state_dir: Path):
        self.src = src
        self.out = out
        self.state_dir = state_dir
        self.lock = threading.RLock()
        self.boxes: dict[str, list[dict]] = {}
        self.mode = MOUNTED
        self.out.mkdir(parents=True, exist_ok=True)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self._load()

    @property
    def state_path(self) -> Path:
        # Kept apart from the export folder: exports go into the restore
        # project's raw-input, which must hold photographs and nothing else.
        return self.state_dir / STATE_NAME

    def _load(self) -> None:
        if not self.state_path.exists():
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except ValueError:
            return
        if isinstance(raw, dict) and "scans" in raw:
            self.mode = raw.get("mode", MOUNTED)
            self.boxes = raw.get("scans", {})
        else:
            self.boxes = raw if isinstance(raw, dict) else {}

    def save(self) -> None:
        with self.lock:
            payload = {"mode": self.mode, "scans": self.boxes}
            temp = self.state_path.with_suffix(".tmp")
            temp.write_text(json.dumps(payload, indent=1), encoding="utf-8")
            temp.replace(self.state_path)

    def set_mode(self, mode: str) -> None:
        with self.lock:
            self.mode = mode if mode in MODES else MOUNTED
        self.save()

    def files(self) -> list[Path]:
        """Re-read every time: the folder is being scanned into while this runs."""
        if not self.src.exists():
            return []
        return sorted(p for p in self.src.iterdir()
                      if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"})

    def image(self, name: str) -> np.ndarray | None:
        path = self.src / name
        if path.parent != self.src or not path.exists():
            return None
        source = next(io.load(path), None)
        return None if source is None else source.image

    def detect(self, name: str) -> list[dict]:
        image = self.image(name)
        if image is None:
            return []
        boxes = propose(image, self.mode)
        with self.lock:
            self.boxes[name] = boxes
        self.save()
        return boxes

    def set_boxes(self, name: str, boxes: list[dict]) -> None:
        with self.lock:
            self.boxes[name] = boxes
        self.save()

    def exports_of(self, name: str) -> list[Path]:
        stem = Path(name).stem
        return sorted(self.out.glob(f"{stem}_*.png"))

    def export(self, name: str) -> list[str]:
        image = self.image(name)
        if image is None:
            return []
        for old in self.exports_of(name):
            old.unlink(missing_ok=True)

        written = []
        for index, box in enumerate(self.boxes.get(name, []), start=1):
            try:
                quad = Quad(tuple((float(x), float(y)) for x, y in box["points"]),
                            int(box.get("rotate", 0)) % 360)
            except (TypeError, ValueError, IndexError):
                continue
            crop = quad.clamp(image.shape[:2]).apply(image)
            if crop.size == 0 or min(crop.shape[:2]) < 32:
                continue
            target = self.out / f"{Path(name).stem}_{index}.png"
            io.write(crop, target)
            written.append(target.name)
        return written


class Library:
    """Every album folder under one root, found again on each look.

    Folders appear while this is running - a new album is just a new folder -
    so the list is never cached, and an Album is built the first time one is
    asked for and then kept for its boxes.
    """

    def __init__(self, root: Path, out: Path, state_root: Path, ignore: set[str]):
        self.root = root
        self.out = out
        self.state_root = state_root
        self.ignore = {name.lower() for name in ignore}
        self.lock = threading.RLock()
        self.albums: dict[str, Album] = {}

    def names(self) -> list[str]:
        if not self.root.is_dir():
            return []
        return sorted(
            d.name for d in self.root.iterdir()
            if d.is_dir() and d.name.lower() not in self.ignore and not d.name.startswith(".")
        )

    def album(self, name: str) -> Album | None:
        if name not in self.names():
            return None
        with self.lock:
            if name not in self.albums:
                self.albums[name] = Album(self.root / name, self.out, self.state_root / name)
            return self.albums[name]

    def all(self) -> list[tuple[str, Album]]:
        return [(name, album) for name in self.names()
                if (album := self.album(name)) is not None]


# ---- server -----------------------------------------------------------------

class Handler(BaseHTTPRequestHandler):
    library: Library
    server_version = "AlbumAutocrop"

    def log_message(self, *args) -> None:
        pass

    def _send(self, body: bytes, kind: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError):
            pass

    def _json(self, payload, code: int = 200) -> None:
        self._send(json.dumps(payload).encode(), "application/json", code)

    def _body(self) -> bytes:
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _guard(self, handler) -> None:
        try:
            handler()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass
        except Exception as exc:
            traceback.print_exc()
            try:
                self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
            except OSError:
                pass

    def do_GET(self) -> None:
        self._guard(self._get)

    def do_POST(self) -> None:
        self._guard(self._post)

    def _get(self) -> None:
        route = unquote(urlparse(self.path).path)

        if route in ("/", "/index.html"):
            self._send(PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return

        if route == "/api/scans":
            albums = []
            for name, album in self.library.all():
                scans = []
                for path in album.files():
                    if path.name not in album.boxes:
                        album.detect(path.name)
                    scans.append({
                        "name": path.name,
                        "added": path.stat().st_mtime,
                        "boxes": album.boxes.get(path.name, []),
                        "exported": [p.name for p in album.exports_of(path.name)],
                    })
                albums.append({"album": name, "mode": album.mode, "scans": scans})
            self._json({"albums": albums, "root": str(self.library.root),
                        "out": str(self.library.out),
                        "ignored": sorted(self.library.ignore)})
            return

        if route.startswith("/api/preview/"):
            album, name = self._target(route, "/api/preview/")
            image = None if album is None else album.image(name)
            if image is None:
                self._json({"error": "no such scan"}, 404)
                return
            self._send(io.encode(self._shrink(image), ".jpg", 86), "image/jpeg")
            return

        if route.startswith("/api/size/"):
            album, name = self._target(route, "/api/size/")
            image = None if album is None else album.image(name)
            if image is None:
                self._json({"error": "no such scan"}, 404)
                return
            self._json({"width": image.shape[1], "height": image.shape[0]})
            return

        if route.startswith("/api/crop/"):
            name = route[len("/api/crop/"):]
            target = self.library.out / name
            if target.parent != self.library.out or not target.exists():
                self._json({"error": "not exported"}, 404)
                return
            image = io.read(target)
            if image is None:
                self._json({"error": "cannot read it back"}, 404)
                return
            self._send(io.encode(self._shrink(image), ".jpg", 88), "image/jpeg")
            return

        self._json({"error": "no such page"}, 404)

    def _shrink(self, image: np.ndarray) -> np.ndarray:
        scale = PREVIEW_MAX / max(image.shape[:2])
        if scale >= 1:
            return image
        return cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)),
                          interpolation=cv2.INTER_AREA)

    def _target(self, route: str, prefix: str) -> tuple[Album | None, str]:
        """Routes carry the album and then the scan: /api/thing/<album>/<name>."""
        rest = route[len(prefix):]
        album_name, _, name = rest.partition("/")
        return self.library.album(album_name), name

    def _post(self) -> None:
        route = unquote(urlparse(self.path).path)

        if route.startswith("/api/detect/"):
            album, name = self._target(route, "/api/detect/")
            if album is None:
                self._json({"error": "no such album"}, 404)
                return
            self._json({"boxes": album.detect(name)})
            return

        if route == "/api/mode":
            payload = json.loads(self._body() or b"{}")
            album = self.library.album(payload.get("album", ""))
            if album is None:
                self._json({"error": "no such album"}, 404)
                return
            album.set_mode(payload.get("mode", MOUNTED))
            redo = []
            if payload.get("redetect"):
                for path in album.files():
                    # Anything already exported has been looked at, so leave it be.
                    if not album.exports_of(path.name):
                        album.detect(path.name)
                        redo.append(path.name)
            self._json({"mode": album.mode, "redetected": redo})
            return

        if route.startswith("/api/boxes/"):
            album, name = self._target(route, "/api/boxes/")
            if album is None:
                self._json({"error": "no such album"}, 404)
                return
            payload = json.loads(self._body() or b"{}")
            album.set_boxes(name, payload.get("boxes", []))
            self._json({"saved": True})
            return

        if route.startswith("/api/export/"):
            album, name = self._target(route, "/api/export/")
            if album is None:
                self._json({"error": "no such album"}, 404)
                return
            self._json({"written": album.export(name)})
            return

        if route == "/api/export-all":
            payload = json.loads(self._body() or b"{}")
            only = payload.get("album")
            written = []
            for name, album in self.library.all():
                if only and name != only:
                    continue
                for path in album.files():
                    written += album.export(path.name)
            self._json({"written": written})
            return

        self._json({"error": "no such action"}, 404)


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        print("request failed:", traceback.format_exc().strip().splitlines()[-1])


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Album auto-cropper</title>
<style>
:root { color-scheme: dark; --bg:#0f1115; --panel:#171a21; --panel2:#1e222b; --line:#2a2f3a;
        --ink:#e8eaef; --dim:#8b93a3; --accent:#4c9aff; --ok:#46c87c; --bad:#f2615a; }
* { box-sizing:border-box; } [hidden] { display:none !important; } .grow { flex:1; }
body { margin:0; background:var(--bg); color:var(--ink);
       font:14px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif; }
button { font:inherit; cursor:pointer; border-radius:8px; border:1px solid var(--line);
         background:var(--panel2); color:var(--ink); padding:7px 13px; }
button:hover:not(:disabled) { border-color:var(--accent); }
button:disabled { opacity:.4; cursor:default; }
button.primary { background:var(--accent); border-color:var(--accent); color:#08101c; font-weight:650; }
button.small { padding:4px 10px; font-size:13px; }
header.bar { display:flex; align-items:center; gap:14px; padding:12px 20px; background:var(--panel);
             border-bottom:1px solid var(--line); position:sticky; top:0; z-index:20; }
.brand { font-weight:700; } .path { color:var(--dim); font-size:12.5px; }
main { display:flex; height:calc(100vh - 53px); }
.list { width:240px; border-right:1px solid var(--line); overflow:auto; background:var(--panel); }
.row { padding:9px 14px; border-bottom:1px solid var(--line); cursor:pointer; font-size:12.5px; }
.row:hover { background:var(--panel2); } .row.on { background:var(--panel2); border-left:3px solid var(--accent); }
.row .n { font-weight:600; word-break:break-all; } .row .s { color:var(--dim); }
.row .s.done { color:var(--ok); }
.album-head { position:sticky; top:0; background:var(--panel2); border-bottom:1px solid var(--line);
              padding:7px 14px; font-size:11.5px; font-weight:700; letter-spacing:.04em;
              text-transform:uppercase; color:var(--dim); display:flex; gap:8px; align-items:center; }
.album-head .count { font-weight:500; text-transform:none; letter-spacing:0; }
.work { flex:1; display:flex; flex-direction:column; overflow:hidden; }
.tools { display:flex; align-items:center; gap:9px; padding:10px 16px; border-bottom:1px solid var(--line); }
.canvas { flex:1; display:grid; place-items:center; overflow:auto; padding:16px; }
.stage { position:relative; line-height:0; box-shadow:0 0 0 1px var(--line); }
.stage img { display:block; max-width:100%; max-height:calc(100vh - 190px); }
svg.ov { position:absolute; inset:0; width:100%; height:100%; }
svg.ov polygon { fill:rgba(76,154,255,.10); stroke:var(--accent); stroke-width:2;
                 vector-effect:non-scaling-stroke; cursor:move; }
svg.ov polygon.on { fill:rgba(70,200,124,.14); stroke:var(--ok); }
.handle { position:absolute; width:22px; height:22px; margin:-11px 0 0 -11px; border-radius:50%;
          border:2px solid var(--accent); background:rgba(10,14,20,.85); cursor:grab;
          touch-action:none; display:grid; place-items:center; font-size:9px; color:var(--accent); }
.handle:hover { background:var(--accent); color:#08101c; }
.tag { position:absolute; transform:translate(-50%,-50%); background:rgba(10,12,16,.85);
       border:1px solid var(--line); border-radius:20px; padding:2px 9px; font-size:11.5px;
       color:var(--ink); pointer-events:none; }
footer { padding:9px 16px; border-top:1px solid var(--line); background:var(--panel);
         color:var(--dim); font-size:12.5px; display:flex; gap:14px; align-items:center; }
.toast { position:fixed; bottom:20px; left:50%; transform:translateX(-50%); background:var(--panel2);
         border:1px solid var(--line); border-radius:8px; padding:9px 16px; opacity:0;
         transition:opacity .2s; pointer-events:none; z-index:90; }
.toast.show { opacity:1; } .toast.bad { border-color:var(--bad); color:var(--bad); }
.toast.ok { border-color:var(--ok); }
.thumbs { display:flex; gap:8px; padding:8px 16px; overflow-x:auto; border-top:1px solid var(--line); }
.thumbs img { height:96px; border:1px solid var(--line); border-radius:6px; }
select { font:inherit; background:var(--panel2); color:var(--ink); border:1px solid var(--line);
         border-radius:8px; padding:4px 7px; margin-left:6px; }
</style></head><body>

<header class="bar">
  <span class="brand">Album auto-cropper</span>
  <span class="path" id="paths"></span>
  <span class="grow"></span>
  <label class="path">Album type
    <select id="mode">
      <option value="mounted">photos mounted on a page</option>
      <option value="pages">one photo per page</option>
    </select>
  </label>
  <button class="small" id="rescan">Re-detect this scan</button>
  <button class="small" id="exportAlbum">Export this album</button>
  <button class="primary" id="exportAll">Export everything</button>
</header>

<main>
  <div class="list" id="list"></div>
  <div class="work">
    <div class="tools">
      <span id="album" class="path"></span>
      <span id="title" style="font-weight:650"></span>
      <span class="path" id="count"></span>
      <span class="grow"></span>
      <button class="small" id="turnL">&#8634;</button>
      <button class="small" id="turnR">&#8635;</button>
      <button class="small" id="addBox">Add a box</button>
      <button class="small" id="splitBox">Split</button>
      <button class="small" id="delBox">Remove selected</button>
      <button class="primary" id="exportOne">Export this scan</button>
    </div>
    <div class="canvas">
      <div class="stage" id="stage">
        <img id="img" alt="">
        <svg class="ov" id="ov" preserveAspectRatio="none"></svg>
        <div id="handles"></div>
      </div>
    </div>
    <div class="thumbs" id="thumbs"></div>
    <footer>
      <span>Drag a corner to adjust &middot; drag inside a box to move it &middot; the turn buttons set which way is up</span>
      <span class="grow"></span>
      <span id="hint"></span>
    </footer>
  </div>
</main>

<div class="toast" id="toast"></div>
<script>
const el = (id) => document.getElementById(id);
let albums = [], scans = [], current = null, boxes = [], selected = 0;
let size = { width: 0, height: 0 };
const key = (s) => s.album + '/' + s.name;
const at = (k) => scans.find((s) => key(s) === k);
const url = (what, s) => '/api/' + what + '/' + encodeURIComponent(s.album) + '/' + encodeURIComponent(s.name);

function toast(msg, kind='') {
  const t = el('toast'); t.textContent = msg; t.className = 'toast show ' + kind;
  clearTimeout(t._t); t._t = setTimeout(() => t.className = 'toast ' + kind, 2400);
}
const api = async (p, o={}) => {
  const r = await fetch(p, o);
  if (!r.ok) throw new Error(((await r.json().catch(()=>({}))).error) || r.statusText);
  return r.json();
};

async function refresh(keep=true) {
  const data = await api('/api/scans');
  albums = data.albums;
  scans = albums.flatMap((a) => a.scans.map((s) => ({ ...s, album: a.album })));
  el('paths').textContent = data.root + '  \u2192  ' + data.out
    + (data.ignored.length ? '   (ignoring ' + data.ignored.join(', ') + ')' : '');

  const list = el('list'); list.innerHTML = '';
  for (const a of albums) {
    const head = document.createElement('div');
    head.className = 'album-head';
    const done = a.scans.filter((s) => s.exported.length).length;
    head.innerHTML = `${a.album}<span class="grow"></span>
      <span class="count">${done}/${a.scans.length}</span>`;
    list.append(head);
    for (const s of a.scans) {
      const full = { ...s, album: a.album };
      const row = document.createElement('div');
      row.className = 'row' + (key(full) === current ? ' on' : '');
      row.innerHTML = `<div class="n">${s.name}</div>
        <div class="s ${s.exported.length ? 'done' : ''}">${s.boxes.length} found${
          s.exported.length ? ` \u00b7 ${s.exported.length} exported` : ''}</div>`;
      row.onclick = () => open(key(full));
      list.append(row);
    }
  }

  const here = current && at(current);
  const album = here && albums.find((a) => a.album === here.album);
  if (album && el('mode').value !== album.mode) el('mode').value = album.mode;

  if (!keep || !here) {
    if (scans.length) open(key(scans[0]));
  }
}

async function open(k) {
  current = k; selected = 0;
  const s = at(k);
  if (!s) return;
  boxes = JSON.parse(JSON.stringify(s.boxes || []));
  el('title').textContent = s.name;
  el('album').textContent = s.album;
  const album = albums.find((a) => a.album === s.album);
  if (album) el('mode').value = album.mode;
  size = await api(url('size', s));
  await new Promise(r => { el('img').onload = r; el('img').onerror = r;
                           el('img').src = url('preview', s) + '?t=' + Date.now(); });
  draw(); showThumbs(s); refreshListMarks();
}

function refreshListMarks() {
  const rows = [...el('list').querySelectorAll('.row')];
  rows.forEach((row, i) => row.classList.toggle('on', scans[i] && key(scans[i]) === current));
}

function showThumbs(s) {
  const t = el('thumbs'); t.innerHTML = '';
  for (const f of (s ? s.exported : [])) {
    const i = document.createElement('img');
    i.src = '/api/crop/' + encodeURIComponent(f) + '?t=' + Date.now();
    i.title = f; t.append(i);
  }
}

function draw() {
  const img = el('img'), r = img.getBoundingClientRect();
  const sx = r.width / size.width, sy = r.height / size.height;
  el('ov').setAttribute('viewBox', `0 0 ${r.width} ${r.height}`);
  el('ov').innerHTML = '';
  el('handles').innerHTML = '';
  el('count').textContent = boxes.length ? `${boxes.length} photo${boxes.length>1?'s':''} found` : 'nothing found \u2014 add a box';

  boxes.forEach((box, bi) => {
    const poly = document.createElementNS('http://www.w3.org/2000/svg', 'polygon');
    poly.setAttribute('points', box.points.map(([x,y]) => `${x*sx},${y*sy}`).join(' '));
    if (bi === selected) poly.classList.add('on');
    poly.onpointerdown = (e) => { selected = bi; dragBox(e, bi); };
    el('ov').append(poly);

    // Along the top edge, not dead centre, where it would sit on someone's face.
    const top = [...box.points].sort((a,b) => a[1]-b[1]).slice(0,2);
    const tag = document.createElement('div');
    tag.className = 'tag';
    tag.style.left = ((top[0][0]+top[1][0])/2*sx)+'px';
    tag.style.top  = ((top[0][1]+top[1][1])/2*sy - 15)+'px';
    tag.textContent = `${bi+1}${box.rotate ? ' \u00b7 turned ' + box.rotate + '\u00b0' : ''}`;
    el('handles').append(tag);

    if (bi !== selected) return;
    box.points.forEach(([x,y], pi) => {
      const h = document.createElement('div');
      h.className = 'handle'; h.textContent = pi+1;
      h.style.left = (x*sx)+'px'; h.style.top = (y*sy)+'px';
      h.onpointerdown = (e) => dragCorner(e, bi, pi);
      el('handles').append(h);
    });
  });
}

function toSource(e) {
  const r = el('img').getBoundingClientRect();
  return [ Math.max(0, Math.min(size.width,  (e.clientX - r.left) / r.width  * size.width)),
           Math.max(0, Math.min(size.height, (e.clientY - r.top)  / r.height * size.height)) ];
}

function dragCorner(e, bi, pi) {
  e.preventDefault(); e.stopPropagation();
  const move = (ev) => { boxes[bi].points[pi] = toSource(ev); draw(); };
  const up = () => { removeEventListener('pointermove', move); removeEventListener('pointerup', up); save(); };
  addEventListener('pointermove', move); addEventListener('pointerup', up);
}

function dragBox(e, bi) {
  e.preventDefault();
  let [px, py] = toSource(e);
  const move = (ev) => {
    const [x, y] = toSource(ev);
    boxes[bi].points = boxes[bi].points.map(([a,b]) => [a + (x-px), b + (y-py)]);
    px = x; py = y; draw();
  };
  const up = () => { removeEventListener('pointermove', move); removeEventListener('pointerup', up); save(); };
  addEventListener('pointermove', move); addEventListener('pointerup', up);
  draw();
}

async function save() {
  const s = current && at(current);
  if (!s) return;
  await api(url('boxes', s), { method: 'POST', body: JSON.stringify({ boxes }) });
  s.boxes = JSON.parse(JSON.stringify(boxes));
}

el('addBox').onclick = () => {
  const w = size.width, h = size.height;
  boxes.push({ points: [[w*.3,h*.3],[w*.7,h*.3],[w*.7,h*.7],[w*.3,h*.7]], rotate: 0 });
  selected = boxes.length - 1; draw(); save();
};
// Two prints mounted touching have no gap between them to find, so splitting a
// box by hand is quicker than any heuristic worth writing.
el('splitBox').onclick = () => {
  const box = boxes[selected];
  if (!box) return;
  const p = box.points;
  const mid = (a, b) => [(a[0]+b[0])/2, (a[1]+b[1])/2];
  const side = (a, b) => Math.hypot(a[0]-b[0], a[1]-b[1]);
  // Cut across the longer way round, which is where a second print will be.
  const horizontal = side(p[0], p[1]) < side(p[1], p[2]);
  const [a, b, c, d] = p;
  const parts = horizontal
    ? [[a, b, mid(b, c), mid(a, d)], [mid(a, d), mid(b, c), c, d]]
    : [[a, mid(a, b), mid(d, c), d], [mid(a, b), b, c, mid(d, c)]];
  boxes.splice(selected, 1, ...parts.map((pts) => ({ points: pts, rotate: box.rotate || 0 })));
  draw(); save();
  toast('Split in two \u2014 drag the edges to fit');
};

el('delBox').onclick = () => {
  if (!boxes.length) return;
  boxes.splice(selected, 1); selected = Math.max(0, selected - 1); draw(); save();
};
const turn = (by) => {
  if (!boxes[selected]) return;
  boxes[selected].rotate = (((boxes[selected].rotate || 0) + by) % 360 + 360) % 360;
  draw(); save();
};
el('turnL').onclick = () => turn(-90);
el('turnR').onclick = () => turn(90);

el('mode').onchange = async () => {
  const s = current && at(current);
  if (!s) return;
  const r = await api('/api/mode', { method: 'POST',
    body: JSON.stringify({ album: s.album, mode: el('mode').value, redetect: true }) });
  toast(`${s.album}: re-detected ${r.redetected.length} scan(s)`, 'ok');
  await refresh();
  if (current) await open(current);
};

el('rescan').onclick = async () => {
  const s = current && at(current);
  if (!s) return;
  const r = await api(url('detect', s), { method: 'POST' });
  boxes = r.boxes; selected = 0; draw();
  toast(`${boxes.length} found`, 'ok');
};
el('exportOne').onclick = async () => {
  const s = current && at(current);
  if (!s) return;
  await save();
  const r = await api(url('export', s), { method: 'POST' });
  toast(`Wrote ${r.written.length}`, 'ok');
  await refresh();
  if (current) showThumbs(at(current));
};
el('exportAlbum').onclick = async () => {
  const s = current && at(current);
  if (!s) return;
  toast(`Exporting ${s.album}\u2026`);
  const r = await api('/api/export-all', { method: 'POST',
    body: JSON.stringify({ album: s.album }) });
  toast(`Wrote ${r.written.length} photos from ${s.album}`, 'ok');
  await refresh();
};
el('exportAll').onclick = async () => {
  toast('Exporting every album\u2026');
  const r = await api('/api/export-all', { method: 'POST', body: JSON.stringify({}) });
  toast(`Wrote ${r.written.length} photos`, 'ok');
  await refresh();
};

addEventListener('keydown', (e) => {
  if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
    const i = scans.findIndex(s => key(s) === current);
    const next = scans[i + (e.key === 'ArrowDown' ? 1 : -1)];
    if (next) { e.preventDefault(); open(key(next)); }
  }
  if (e.key === 'Tab' && boxes.length) { e.preventDefault(); selected = (selected+1) % boxes.length; draw(); }
});
addEventListener('resize', draw);

refresh(false);
// The folder is being scanned into while this runs, so keep looking.
setInterval(() => refresh(true), 5000);
</script></body></html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="folder holding one subfolder per album")
    parser.add_argument("--out", type=Path, default=None,
                        help="where the cropped photos go (default: the restore project's raw-input)")
    parser.add_argument("--ignore", default="ignore",
                        help="comma-separated album folders to leave alone")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        print(f"no such folder: {root}")
        return 1
    project = Path(__file__).resolve().parent.parent
    # Straight into the restore project, so a crop is ready to restore the
    # moment it is exported and nothing has to be copied by hand.
    out = (args.out or project / "raw-input").resolve()
    state_root = (project / "cropped-output").resolve()
    ignore = {part.strip() for part in args.ignore.split(",") if part.strip()}

    Handler.library = Library(root, out, state_root, ignore)
    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except OSError as exc:
        print(f"cannot listen on port {args.port}: {exc}")
        return 1

    url = f"http://127.0.0.1:{args.port}/"
    found = Handler.library.names()
    print(f"Album auto-cropper on {url}")
    print(f"  albums  {root}  ({len(found)}: {', '.join(found) or 'none yet'})")
    print(f"  ignored {', '.join(sorted(ignore)) or 'nothing'}")
    print(f"  crops   {out}")
    print(f"  boxes   {state_root}")
    print("New folders and new scans are picked up while this runs.")
    print("Ctrl+C to stop")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
