from __future__ import annotations

import json
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

from .. import crop as cropping
from .. import handoff, io, providers, remote, watermark
from ..analysis import damage, subject
from ..config import GEMINI_API_KEY, GEMINI_IMAGE_SIZE, GEMINI_MODEL, Options
from .items import Store, safe_name
from .jobs import Queue

ASSETS = Path(__file__).resolve().parent / "assets"
MAX_UPLOAD = 256 * 1024 * 1024
PREVIEW_MAX = 1400

BLANK_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da6364f80f00010101005a4df6a30000000049454e44ae426082"
)


class Handler(BaseHTTPRequestHandler):
    store: Store
    queue: Queue
    options: Options
    out_dir: Path
    final_dir: Path
    finished_dir: Path

    server_version = "RestorePictures"

    def log_message(self, *args) -> None:
        pass

    # ---- plumbing -------------------------------------------------------

    def send_response(self, code, message=None) -> None:  # noqa: D102 - stdlib override
        self._responded = True
        super().send_response(code, message)

    def _guard(self, handler) -> None:
        """No single request may kill the server or hang the browser.

        Without this an unexpected exception closed the socket with no reply, and
        the page simply stopped working with nothing on screen to explain it.
        """
        self._responded = False
        try:
            handler()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass
        except Exception as exc:
            traceback.print_exc()
            if not self._responded:
                try:
                    self._fail(500, f"{type(exc).__name__}: {exc}")
                except OSError:
                    pass

    def _send(self, body: bytes, kind: str, code: int = 200, cacheable: bool = False) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        # Image URLs carry a ?v= stamp taken from the files they were built from,
        # so the address changes whenever the picture does and caching is safe.
        # Everything else must never be cached, or the page shows stale results.
        fresh = cacheable and "v=" in (urlparse(self.path).query or "")
        self.send_header("Cache-Control",
                         "private, max-age=31536000, immutable" if fresh else "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionAbortedError):
            pass

    def _json(self, payload, code: int = 200) -> None:
        self._send(json.dumps(payload).encode("utf-8"), "application/json", code)

    def _fail(self, code: int, message: str) -> None:
        self._json({"error": message}, code)

    def _body(self) -> bytes | None:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_UPLOAD:
            return None
        return self.rfile.read(length)

    @property
    def route(self) -> str:
        return unquote(urlparse(self.path).path)

    # ---- image helpers --------------------------------------------------

    def _source_image(self, name: str) -> np.ndarray | None:
        path = self.store.path_of(name)
        if path is None or not path.exists():
            return None
        source = next(io.load(path), None)
        return None if source is None else source.image

    def _preview(self, image: np.ndarray) -> np.ndarray:
        scale = PREVIEW_MAX / max(image.shape[:2])
        if scale >= 1:
            return image
        return cv2.resize(image, (int(image.shape[1] * scale), int(image.shape[0] * scale)),
                          interpolation=cv2.INTER_AREA)

    def _cached_jpeg(self, key: str, stamp: float, build) -> bytes | None:
        """Serve a downscaled preview from disk, rebuilding only when the source moves.

        A full-resolution scan takes a second or more to decode, and the grid asks
        for one per card on every refresh, which made the whole page feel broken.
        `~` cannot occur in an item name, so it safely separates name from stamp.
        """
        cache = self.out_dir / "previews"
        target = cache / f"{key}~{int(stamp)}.jpg"
        try:
            return target.read_bytes()
        except OSError:
            pass

        body = build()
        if body is None:
            return None
        try:
            cache.mkdir(parents=True, exist_ok=True)
            for stale in cache.glob(f"{key}~*.jpg"):
                stale.unlink(missing_ok=True)
            target.write_bytes(body)
        except OSError:
            pass
        return body

    @staticmethod
    def _stamp(*paths: Path) -> float:
        return sum(p.stat().st_mtime for p in paths if p.exists())

    def _auto_masks(self, name: str) -> tuple[np.ndarray, np.ndarray] | None:
        image = self._source_image(name)
        if image is None:
            return None
        box = cropping.load(self.store.mask_dir, name)
        if box is not None:
            image = box.apply(image)
        report = damage.build_mask(image)
        protect = subject.protect_mask(image) if self.options.protect_faces else np.zeros(image.shape[:2], np.uint8)
        return report.region, protect

    # ---- GET ------------------------------------------------------------

    def do_GET(self) -> None:
        self._guard(self._get)

    def _get(self) -> None:
        route = self.route

        if route in ("/", "/index.html"):
            self._send((ASSETS / "index.html").read_bytes(), "text/html; charset=utf-8")
            return
        if route == "/app.js":
            self._send((ASSETS / "app.js").read_bytes(), "text/javascript; charset=utf-8")
            return
        if route == "/style.css":
            self._send((ASSETS / "style.css").read_bytes(), "text/css; charset=utf-8")
            return

        if route == "/api/state":
            self._json(self._state())
            return

        if route == "/api/health":
            url = self.options.inpaint_url
            self._json({"url": url, "reachable": bool(url) and remote.available(url),
                        "face_plugin": self.options.face_plugin,
                        "providers": [p.__dict__ for p in providers.available(
                            {"gemini_api_key": GEMINI_API_KEY, "model": GEMINI_MODEL,
                             "image_size": GEMINI_IMAGE_SIZE})]})
            return

        if route.startswith("/api/scan/"):
            self._serve_scan(route[len("/api/scan/"):].split("?")[0])
            return

        for prefix, kind in (("/api/source/", "source"), ("/api/final/", "final"),
                             ("/api/straight/", "straight"), ("/api/finished/", "finished"),
                             ("/api/mask/", "mask"), ("/api/protect/", "protect")):
            if route.startswith(prefix):
                self._serve_image(route[len(prefix):], kind)
                return

        self._fail(404, "no such page")

    def _measure_missing(self) -> None:
        """Fill in sizes for scans that predate them, or were dropped in by hand."""
        for item in self.store.snapshot():
            if item.width and item.height:
                continue
            path = self.store.path_of(item.name)
            probe = None if path is None else next(io.load(path), None)
            if probe is not None:
                item.width, item.height = probe.image.shape[1], probe.image.shape[0]
                self.store.save()

    def _scans(self) -> list[dict]:
        """The upload library: each scanned file, and the photos cut from it."""
        out = []
        for path in self.store.scan_files():
            photos = self.store.photos_of(path.name)
            out.append({
                "file": path.name,
                "size": path.stat().st_size,
                "added": path.stat().st_mtime,
                "photos": sorted(p.name for p in photos),
            })
        out.sort(key=lambda s: s["added"])
        return out

    def _state(self) -> dict:
        self._measure_missing()
        snapshot = self.queue.snapshot()
        by_name = {j["name"]: j for j in snapshot["jobs"]}

        items = []
        for item in self.store.snapshot():
            box = cropping.load(self.store.mask_dir, item.name)
            final = self.final_dir / f"{item.name}.{self.options.fmt}"
            mask = self.store.mask_dir / f"{item.name}_mask.png"
            protect = self.store.mask_dir / f"{item.name}_protect.png"
            crop_file = cropping.path_for(self.store.mask_dir, item.name)

            # A result produced before the corners or marks were last changed no
            # longer matches them, and calling it "restored" would be a lie.
            stale = False
            if final.exists():
                made = final.stat().st_mtime
                stale = any(
                    p.exists() and p.stat().st_mtime > made + 1
                    for p in (mask, protect, crop_file)
                )

            raw = self.store.raw_dir / item.source
            finished = self.finished_dir / f"{item.name}.png"

            items.append({
                **item.as_dict(),
                # Changes whenever anything the thumbnail is built from changes,
                # which is what lets the browser cache the picture itself.
                "stamp": int(self._stamp(raw, crop_file, final, finished)),
                "crop": box.as_dict() if box else None,
                "cropSize": list(box.size()) if box else None,
                "hasMask": mask.exists(),
                "hasProtect": protect.exists(),
                "hasFinal": final.exists(),
                "stale": stale,
                "hasFinished": finished.exists(),
                "job": by_name.get(item.name),
            })
        items.sort(key=lambda i: (i["created"], i["name"]))
        return {"items": items, "scans": self._scans(), "queue": snapshot}

    def _serve_scan(self, filename: str) -> None:
        safe = safe_name(Path(filename).stem) + Path(filename).suffix.lower()
        path = self.store.raw_dir / safe
        if not path.exists() or path.parent != self.store.raw_dir:
            self._fail(404, "scan not found")
            return
        source = next(io.load(path), None)
        if source is None:
            self._fail(404, "cannot read that scan")
            return
        self._send(io.encode(self._preview(source.image), ".jpg", 82), "image/jpeg")

    def _serve_image(self, name: str, kind: str) -> None:
        name = safe_name(name.split("?")[0])
        wants_auto = "auto=1" in self.path

        if kind in ("source", "straight"):
            raw = self.store.path_of(name)
            if raw is None or not raw.exists():
                self._fail(404, "scan not found")
                return

            crop_file = cropping.path_for(self.store.mask_dir, name)
            stamp = self._stamp(raw) if kind == "source" else self._stamp(raw, crop_file)

            def build_scan() -> bytes | None:
                image = self._source_image(name)
                if image is None:
                    return None
                if kind == "straight":
                    # The frame the user paints on: corners applied, tilt taken out.
                    quad = cropping.load(self.store.mask_dir, name)
                    if quad is not None:
                        image = quad.apply(image)
                return io.encode(self._preview(image), ".jpg", 90)

            body = self._cached_jpeg(f"{name}_{kind}", stamp, build_scan)
            if body is None:
                self._fail(404, "cannot read that scan")
                return
            self._send(body, "image/jpeg", cacheable=True)
            return

        if kind in ("final", "finished"):
            target = (self.finished_dir / f"{name}.png" if kind == "finished"
                      else self.final_dir / f"{name}.{self.options.fmt}")
            if not target.exists():
                self._fail(404, "not generated yet" if kind == "finished" else "not restored yet")
                return

            def build_result() -> bytes | None:
                image = io.read(target)
                return None if image is None else io.encode(self._preview(image), ".jpg", 92)

            body = self._cached_jpeg(f"{name}_{kind}", self._stamp(target), build_result)
            if body is None:
                self._fail(500, "that result cannot be read back")
                return
            self._send(body, "image/jpeg", cacheable=True)
            return

        edited = self.store.mask_dir / f"{name}_{'mask' if kind == 'mask' else 'protect'}.png"
        if edited.exists() and not wants_auto:
            self._send(edited.read_bytes(), "image/png")
            return

        auto = self._auto_masks(name)
        if auto is None:
            self._send(BLANK_PNG, "image/png")
            return
        region, protect = auto
        self._send(io.encode(region if kind == "mask" else protect, ".png"), "image/png")

    # ---- POST -----------------------------------------------------------

    def do_POST(self) -> None:
        self._guard(self._post)

    def _post(self) -> None:
        route = self.route

        if route.startswith("/api/upload/"):
            self._upload(route[len("/api/upload/"):])
            return

        for prefix, handler in (
            ("/api/mask/", lambda n: self._save_layer(n, "_mask.png")),
            ("/api/protect/", lambda n: self._save_layer(n, "_protect.png")),
            ("/api/crop/", self._save_crop),
            ("/api/submit/", self._submit),
            ("/api/cancel/", self._cancel),
            ("/api/duplicate/", self._duplicate),
            ("/api/delete/", self._delete),
        ):
            if route.startswith(prefix):
                handler(safe_name(route[len(prefix):]))
                return

        if route.startswith("/api/handoff/"):
            self._handoff(safe_name(route[len("/api/handoff/"):]))
            return
        if route.startswith("/api/finished/"):
            self._accept_finished(safe_name(route[len("/api/finished/"):]))
            return
        if route.startswith("/api/unmark/"):
            self._unmark(safe_name(route[len("/api/unmark/"):]))
            return
        if route.startswith("/api/add-photo/"):
            self._add_photo(route[len("/api/add-photo/"):].split("?")[0])
            return
        if route == "/api/submit-all":
            self._submit_all()
            return
        if route == "/api/clear-finished":
            self._json({"cleared": self.queue.clear_finished()})
            return

        self._fail(404, "no such action")

    def _upload(self, filename: str) -> None:
        body = self._body()
        if body is None:
            self._fail(413, "empty or oversized upload")
            return

        clean = safe_name(Path(filename).stem) + Path(filename).suffix.lower()
        target = self.store.raw_dir / clean
        counter = 2
        while target.exists():
            target = self.store.raw_dir / f"{Path(clean).stem}_{counter}{Path(clean).suffix}"
            counter += 1

        self.store.raw_dir.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)

        if next(io.load(target), None) is None:
            target.unlink(missing_ok=True)
            self._fail(400, f"{filename} is not an image this can read")
            return

        # Record the full-resolution size now: corner coordinates live in this
        # space, while the editor only ever sees a downscaled preview.
        probe = next(io.load(target), None)
        size = (0, 0) if probe is None else (probe.image.shape[1], probe.image.shape[0])

        item = self.store.add(target.name, time.time(), size=size)
        self._json({"item": item.as_dict()})

    def _save_layer(self, name: str, suffix: str) -> None:
        if self.store.get(name) is None:
            self._fail(404, "unknown item")
            return
        body = self._body()
        if body is None:
            self._fail(413, "empty or oversized mask")
            return
        self.store.mask_dir.mkdir(parents=True, exist_ok=True)
        (self.store.mask_dir / f"{name}{suffix}").write_bytes(body)
        self._json({"saved": True})

    def _save_crop(self, name: str) -> None:
        if self.store.get(name) is None:
            self._fail(404, "unknown item")
            return
        body = self._body()
        try:
            payload = json.loads((body or b"{}").decode("utf-8"))
        except ValueError:
            self._fail(400, "bad crop")
            return

        if payload.get("clear"):
            cropping.clear(self.store.mask_dir, name)
            self._json({"crop": None})
            return

        points = payload.get("points")
        if not isinstance(points, list) or len(points) != 4:
            self._fail(400, "crop needs four corner points")
            return
        try:
            quad = cropping.Quad(tuple((float(p[0]), float(p[1])) for p in points),  # type: ignore[arg-type]
                                 int(payload.get("rotate", 0)) % 360)
        except (TypeError, ValueError, IndexError):
            self._fail(400, "corner points must be pairs of numbers")
            return

        image = self._source_image(name)
        if image is None:
            self._fail(404, "scan not found")
            return

        quad = quad.clamp(image.shape[:2])
        width, height = quad.size()
        if width < 32 or height < 32:
            self._fail(400, "that selection is too small")
            return

        cropping.save(self.store.mask_dir, name, quad)
        # A new selection invalidates marks painted against the old frame.
        for suffix in ("_mask.png", "_protect.png"):
            (self.store.mask_dir / f"{name}{suffix}").unlink(missing_ok=True)
        self._json({"crop": quad.as_dict(), "width": width, "height": height})

    def _submit(self, name: str) -> None:
        path = self.store.path_of(name)
        if path is None:
            self._fail(404, "unknown item")
            return
        job, created = self.queue.submit(name, path)
        self._json({"queued": created, "job": job.name})

    def _submit_all(self) -> None:
        queued = 0
        fresh = {i["name"] for i in self._state()["items"] if i["hasFinal"] and not i["stale"]}
        for item in self.store.snapshot():
            if item.name in fresh:
                continue
            path = self.store.path_of(item.name)
            if path is None:
                continue
            _, created = self.queue.submit(item.name, path)
            queued += int(created)
        self._json({"queued": queued})

    def _bundle_for(self, name: str):
        final = self.final_dir / f"{name}.{self.options.fmt}"
        restored = io.read(final)
        if restored is None:
            return None
        # The mask the run actually used: hand-painted marks plus detection, with
        # protected faces taken back out. Re-detecting on the finished frame would
        # find almost nothing, because the inpainter has already smoothed it away.
        used = io.read(self.out_dir / f"{name}_mask.png", flags=cv2.IMREAD_GRAYSCALE)
        return handoff.build(name, restored, mask=used, mask_dir=self.store.mask_dir)

    def _handoff(self, name: str) -> None:
        """Last stage: send the photograph and its damage map to an image model."""
        if self.store.get(name) is None:
            self._fail(404, "unknown photo")
            return

        bundle = self._bundle_for(name)
        if bundle is None:
            self._fail(409, "restore it first, then hand it to the AI")
            return

        try:
            payload = json.loads((self._body() or b"{}").decode("utf-8"))
        except ValueError:
            payload = {}
        provider = payload.get("provider", "manual")

        if provider == "manual":
            body = handoff.to_zip(bundle)
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", f'attachment; filename="{name}_for_ai.zip"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionAbortedError):
                pass
            return

        if provider == "gemini":
            if not GEMINI_API_KEY:
                self._fail(400, "no gemini_api_key in local.json")
                return
            try:
                result = providers.send_to_gemini(
                    bundle, GEMINI_API_KEY,
                    model=payload.get("model") or GEMINI_MODEL,
                    image_size=payload.get("imageSize") or GEMINI_IMAGE_SIZE,
                    guided=payload.get("guided", True),
                )
            except providers.HandoffError as exc:
                self._fail(502, str(exc))
                return
            io.write(result, self.finished_dir / f"{name}.png")
            self._json({"finished": True, "width": result.shape[1], "height": result.shape[0]})
            return

        self._fail(400, f"unknown provider {provider!r}")

    def _accept_finished(self, name: str) -> None:
        """Take back an image the user generated elsewhere."""
        if self.store.get(name) is None:
            self._fail(404, "unknown photo")
            return
        body = self._body()
        if body is None:
            self._fail(413, "empty or oversized upload")
            return
        image = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            self._fail(400, "that file is not an image")
            return
        io.write(image, self.finished_dir / f"{name}.png")
        self._json({"finished": True, "width": image.shape[1], "height": image.shape[0]})

    def _unmark(self, name: str) -> None:
        """Repaint the corner an image model stamped its sparkle into."""
        target = self.finished_dir / f"{name}.png"
        image = io.read(target)
        if image is None:
            self._fail(404, "there is no generated image to clean")
            return
        if not self.options.inpaint_url:
            self._fail(400, "no inpainter configured")
            return
        try:
            cleaned = watermark.remove(image, self.options.inpaint_url)
        except remote.InpaintError as exc:
            self._fail(502, f"could not repaint the corner: {exc}")
            return
        io.write(cleaned, target)
        self._json({"cleaned": True})

    def _add_photo(self, filename: str) -> None:
        """Cut another photograph out of a scan already in the library."""
        safe = safe_name(Path(filename).stem) + Path(filename).suffix.lower()
        path = self.store.raw_dir / safe
        if not path.exists():
            self._fail(404, "that scan is not in the library")
            return

        probe = next(io.load(path), None)
        if probe is None:
            self._fail(400, "cannot read that scan")
            return

        size = (probe.image.shape[1], probe.image.shape[0])
        item = self.store.add(safe, path.stat().st_mtime, size=size)
        self._json({"item": item.as_dict()})

    def _cancel(self, name: str) -> None:
        self._json({"cancelled": self.queue.cancel(name)})

    def _duplicate(self, name: str) -> None:
        item = self.store.duplicate(name)
        if item is None:
            self._fail(404, "unknown item")
            return
        self._json({"item": item.as_dict()})

    def _delete(self, name: str) -> None:
        self.queue.cancel(name)
        self.queue.forget(name)
        self._json({"deleted": self.store.remove(name)})


class Server(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        # One failed request must never take the server down with it.
        print("request failed:", traceback.format_exc().strip().splitlines()[-1])


def make_server(raw_dir: Path, out_dir: Path, final_dir: Path, finished_dir: Path, mask_dir: Path,
                options: Options, host: str, port: int) -> Server:
    """Wire the handler to its directories and bind the socket.

    Kept separate from `serve` so the tests can drive the real server over real
    HTTP rather than a stand-in that could drift from it.
    """
    for directory in (raw_dir, out_dir, final_dir, finished_dir, mask_dir):
        directory.mkdir(parents=True, exist_ok=True)

    store = Store(raw_dir=raw_dir, mask_dir=mask_dir)
    store.load()

    Handler.store = store
    Handler.queue = Queue(options, out_dir, final_dir)
    Handler.options = options
    Handler.out_dir = out_dir
    Handler.final_dir = final_dir
    Handler.finished_dir = finished_dir

    return Server((host, port), Handler)


def serve(raw_dir: Path, out_dir: Path, final_dir: Path, finished_dir: Path, mask_dir: Path,
          options: Options, host: str, port: int, open_browser: bool = True) -> int:
    try:
        server = make_server(raw_dir, out_dir, final_dir, finished_dir, mask_dir,
                             options, host, port)
    except OSError as exc:
        print(f"cannot listen on {host}:{port}: {exc}")
        print("Another copy is probably already running. Close it, or pass --port.")
        return 1

    url = f"http://{host}:{port}/"
    print(f"RestorePictures UI on {url}")
    print(f"  scans     {raw_dir}")
    print(f"  finished  {final_dir}")
    print(f"  inpainter {options.inpaint_url or 'disabled'}")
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
