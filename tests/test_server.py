"""The whole flow over real HTTP: upload, crop, mark, restore, hand off, take back.

These drive the same server the browser talks to, so a route that breaks in the UI
breaks here too. The GPU is left out (`inpaint_url=None`): the point is that the
pipeline completes and every endpoint answers, not that the mould is gone.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
import zipfile
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest

from restorepictures.config import Options
from restorepictures.web.app import make_server


class Client:
    def __init__(self, base: str):
        self.base = base

    def request(self, path: str, data=None, method=None, content_type="application/json"):
        request = urllib.request.Request(
            self.base + path, data=data,
            method=method or ("POST" if data is not None else "GET"),
        )
        if data is not None:
            request.add_header("Content-Type", content_type)
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.status, response.read(), response.headers

    def json(self, path: str, payload=None, method=None):
        body = None if payload is None else json.dumps(payload).encode()
        _, raw, _ = self.request(path, body, method)
        return json.loads(raw)

    def status(self, path: str, data=None, method=None, content_type="application/json") -> int:
        """The status code, including the error ones, without raising."""
        try:
            return self.request(path, data, method, content_type)[0]
        except urllib.error.HTTPError as exc:
            return exc.code


@pytest.fixture
def server(tmp_path: Path):
    options = Options(masks_in=tmp_path / "masks", inpaint_url=None, split=False)
    httpd = make_server(
        raw_dir=tmp_path / "raw", out_dir=tmp_path / "out", final_dir=tmp_path / "out" / "final",
        finished_dir=tmp_path / "out" / "finished", mask_dir=tmp_path / "masks",
        options=options, host="127.0.0.1", port=0,
    )
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield Client(f"http://127.0.0.1:{httpd.server_address[1]}")
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def upload(client: Client, image: np.ndarray, filename: str = "scan.png") -> str:
    body = cv2.imencode(".png", image)[1].tobytes()
    _, raw, _ = client.request(f"/api/upload/{filename}", body, content_type="image/png")
    return json.loads(raw)["item"]["name"]


def wait_for_final(client: Client, name: str, timeout: float = 120) -> dict:
    """Poll until the worker has finished with this photograph."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        item = next(i for i in client.json("/api/state")["items"] if i["name"] == name)
        job = item.get("job")
        if job and job["state"] in ("done", "failed", "cancelled"):
            return item
        time.sleep(0.2)
    raise AssertionError(f"{name} never finished")


def test_pages_and_assets_load(server: Client):
    for path, kind in (("/", "text/html"), ("/app.js", "text/javascript"), ("/style.css", "text/css")):
        status, body, headers = server.request(path)
        assert status == 200
        assert headers["Content-Type"].startswith(kind)
        assert body


def test_upload_then_restore_end_to_end(server: Client, bed_scan: np.ndarray):
    name = upload(server, bed_scan)

    state = server.json("/api/state")
    item = next(i for i in state["items"] if i["name"] == name)
    assert (item["width"], item["height"]) == (bed_scan.shape[1], bed_scan.shape[0])
    assert item["hasFinal"] is False

    # Corners: a tilted quad, the way the editor sends one.
    saved = server.json(f"/api/crop/{name}", {
        "points": [[205, 160], [600, 130], [640, 640], [245, 670]], "rotate": 0,
    })
    assert saved["width"] > 32 and saved["height"] > 32

    straight = server.request(f"/api/straight/{name}")[1]
    assert cv2.imdecode(np.frombuffer(straight, np.uint8), cv2.IMREAD_COLOR) is not None

    # A hand-painted damage mask at the straightened size.
    mark = np.zeros((saved["height"], saved["width"]), np.uint8)
    cv2.circle(mark, (saved["width"] // 2, saved["height"] // 2), 30, 255, -1)
    server.request(f"/api/mask/{name}", cv2.imencode(".png", mark)[1].tobytes(),
                   content_type="image/png")

    assert server.json(f"/api/submit/{name}", {})["queued"] is True
    done = wait_for_final(server, name)

    assert done["job"]["state"] == "done", done["job"].get("error")
    assert done["hasFinal"] is True
    assert done["stale"] is False
    assert server.request(f"/api/final/{name}")[0] == 200


def test_a_skipped_gpu_stage_is_a_note_not_a_failure(server: Client, tmp_path: Path, bed_scan):
    """An unreachable inpainter still has to produce a photograph."""
    from restorepictures.web.app import Handler

    Handler.options.inpaint_url = "http://127.0.0.1:9"  # nothing listens here
    try:
        name = upload(server, bed_scan, "offline.png")
        server.json(f"/api/submit/{name}", {})
        done = wait_for_final(server, name)
    finally:
        Handler.options.inpaint_url = None

    assert done["job"]["state"] == "done"
    assert done["hasFinal"] is True
    assert any("unreachable" in note for note in done["job"]["notes"])


def test_handoff_bundle_carries_the_mask_that_was_used(server: Client, bed_scan: np.ndarray):
    name = upload(server, bed_scan, "handoff.png")
    server.json(f"/api/submit/{name}", {})
    wait_for_final(server, name)

    _, raw, headers = server.request(f"/api/handoff/{name}", json.dumps({"provider": "manual"}).encode())
    assert headers["Content-Type"] == "application/zip"

    with zipfile.ZipFile(BytesIO(raw)) as archive:
        names = sorted(Path(n).name for n in archive.namelist())
        assert names == ["1_photograph.png", "2_damage_marked.png", "3_mask.png",
                         "README.txt", "prompt.txt"]
        photo = cv2.imdecode(
            np.frombuffer(archive.read(f"{name}/1_photograph.png"), np.uint8), cv2.IMREAD_COLOR)
        mask = cv2.imdecode(
            np.frombuffer(archive.read(f"{name}/3_mask.png"), np.uint8), cv2.IMREAD_GRAYSCALE)
        assert mask.shape[:2] == photo.shape[:2]
        assert set(np.unique(mask)) <= {0, 255}


def test_a_generated_image_comes_back_in(server: Client, bed_scan: np.ndarray, print_photo):
    name = upload(server, bed_scan, "roundtrip.png")
    server.json(f"/api/submit/{name}", {})
    wait_for_final(server, name)

    generated = cv2.imencode(".png", print_photo)[1].tobytes()
    _, raw, _ = server.request(f"/api/finished/{name}", generated, content_type="image/png")
    assert json.loads(raw)["finished"] is True

    item = next(i for i in server.json("/api/state")["items"] if i["name"] == name)
    assert item["hasFinished"] is True
    assert item["hasFinal"] is True  # the conventional result is never overwritten
    assert server.request(f"/api/finished/{name}")[0] == 200


def test_previews_are_cached_and_follow_the_crop(server: Client, bed_scan: np.ndarray, tmp_path: Path):
    name = upload(server, bed_scan, "cache.png")
    first = server.request(f"/api/straight/{name}")[1]

    cached = list((tmp_path / "out" / "previews").glob(f"{name}_straight~*.jpg"))
    assert len(cached) == 1
    assert cached[0].read_bytes() == first

    server.json(f"/api/crop/{name}", {"points": [[210, 160], [600, 160], [600, 640], [210, 640]]})
    second = server.request(f"/api/straight/{name}")[1]

    assert second != first, "a new crop must not keep serving the old preview"
    assert len(list((tmp_path / "out" / "previews").glob(f"{name}_straight~*.jpg"))) == 1


def test_bad_input_is_refused_without_taking_the_server_down(server: Client, bed_scan: np.ndarray):
    name = upload(server, bed_scan, "sturdy.png")

    assert server.status("/api/source/not_a_photo") == 404
    assert server.status("/api/nonsense") == 404
    assert server.status("/api/final/not_a_photo") == 404
    assert server.status("/api/wibble", b"{}", method="POST") == 404
    assert server.status(f"/api/crop/{name}", b'{"points":[[0,0]]}', method="POST") == 400
    assert server.status(f"/api/crop/{name}", b"not json at all", method="POST") == 400
    assert server.status(f"/api/crop/{name}", b'{"points":[[0,0],[2,0],[2,2],[0,2]]}',
                         method="POST") == 400  # too small
    assert server.status("/api/handoff/not_a_photo", b'{"provider":"manual"}', method="POST") == 404
    assert server.status(f"/api/handoff/{name}", b'{"provider":"manual"}', method="POST") == 409
    assert server.status(f"/api/finished/{name}", b"this is not an image", method="POST",
                         content_type="image/png") == 400
    assert server.status(f"/api/mask/{name}", b"", method="POST") == 413

    # Still answering after all of that.
    assert server.json("/api/state")["items"]


def test_an_upload_that_is_not_an_image_is_rejected(server: Client, tmp_path: Path):
    assert server.status("/api/upload/notes.png", b"hello, this is text",
                         content_type="image/png") == 400
    assert not list((tmp_path / "raw").iterdir()), "the bad file must not be left behind"
    assert server.json("/api/state")["items"] == []
