from __future__ import annotations

import base64
import http.client
import json
import time
import urllib.error
import urllib.request

import cv2
import numpy as np

from .io import encode

TIMEOUT = 900
ATTEMPTS = 3
RETRY_PAUSE = 2.0


class InpaintError(RuntimeError):
    pass


def _b64(image: np.ndarray, suffix: str = ".png") -> str:
    return base64.b64encode(encode(image, suffix)).decode("ascii")


def _post_once(url: str, body: bytes) -> bytes:
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return response.read()


def _post(url: str, payload: dict) -> bytes:
    body = json.dumps(payload).encode("utf-8")
    last: Exception | None = None

    for attempt in range(ATTEMPTS):
        try:
            return _post_once(url, body)
        except urllib.error.HTTPError as exc:
            raise InpaintError(f"{url} returned {exc.code}: {exc.read()[:300]!r}") from exc
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            # Big responses over the tailnet occasionally drop mid-read. One bad
            # stage must not abandon the rest of a batch, so retry then give up
            # with a message the caller can turn into a warning.
            last = exc
            if attempt < ATTEMPTS - 1:
                time.sleep(RETRY_PAUSE * (attempt + 1))

    raise InpaintError(f"{url} failed after {ATTEMPTS} attempts: {last}") from last


def _decode(body: bytes, what: str) -> np.ndarray:
    array = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
    if array is None:
        raise InpaintError(f"{what} did not return an image ({len(body)} bytes)")
    return array


def available(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url.rstrip('/')}/api/v1/server-config", timeout=10):
            return True
    except Exception:
        return False


def inpaint(base_url: str, image: np.ndarray, mask: np.ndarray, strategy: str = "Original") -> np.ndarray:
    """Fill the white areas of mask using the model the server was started with.

    `Crop` inpaints each masked region inside its own bounding box and pastes the
    box back, which leaves hard rectangular seams wherever a hand-painted mask
    covers a large area. `Original` processes the whole frame in one pass, so the
    fill blends; `Resize` is the fallback when a frame is too big for the card.
    """
    if not mask.any():
        return image

    body = _post(
        f"{base_url.rstrip('/')}/api/v1/inpaint",
        {
            "image": _b64(image),
            "mask": _b64(mask),
            "ldm_steps": 20,
            "hd_strategy": strategy,
            "hd_strategy_crop_trigger_size": 800,
            "hd_strategy_crop_margin": 128,
            "hd_strategy_resize_limit": 2048,
            "prompt": "",
            "negative_prompt": "",
            "sd_seed": 42,
            "sd_steps": 50,
            "sd_strength": 1.0,
            "sd_guidance_scale": 7.5,
            "sd_sampler": "UniPC",
            "sd_mask_blur": 11,
            "sd_keep_unmasked_area": True,
            "cv2_flag": "INPAINT_NS",
            "cv2_radius": 4,
            "enable_controlnet": False,
            "controlnet_conditioning_scale": 0.4,
            "controlnet_method": "",
        },
    )
    return _decode(body, "inpaint")


def run_plugin(base_url: str, name: str, image: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Run a server-side plugin such as GFPGAN or RestoreFormer over the whole frame."""
    body = _post(
        f"{base_url.rstrip('/')}/api/v1/run_plugin_gen_image",
        {"name": name, "image": _b64(image), "scale": scale, "clicks": []},
    )
    return _decode(body, f"plugin {name}")
