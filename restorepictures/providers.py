from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

from . import io
from .handoff import Bundle

TIMEOUT = 300
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-2.5-flash-image:generateContent"
)


class HandoffError(RuntimeError):
    pass


@dataclass
class Provider:
    name: str
    label: str
    ready: bool
    note: str


def available(settings: dict) -> list[Provider]:
    """What the last stage can be sent to right now."""
    gemini_key = settings.get("gemini_api_key")
    return [
        Provider(
            name="manual",
            label="Download for Gemini",
            ready=True,
            note="Get a zip, run it through any image model yourself, upload the result",
        ),
        Provider(
            name="gemini",
            label="Send to Gemini",
            ready=bool(gemini_key),
            note="Automatic" if gemini_key else "Needs gemini_api_key in local.json",
        ),
    ]


def _image_part(image: np.ndarray) -> dict:
    return {
        "inline_data": {
            "mime_type": "image/png",
            "data": base64.b64encode(io.encode(image, ".png")).decode("ascii"),
        }
    }


def send_to_gemini(bundle: Bundle, api_key: str) -> np.ndarray:
    """Hand the photograph and its damage map to Gemini and take back the image."""
    payload = {
        "contents": [{
            "parts": [
                {"text": bundle.prompt},
                _image_part(bundle.restored),
                _image_part(bundle.tinted),
            ]
        }],
        "generationConfig": {"responseModalities": ["IMAGE"]},
    }

    request = urllib.request.Request(
        f"{GEMINI_URL}?key={api_key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read()[:400].decode("utf-8", "replace")
        raise HandoffError(f"Gemini returned {exc.code}: {detail}") from exc
    except (urllib.error.URLError, OSError) as exc:
        raise HandoffError(f"cannot reach Gemini: {exc}") from exc

    for candidate in body.get("candidates", []):
        for part in candidate.get("content", {}).get("parts", []):
            data = part.get("inline_data", {}).get("data") or part.get("inlineData", {}).get("data")
            if not data:
                continue
            raw = base64.b64decode(data)
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                return image

    reason = body.get("promptFeedback", {}).get("blockReason")
    raise HandoffError(f"Gemini returned no image{f' ({reason})' if reason else ''}")
