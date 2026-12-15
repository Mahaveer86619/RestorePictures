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
ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# What the user got from the Gemini app by hand, with no guidance at all. Kept so
# the guided prompt can be judged against it rather than assumed better.
PLAIN_PROMPT = "Restore this photo."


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
            note=(f"{settings.get('model', '?')} at {settings.get('image_size', '?')}"
                  if gemini_key else "Needs gemini_api_key in local.json"),
        ),
    ]


def _explain(exc: urllib.error.HTTPError) -> str:
    """Turn Google's page of JSON into one line the user can act on."""
    try:
        detail = json.loads(exc.read()).get("error", {}).get("message", "")
    except (ValueError, OSError):
        detail = ""

    if exc.code == 429:
        # "limit: 0" is not a used-up allowance, it is no allowance: image models
        # are not on the free tier at all, so waiting for the reset Google
        # suggests achieves nothing. Say so rather than send the user to bed.
        if "limit: 0" in detail:
            return ("Image generation is not included in the Gemini free tier - the quota "
                    "is zero per day, not used up. Enable billing on the project, or run "
                    "the bundle through the Gemini app by hand.")
        return ("Gemini is rate limited right now. Wait for the quota to reset, or add "
                "billing in Google AI Studio.")
    if exc.code in (400, 401, 403) and "API key" in detail:
        return "Gemini rejected the API key. Check gemini_api_key in local.json."
    if exc.code == 404:
        return "Gemini has no such model. Check gemini_model in local.json."
    short = detail.split(". ")[0][:200] or f"HTTP {exc.code}"
    return f"Gemini refused it: {short}"


def _image_part(image: np.ndarray) -> dict:
    return {
        "inline_data": {
            "mime_type": "image/png",
            "data": base64.b64encode(io.encode(image, ".png")).decode("ascii"),
        }
    }


def send_to_gemini(bundle: Bundle, api_key: str, model: str = "gemini-3-pro-image",
                   image_size: str = "2K", guided: bool = True) -> np.ndarray:
    """Hand the photograph and its damage map to Gemini and take back the image.

    An image costs a flat 258 input tokens whatever its resolution, so the frame
    is always sent at full size. `guided` picks between the damage-marked, fully
    instructed bundle and the bare "restore this photo" that produced the result
    the user liked; both are one request, so they can be compared directly.
    """
    parts = ([{"text": bundle.prompt}, _image_part(bundle.restored), _image_part(bundle.tinted)]
             if guided else
             [{"text": PLAIN_PROMPT}, _image_part(bundle.restored)])

    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "responseModalities": ["IMAGE"],
            "imageConfig": {"imageSize": image_size},
        },
    }

    request = urllib.request.Request(
        f"{ENDPOINT.format(model=model)}?key={api_key}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            body = json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise HandoffError(_explain(exc)) from exc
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
