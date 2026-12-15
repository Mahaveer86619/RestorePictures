from __future__ import annotations

import io as _io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from . import io
from .analysis import damage, subject

DAMAGE_TINT = (255, 0, 200)

PROMPT = """Restore this damaged family photograph so it looks like it was taken today on
a good camera, while remaining the same photograph.

Two images are supplied:
  1. the photograph, already cleaned as far as conventional tools can take it
  2. the same photograph with the destroyed areas tinted magenta

Treat them differently:

REGENERATE the magenta-tinted areas. The original emulsion there is gone, eaten by
mould and water damage, so invent detail that continues the surrounding scene
convincingly. {regions}

ENHANCE everything else. Remove grain, speckling, fading and colour casts, recover
natural colour and contrast, and sharpen gently. Do not redraw these parts.

Hold these constant everywhere:
  - the same people, the same faces and features, the same expressions
  - the same clothing, patterns and colours
  - the same poses, the same objects, the same setting
  - the same composition, framing and camera angle

{faces}

The result should read as a well-preserved photograph, natural colour, not stylised,
not over-sharpened, no added text or borders.
"""


@dataclass
class Bundle:
    name: str
    restored: np.ndarray
    tinted: np.ndarray
    mask: np.ndarray
    prompt: str

    @property
    def damaged_fraction(self) -> float:
        return float(np.greater(self.mask, 127).sum()) / self.mask.size


def _describe(fraction: float) -> str:
    if fraction < 0.03:
        return "They are small, so most of the picture is already intact."
    if fraction < 0.15:
        return "They cover a modest part of the frame."
    if fraction < 0.35:
        return "They cover a substantial part of the frame, so take care that the invented areas join the intact ones seamlessly."
    return (
        "They cover most of the frame. Rebuild the scene from what survives, keeping the "
        "lighting, depth and subject placement consistent with the intact parts."
    )


def build(name: str, restored: np.ndarray, mask: np.ndarray | None = None,
          mask_dir: Path | None = None) -> Bundle:
    """Package a restored photograph with a visible map of what still needs inventing."""
    if mask is None:
        report = damage.build_mask(restored)
        mask = report.region
        if mask_dir is not None:
            hand = io.read(mask_dir / f"{name}_mask.png", flags=cv2.IMREAD_GRAYSCALE)
            if hand is not None:
                if hand.shape[:2] != restored.shape[:2]:
                    hand = cv2.resize(hand, (restored.shape[1], restored.shape[0]),
                                      interpolation=cv2.INTER_NEAREST)
                mask = (hand > 127).astype(np.uint8) * 255

    faces = subject.find_faces(restored)
    face_note = (
        f"{len(faces)} face(s) were detected. Faces matter most: keep them recognisable as the "
        "same people, and do not substitute different faces."
        if faces else
        "No face was detected, so there is no face to preserve."
    )

    tinted = restored.copy()
    hit = np.greater(mask, 127)
    wash = restored.copy()
    wash[hit] = DAMAGE_TINT
    tinted = cv2.addWeighted(tinted, 0.45, wash, 0.55, 0)

    fraction = float(hit.sum()) / hit.size
    prompt = PROMPT.format(regions=_describe(fraction), faces=face_note)
    return Bundle(name=name, restored=restored, tinted=tinted, mask=mask, prompt=prompt)


def to_zip(bundle: Bundle) -> bytes:
    """Everything needed to drive any image model, by hand or by API."""
    buffer = _io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{bundle.name}/1_photograph.png", io.encode(bundle.restored, ".png"))
        archive.writestr(f"{bundle.name}/2_damage_marked.png", io.encode(bundle.tinted, ".png"))
        archive.writestr(f"{bundle.name}/3_mask.png", io.encode(bundle.mask, ".png"))
        archive.writestr(f"{bundle.name}/prompt.txt", bundle.prompt)
        archive.writestr(
            f"{bundle.name}/README.txt",
            "Send 1_photograph.png and 2_damage_marked.png to the image model, with\n"
            "prompt.txt as the instruction. Magenta marks what must be regenerated;\n"
            "everything else should only be enhanced.\n\n"
            "Bring the result back with 'Upload result' on the photo's card.\n",
        )
    return buffer.getvalue()
