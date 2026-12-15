from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import pikepdf
from PIL import Image

PDF_SUFFIXES = {".pdf"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass(frozen=True)
class Source:
    """One scanned page, already decoded to a BGR array."""

    stem: str
    image: np.ndarray
    origin: Path


def _pil_to_bgr(pil: Image.Image) -> np.ndarray:
    if pil.mode not in ("RGB", "L"):
        pil = pil.convert("RGB")
    arr = np.asarray(pil)
    if arr.ndim == 2:
        return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def _from_pdf(path: Path) -> Iterator[Source]:
    with pikepdf.open(path) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            for index, obj in enumerate(page.get_images().values()):
                pil = pikepdf.PdfImage(obj).as_pil_image()
                suffix = f"_p{page_no}" if len(pdf.pages) > 1 else ""
                if index:
                    suffix += f"_{index}"
                yield Source(path.stem + suffix, _pil_to_bgr(pil), path)


def _from_image(path: Path) -> Iterator[Source]:
    with Image.open(path) as pil:
        pil.load()
        yield Source(path.stem, _pil_to_bgr(pil), path)


def load(path: Path) -> Iterator[Source]:
    """Decode a scan, yielding nothing at all if the file cannot be read.

    Callers treat "no pages" as "not a picture", so a truncated scan or a file
    with a misleading extension is refused politely instead of raising through
    a request handler or abandoning a whole batch.
    """
    suffix = path.suffix.lower()
    try:
        if suffix in PDF_SUFFIXES:
            yield from _from_pdf(path)
        elif suffix in IMAGE_SUFFIXES:
            yield from _from_image(path)
    except Exception as exc:
        print(f"cannot read {path.name}: {type(exc).__name__}: {exc}")


def discover(root: Path) -> list[Path]:
    known = PDF_SUFFIXES | IMAGE_SUFFIXES
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in known)
