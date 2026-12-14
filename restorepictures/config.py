from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "raw-input"
OUT_DIR = ROOT / "processed-output"
MASK_DIR = ROOT / "masks"

REVIEW_HOST = "127.0.0.1"
REVIEW_PORT = 8765


@dataclass
class Options:
    """Everything the pipeline can be told to do, in one place."""

    split: bool = True
    repair: bool = True
    dust: bool = True
    denoise: bool = False
    fade: bool = True
    # Both amplify mould and emulsion damage far more than detail, so they are opt-in.
    contrast: bool = False
    sharpen: bool = False
    emit_mask: bool = True
    emit_overlay: bool = True
    masks_in: Path | None = MASK_DIR
    quality: int = 95
    fmt: str = "png"
