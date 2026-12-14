from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "raw-input"
OUT_DIR = ROOT / "processed-output"
FINAL_DIR = OUT_DIR / "final"
MASK_DIR = ROOT / "masks"
MODEL_DIR = ROOT / "models"

REVIEW_HOST = "127.0.0.1"
REVIEW_PORT = 8765

# IOPaint on gpu-desktop, reachable over the tailnet.
INPAINT_URL = "http://100.96.118.1:8080"
# GFPGAN beat RestoreFormer on the first real print: it rebuilt hair and left far
# less mould crust on the face. Both are available; see docs/faces.md.
FACE_PLUGIN = "GFPGAN"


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

    # Finishing, used by the `restore` flow.
    protect_faces: bool = True
    # Off by default: on a stained print the paper margin is not separable from
    # sunlit content. See docs/border.md.
    trim_border: bool = False
    inpaint_url: str | None = None
    face_plugin: str | None = None
