from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "raw-input"
OUT_DIR = ROOT / "processed-output"
FINAL_DIR = OUT_DIR / "final"
# Where the last, AI-regenerated version lands. Kept apart from final/ so the
# conventional result is never overwritten by a generated one.
FINISHED_DIR = OUT_DIR / "finished"
MASK_DIR = ROOT / "masks"
MODEL_DIR = ROOT / "models"

REVIEW_HOST = "127.0.0.1"
REVIEW_PORT = 8765

# Where IOPaint is listening. Keep machine addresses out of the repo: set
# RESTOREPICTURES_INPAINT_URL, or drop one into the git-ignored local.json.
def _local_setting(key: str, fallback: str) -> str:
    from os import environ

    env = environ.get(f"RESTOREPICTURES_{key.upper()}")
    if env:
        return env
    local = ROOT / "local.json"
    if local.exists():
        import json

        try:
            return str(json.loads(local.read_text(encoding="utf-8")).get(key, fallback))
        except (ValueError, AttributeError):
            return fallback
    return fallback


INPAINT_URL = _local_setting("inpaint_url", "http://127.0.0.1:8080")
GEMINI_API_KEY = _local_setting("gemini_api_key", "")
# Nano Banana Pro. It bills 1K and 2K output at the same 1120 tokens, and 2K is
# about 4 MP, comfortably above a 600 dpi scan, so asking for less buys nothing.
GEMINI_MODEL = _local_setting("gemini_model", "gemini-3-pro-image")
GEMINI_IMAGE_SIZE = _local_setting("gemini_image_size", "2K")
# GFPGAN beat RestoreFormer on the first real print: it rebuilt hair and left far
# less mould crust on the face. Both are available; see docs/faces.md.
FACE_PLUGIN = "GFPGAN"
# Runs last: it cleans grain and softens what the inpainter left behind, and
# doubles the pixel count. See docs/faces.md for why it goes after the others.
UPSCALE_PLUGIN = "RealESRGAN"
UPSCALE_SCALE = 2.0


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
    inpaint_url: str | None = None
    face_plugin: str | None = None
    upscale_plugin: str | None = None
    upscale_scale: float = UPSCALE_SCALE
    # Enlarging is often not wanted on a 600 dpi scan; this runs the cleaner and
    # then puts the frame back to its original size.
    upscale_keep_size: bool = False
