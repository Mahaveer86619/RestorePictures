from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

Point = tuple[float, float]


ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


@dataclass(frozen=True)
class Quad:
    """Four corners of a print as it actually sits on the bed.

    A print is rarely square to the glass. Taking four corners instead of an
    upright rectangle lets the warp straighten it, so a slightly rotated scan
    still comes out as a true rectangle with no black wedges at the edges.

    Corner order is geometric, not semantic, so a print laid sideways comes out
    rectangular but still on its side. `rotate` turns it the right way up.
    """

    points: tuple[Point, Point, Point, Point]
    rotate: int = 0

    @staticmethod
    def from_rect(x: float, y: float, width: float, height: float) -> "Quad":
        return Quad(((x, y), (x + width, y), (x + width, y + height), (x, y + height)))

    def turned(self, degrees: int) -> "Quad":
        return Quad(self.points, degrees % 360)

    @staticmethod
    def full(shape: tuple[int, int]) -> "Quad":
        height, width = shape
        return Quad.from_rect(0, 0, width, height)

    def ordered(self) -> np.ndarray:
        """Corners as top-left, top-right, bottom-right, bottom-left."""
        pts = np.array(self.points, dtype=np.float32)
        total = pts.sum(axis=1)
        diff = np.diff(pts, axis=1).ravel()
        return np.array(
            [
                pts[np.argmin(total)],   # smallest x+y
                pts[np.argmin(diff)],    # smallest y-x
                pts[np.argmax(total)],   # largest x+y
                pts[np.argmax(diff)],    # largest y-x
            ],
            dtype=np.float32,
        )

    def _warp_size(self) -> tuple[int, int]:
        """Size of the straightened frame, before any quarter turn."""
        tl, tr, br, bl = self.ordered()
        width = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
        height = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
        return max(1, int(round(width))), max(1, int(round(height)))

    def size(self) -> tuple[int, int]:
        """Final output size, with the quarter turn taken into account."""
        width, height = self._warp_size()
        return (height, width) if self.rotate % 180 == 90 else (width, height)

    def clamp(self, shape: tuple[int, int]) -> "Quad":
        height, width = shape
        # Corners sit on edges, not on pixel centres, so the far edge is a valid
        # coordinate. Clamping to width - 1 would shave a pixel off every crop.
        clamped = tuple(
            (float(min(max(x, 0), width)), float(min(max(y, 0), height)))
            for x, y in self.points
        )
        return Quad(clamped, self.rotate)  # type: ignore[arg-type]

    def is_upright(self, tolerance: float = 1.5) -> bool:
        """True when the quad is already an axis-aligned rectangle."""
        tl, tr, br, bl = self.ordered()
        return (
            abs(tl[1] - tr[1]) <= tolerance
            and abs(bl[1] - br[1]) <= tolerance
            and abs(tl[0] - bl[0]) <= tolerance
            and abs(tr[0] - br[0]) <= tolerance
        )

    def apply(self, image: np.ndarray) -> np.ndarray:
        quad = self.clamp(image.shape[:2])
        # Straighten at the quad's own size, then turn; using the turned size here
        # would swap the axes twice.
        width, height = quad._warp_size()
        source = quad.ordered()

        if quad.is_upright():
            # Nothing to straighten, so slice instead of resampling the pixels.
            x0, y0 = int(round(source[0][0])), int(round(source[0][1]))
            return self._turn(image[y0 : y0 + height, x0 : x0 + width])

        target = np.array(
            [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(source, target)
        return self._turn(cv2.warpPerspective(image, matrix, (width, height), flags=cv2.INTER_LANCZOS4))

    def _turn(self, image: np.ndarray) -> np.ndarray:
        code = ROTATIONS.get(self.rotate % 360)
        return image if code is None else cv2.rotate(image, code)

    def as_dict(self) -> dict:
        return {"points": [[round(x, 2), round(y, 2)] for x, y in self.points], "rotate": self.rotate}


def path_for(mask_dir: Path, stem: str) -> Path:
    return mask_dir / f"{stem}_crop.json"


def load(mask_dir: Path, stem: str) -> Quad | None:
    target = path_for(mask_dir, stem)
    if not target.exists():
        return None
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except ValueError:
        return None

    points = raw.get("points")
    if isinstance(points, list) and len(points) == 4:
        try:
            return Quad(tuple((float(p[0]), float(p[1])) for p in points), int(raw.get("rotate", 0)))  # type: ignore[arg-type]
        except (TypeError, ValueError, IndexError):
            return None

    # Crops saved before corners existed were upright rectangles.
    try:
        return Quad.from_rect(float(raw["x"]), float(raw["y"]), float(raw["width"]), float(raw["height"]))
    except (KeyError, TypeError, ValueError):
        return None


def save(mask_dir: Path, stem: str, quad: Quad) -> None:
    mask_dir.mkdir(parents=True, exist_ok=True)
    path_for(mask_dir, stem).write_text(json.dumps(quad.as_dict()), encoding="utf-8")


def clear(mask_dir: Path, stem: str) -> None:
    path_for(mask_dir, stem).unlink(missing_ok=True)
