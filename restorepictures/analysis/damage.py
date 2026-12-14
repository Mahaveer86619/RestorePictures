from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DamageReport:
    """Two masks, because the two kinds of damage need different repairs."""

    fine: np.ndarray
    region: np.ndarray
    fine_coverage: float
    region_coverage: float

    @property
    def total_coverage(self) -> float:
        return float(((self.fine > 0) | (self.region > 0)).sum()) / self.fine.size

    @property
    def verdict(self) -> str:
        total = self.total_coverage
        if total < 0.05:
            return "light - tonal work alone will do"
        if total < 0.20:
            return "moderate - classical inpainting should cope"
        if total < 0.45:
            return "heavy - fine damage repairs, regions need a learned inpainter"
        return "severe - regions must be invented, not recovered"


def _odd(value: int) -> int:
    return max(3, int(value) | 1)


def _local_std(plane: np.ndarray, size: int) -> np.ndarray:
    f = plane.astype(np.float32)
    mean = cv2.boxFilter(f, -1, (size, size))
    sq = cv2.boxFilter(f * f, -1, (size, size))
    return np.sqrt(np.clip(sq - mean * mean, 0, None))


def build_mask(
    image: np.ndarray,
    speckle_sigma: float = 3.0,
    crust_lift: float = 12.0,
    crust_chroma: float = 30.0,
    stain_shift: float = 12.0,
    min_region_frac: float = 0.0005,
) -> DamageReport:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)
    chroma = np.hypot(a.astype(np.float32) - 128.0, b.astype(np.float32) - 128.0)

    span = min(image.shape[:2])
    local = cv2.medianBlur(lightness, _odd(span * 0.03)).astype(np.float32)
    lift = lightness.astype(np.float32) - local

    # Mould grew on top of the emulsion, so it reads brighter and greyer than what it covers.
    # Brightness and greyness alone also describe pale clothing and sunlit concrete, so the
    # deciding cue is micro-texture: mould is chaotic at pixel scale, smooth surfaces are not.
    texture = _local_std(lightness, _odd(span * 0.01))
    scaled = cv2.normalize(texture, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, textured = cv2.threshold(scaled, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    crust = (lift > crust_lift) & (chroma < crust_chroma) & (textured > 0)

    # Dye staining only counts near actual mould; on its own it flags red clothing and chairs.
    near_crust = cv2.dilate(
        crust.astype(np.uint8), np.ones((_odd(span * 0.02), _odd(span * 0.02)), np.uint8)
    ).astype(bool)
    local_a = cv2.medianBlur(a, _odd(span * 0.08)).astype(np.float32)
    stain = ((a.astype(np.float32) - local_a) > stain_shift) & near_crust

    deviation = cv2.absdiff(lightness, local.astype(np.uint8)).astype(np.float32)
    speckle = deviation > (deviation.mean() + speckle_sigma * deviation.std())

    fine = ((speckle | stain) & ~crust).astype(np.uint8) * 255
    fine = cv2.morphologyEx(fine, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fine = cv2.dilate(fine, np.ones((3, 3), np.uint8))

    # Crust is contiguous, so close the gaps and drop anything too small to be mould.
    region = crust.astype(np.uint8) * 255
    close_k = _odd(span * 0.006)
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((close_k, close_k), np.uint8))
    region = cv2.morphologyEx(region, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats((region > 0).astype(np.uint8), 8)
    keep = np.zeros_like(region)
    floor = image.shape[0] * image.shape[1] * min_region_frac
    for index in range(1, count):
        if stats[index, cv2.CC_STAT_AREA] >= floor:
            keep[labels == index] = 255

    total = float(lightness.size)
    return DamageReport(
        fine=fine,
        region=keep,
        fine_coverage=float((fine > 0).sum()) / total,
        region_coverage=float((keep > 0).sum()) / total,
    )


def overlay(image: np.ndarray, report: DamageReport, alpha: float = 0.45) -> np.ndarray:
    tint = image.copy()
    tint[report.region > 0] = (0, 0, 255)
    tint[report.fine > 0] = (0, 255, 255)
    return cv2.addWeighted(image, 1.0 - alpha, tint, alpha, 0)


def repair_fine(image: np.ndarray, report: DamageReport, radius: int = 3) -> np.ndarray:
    """Fill speckles and scratches only. Regions are left for a learned inpainter."""
    if not report.fine.any():
        return image
    return cv2.inpaint(image, report.fine, radius, cv2.INPAINT_TELEA)
