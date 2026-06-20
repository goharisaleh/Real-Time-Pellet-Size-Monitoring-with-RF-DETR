"""
geometry.py
-----------
Turn a single instance mask into robust size + shape descriptors.

Why masks (not bounding boxes): for touching / overlapping near-spherical
pellets, a bounding box overestimates size and cannot separate neighbours.
A pixel mask gives the true projected area, an ellipse fit gives major/minor
axes, and the contour gives Feret diameters and shape descriptors.

All linear outputs here are in PIXELS. Convert to mm with Calibration
(see calibration.py). Keeping geometry unit-agnostic makes the module
testable and reusable.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import cv2


@dataclass
class ParticleMetrics:
    # identity / bookkeeping
    instance_id: int
    confidence: float
    # raw projected geometry (pixels)
    area_px: float                 # mask area (projected)
    perimeter_px: float
    ecd_px: float                  # equivalent circle diameter from area
    major_px: float                # fitted-ellipse major axis
    minor_px: float                # fitted-ellipse minor axis
    feret_max_px: float            # max caliper diameter
    feret_min_px: float            # min caliper diameter
    centroid_x: float
    centroid_y: float
    # dimensionless shape descriptors (calibration-independent)
    aspect_ratio: float            # minor/major  (1.0 = perfectly round)
    circularity: float             # 4*pi*A / P^2 (1.0 = perfect circle)
    convexity: float               # convex-hull perimeter / perimeter
    solidity: float                # area / convex-hull area
    sphericity_2d: float           # ECD / feret_max  (Wadell-style 2D proxy)
    # occlusion bookkeeping (filled in by occlusion.py)
    touches_border: bool = False
    occluded: bool = False
    visibility: float = 1.0        # fraction of full shape estimated visible
    ecd_amodal_px: Optional[float] = None  # occlusion-corrected diameter

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def best_ecd_px(self) -> float:
        """Amodal (occlusion-corrected) diameter if available, else raw ECD."""
        return self.ecd_amodal_px if self.ecd_amodal_px is not None else self.ecd_px


def _largest_contour(mask: np.ndarray):
    cnts, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not cnts:
        return None
    return max(cnts, key=cv2.contourArea)


def feret_diameters(contour: np.ndarray) -> tuple[float, float]:
    """Max and min caliper (Feret) diameters via rotating the min-area rect."""
    if len(contour) < 5:
        x, y, w, h = cv2.boundingRect(contour)
        return float(max(w, h)), float(min(w, h))
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    return float(max(w, h)), float(min(w, h))


def metrics_from_mask(
    mask: np.ndarray,
    instance_id: int = 0,
    confidence: float = 1.0,
    image_shape: Optional[tuple[int, int]] = None,
    border_margin: int = 2,
) -> Optional[ParticleMetrics]:
    """
    Compute geometry for a binary instance mask (H x W, nonzero = particle).

    Returns None for degenerate masks (too small to measure reliably).
    """
    mask = (mask > 0).astype(np.uint8)
    area = float(mask.sum())
    if area < 9:  # < 3x3 px: noise, not a pellet
        return None

    contour = _largest_contour(mask)
    if contour is None or len(contour) < 3:
        return None

    perimeter = float(cv2.arcLength(contour, closed=True))
    perimeter = max(perimeter, 1e-6)
    ecd = float(2.0 * np.sqrt(area / np.pi))

    # Ellipse fit needs >=5 points; fall back to bounding box otherwise.
    if len(contour) >= 5:
        (cx, cy), (ax_a, ax_b), _ = cv2.fitEllipse(contour)
        major = float(max(ax_a, ax_b))
        minor = float(min(ax_a, ax_b))
    else:
        m = cv2.moments(contour)
        cx = m["m10"] / (m["m00"] + 1e-9)
        cy = m["m01"] / (m["m00"] + 1e-9)
        x, y, w, h = cv2.boundingRect(contour)
        major, minor = float(max(w, h)), float(min(w, h))

    feret_max, feret_min = feret_diameters(contour)

    hull = cv2.convexHull(contour)
    hull_area = float(cv2.contourArea(hull)) or area
    hull_perim = float(cv2.arcLength(hull, closed=True)) or perimeter

    circularity = float(min(1.0, 4.0 * np.pi * area / (perimeter ** 2)))
    convexity = float(min(1.0, hull_perim / perimeter))
    solidity = float(min(1.0, area / hull_area))
    aspect_ratio = float(minor / major) if major > 0 else 0.0
    sphericity_2d = float(min(1.0, ecd / feret_max)) if feret_max > 0 else 0.0

    touches_border = False
    if image_shape is not None:
        H, W = image_shape
        xs = contour[:, 0, 0]
        ys = contour[:, 0, 1]
        touches_border = bool(
            xs.min() <= border_margin or ys.min() <= border_margin
            or xs.max() >= W - 1 - border_margin
            or ys.max() >= H - 1 - border_margin
        )

    return ParticleMetrics(
        instance_id=instance_id,
        confidence=float(confidence),
        area_px=area,
        perimeter_px=perimeter,
        ecd_px=ecd,
        major_px=major,
        minor_px=minor,
        feret_max_px=feret_max,
        feret_min_px=feret_min,
        centroid_x=float(cx),
        centroid_y=float(cy),
        aspect_ratio=aspect_ratio,
        circularity=circularity,
        convexity=convexity,
        solidity=solidity,
        sphericity_2d=sphericity_2d,
        touches_border=touches_border,
    )
