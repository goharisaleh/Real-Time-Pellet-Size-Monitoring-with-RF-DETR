"""
quality.py
----------
In your footage only the in-focus, low-motion zone (pellets resting/creeping
on the feeder pan) is measurable. The falling curtain is heavily motion-blurred
and must NOT be sized — blurred blobs merge and inflate diameters.

This module scores focus and motion so the pipeline measures only good regions.
"""
from __future__ import annotations

import numpy as np
import cv2


def focus_score(gray: np.ndarray) -> float:
    """Variance of Laplacian. Higher = sharper. Tune threshold per camera."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def motion_magnitude(prev_gray: np.ndarray, gray: np.ndarray) -> float:
    """Mean dense optical-flow magnitude between consecutive frames."""
    flow = cv2.calcOpticalFlowFarneback(
        prev_gray, gray, None,
        pyr_scale=0.5, levels=3, winsize=15,
        iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
    )
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    return float(mag.mean())


def local_focus_map(gray: np.ndarray, tile: int = 64) -> np.ndarray:
    """
    Per-tile sharpness map -> lets the pipeline build an ROI mask that keeps
    only sharp tiles (the resting bed) and drops blurred ones (the curtain).
    """
    h, w = gray.shape
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    fmap = np.zeros((int(np.ceil(h / tile)), int(np.ceil(w / tile))), dtype=float)
    for i, y in enumerate(range(0, h, tile)):
        for j, x in enumerate(range(0, w, tile)):
            patch = lap[y:y + tile, x:x + tile]
            if patch.size:
                fmap[i, j] = patch.var()
    return fmap


def sharp_roi_mask(gray: np.ndarray, tile: int = 64, rel_thresh: float = 0.25) -> np.ndarray:
    """Boolean full-res mask: True where the local region is acceptably sharp."""
    fmap = local_focus_map(gray, tile)
    if fmap.max() <= 0:
        return np.ones_like(gray, dtype=bool)
    keep = fmap >= rel_thresh * fmap.max()
    mask = cv2.resize(keep.astype(np.uint8), (gray.shape[1], gray.shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    return mask


def is_measurable_frame(gray: np.ndarray, min_focus: float = 60.0) -> bool:
    return focus_score(gray) >= min_focus
