"""
segmenter.py
------------
Pluggable instance-segmentation backend. Two implementations:

1. RFDETRSegmenter  (PRIMARY, recommended)
   - RF-DETR-Seg (Roboflow, Oct 2025; full Nano-2XL family Jan 2026, Apache-2.0).
   - Transformer, DINOv2 backbone, MaskDINO-style head, and crucially NMS-FREE.
     NMS-free matters here: in a dense bed of touching pellets, classic NMS
     tends to suppress or merge valid overlapping instances. RF-DETR-Seg
     avoids that failure mode, which is exactly your occlusion regime.
   - Requires `pip install rfdetr` and a model fine-tuned on your pellets.

2. WatershedSegmenter (FALLBACK / baseline, zero deep-learning deps)
   - Distance-transform + watershed. Lets you run the WHOLE pipeline on your
     uploaded video immediately and get a first PSD before any labelling.
   - Lower accuracy on heavy overlap; use only to bootstrap.

Both return a list of boolean masks (H x W) plus confidences, so everything
downstream (geometry/occlusion/psd) is backend-agnostic. Swap by config.
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import cv2


class Segmenter(Protocol):
    def segment(self, image_bgr: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        ...


# --------------------------------------------------------------------------
# PRIMARY: RF-DETR-Seg
# --------------------------------------------------------------------------
class RFDETRSegmenter:
    """
    Wraps a fine-tuned RF-DETR-Seg checkpoint.

    Example
    -------
    >>> seg = RFDETRSegmenter(weights="checkpoints/pellet_seg.pth",
    ...                       size="medium", threshold=0.5)
    >>> masks, conf = seg.segment(frame_bgr)
    """

    SIZES = {
        "nano": "RFDETRSegNano",
        "small": "RFDETRSegSmall",
        "medium": "RFDETRSegMedium",
        "large": "RFDETRSegLarge",
        "xlarge": "RFDETRSegXLarge",
        "2xlarge": "RFDETRSeg2XLarge",
    }

    def __init__(self, weights: str | None = None, size: str = "medium",
                 threshold: float = 0.5, class_id: int | None = None):
        try:
            import rfdetr  # noqa: F401
        except ImportError as e:
            raise ImportError(
                "rfdetr not installed. `pip install rfdetr` (Python>=3.10), "
                "or use WatershedSegmenter for the no-DL baseline."
            ) from e
        import rfdetr as _rf

        cls_name = self.SIZES.get(size.lower())
        if cls_name is None:
            raise ValueError(f"size must be one of {list(self.SIZES)}")
        ModelCls = getattr(_rf, cls_name)
        # pretrained_weights points at YOUR fine-tuned checkpoint; omit to use
        # the COCO-pretrained base (only useful after fine-tuning on pellets).
        self.model = ModelCls(pretrain_weights=weights) if weights else ModelCls()
        self.threshold = threshold
        self.class_id = class_id

    def segment(self, image_bgr: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        det = self.model.predict(image_rgb, threshold=self.threshold)

        masks, conf = [], []
        if getattr(det, "mask", None) is None:
            return masks, conf
        for i in range(len(det)):
            if self.class_id is not None and det.class_id[i] != self.class_id:
                continue
            masks.append(det.mask[i].astype(bool))
            conf.append(float(det.confidence[i]) if det.confidence is not None else 1.0)
        return masks, conf


# --------------------------------------------------------------------------
# FALLBACK: classical watershed (no deep learning) — runs today
# --------------------------------------------------------------------------
class WatershedSegmenter:
    """
    Distance-transform watershed baseline for round, bright-on-dark pellets.
    Good enough to bootstrap a PSD and to auto-suggest labels; not a
    replacement for the trained RF-DETR-Seg on heavy overlap.
    """

    def __init__(self, min_distance: int = 7, min_area: int = 40,
                 block_size: int = 51, C: int = -5, open_iter: int = 1):
        self.min_distance = min_distance
        self.min_area = min_area
        self.block_size = block_size if block_size % 2 == 1 else block_size + 1
        self.C = C
        self.open_iter = open_iter

    def segment(self, image_bgr: np.ndarray) -> tuple[list[np.ndarray], list[float]]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 5, 50, 50)

        # pellets are lighter than the dark background/gaps
        th = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
            self.block_size, self.C,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        opened = cv2.morphologyEx(th, cv2.MORPH_OPEN, kernel, iterations=self.open_iter)

        dist = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
        # seeds: local maxima of the distance transform
        dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
        _, sure_fg = cv2.threshold(dist_norm, 0.4, 1.0, cv2.THRESH_BINARY)
        sure_fg = (sure_fg * 255).astype(np.uint8)

        n_lbl, markers = cv2.connectedComponents(sure_fg)
        sure_bg = cv2.dilate(opened, kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        markers = cv2.watershed(image_bgr, markers)

        masks, conf = [], []
        for lbl in range(2, markers.max() + 1):
            m = markers == lbl
            if m.sum() < self.min_area:
                continue
            masks.append(m)
            # crude confidence: roundness of the blob
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                a = cv2.contourArea(c)
                p = cv2.arcLength(c, True) + 1e-6
                conf.append(float(min(1.0, 4 * np.pi * a / (p * p))))
            else:
                conf.append(0.5)
        return masks, conf


def build_segmenter(cfg: dict) -> Segmenter:
    backend = cfg.get("backend", "watershed").lower()
    if backend in ("rfdetr", "rf-detr", "rfdetr-seg"):
        return RFDETRSegmenter(
            weights=cfg.get("weights"),
            size=cfg.get("size", "medium"),
            threshold=cfg.get("threshold", 0.5),
            class_id=cfg.get("class_id"),
        )
    if backend == "watershed":
        return WatershedSegmenter(**cfg.get("watershed", {}))
    raise ValueError(f"unknown backend: {backend}")
