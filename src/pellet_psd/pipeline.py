"""
pipeline.py
-----------
Orchestrates the full measurement on a single frame or a video:

  frame -> quality gate (focus/ROI) -> segmentation -> per-mask geometry
        -> occlusion handling (amodal + edge) -> (track/dedup across frames)
        -> calibration -> PSD/SDP + exports

Designed so the segmentation backend is swappable (watershed today,
RF-DETR-Seg after fine-tuning) without touching measurement logic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import cv2

from .calibration import Calibration
from .geometry import metrics_from_mask, ParticleMetrics
from .occlusion import (amodal_correct, filter_measurable,
                        visibility_weighted_correction)
from .psd import compute_psd, PSDResult
from .quality import sharp_roi_mask, focus_score
from .segmenter import Segmenter
from .tracking import CentroidTracker


@dataclass
class FrameResult:
    particles: list[ParticleMetrics]
    masks: list[np.ndarray]
    focus: float


class PelletPipeline:
    def __init__(self, segmenter: Segmenter, calibration: Optional[Calibration] = None,
                 use_roi: bool = True, min_visibility: float = 0.35,
                 exclude_border: bool = True, occlusion_correction: bool = True):
        self.seg = segmenter
        self.cal = calibration or Calibration.identity()
        self.use_roi = use_roi
        self.min_visibility = min_visibility
        self.exclude_border = exclude_border
        self.occlusion_correction = occlusion_correction

    # ---- single frame -------------------------------------------------
    def process_frame(self, image_bgr: np.ndarray) -> FrameResult:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        foc = focus_score(gray)

        roi = sharp_roi_mask(gray) if self.use_roi else np.ones_like(gray, bool)
        masks_raw, conf = self.seg.segment(image_bgr)

        particles, kept_masks = [], []
        H, W = gray.shape
        for i, (m, c) in enumerate(zip(masks_raw, conf)):
            # drop instances whose centroid sits in a blurred (rejected) tile
            ys, xs = np.where(m)
            if len(xs) == 0:
                continue
            cy, cx = int(ys.mean()), int(xs.mean())
            if self.use_roi and not roi[min(cy, H - 1), min(cx, W - 1)]:
                continue
            pm = metrics_from_mask(m, instance_id=i, confidence=c,
                                   image_shape=(H, W))
            if pm is None:
                continue
            if self.occlusion_correction:
                pm = amodal_correct(pm, m)
            particles.append(pm)
            kept_masks.append(m)
        return FrameResult(particles=particles, masks=kept_masks, focus=foc)

    # ---- aggregate a population into a PSD ----------------------------
    def population_psd(self, particles: list[ParticleMetrics]) -> Optional[PSDResult]:
        measurable = filter_measurable(
            particles, min_visibility=self.min_visibility,
            exclude_border=self.exclude_border,
        )
        if not measurable:
            return None
        weights = (visibility_weighted_correction(measurable)
                   if self.occlusion_correction else None)
        return compute_psd(measurable, calibration=self.cal, weights=weights,
                           use_amodal=self.occlusion_correction)

    # ---- video --------------------------------------------------------
    def process_video(self, video_path: str, stride: int = 5,
                      max_frames: Optional[int] = None, track: bool = True
                      ) -> tuple[Optional[PSDResult], list[ParticleMetrics]]:
        cap = cv2.VideoCapture(video_path)
        tracker = CentroidTracker() if track else None
        pooled: list[ParticleMetrics] = []
        idx = used = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                fr = self.process_frame(frame)
                if tracker is not None:
                    tracker.update(fr.particles)
                else:
                    pooled.extend(fr.particles)
                used += 1
                if max_frames and used >= max_frames:
                    break
            idx += 1
        cap.release()
        particles = tracker.results() if tracker is not None else pooled
        return self.population_psd(particles), particles
