"""
pellet-psd: pellet size & Size-Distribution-Profile (SDP) measurement from
video using instance segmentation (RF-DETR-Seg) with occlusion handling.
"""
from .calibration import Calibration
from .geometry import metrics_from_mask, ParticleMetrics
from .psd import compute_psd, PSDResult
from .pipeline import PelletPipeline, FrameResult
from .segmenter import (RFDETRSegmenter, WatershedSegmenter, build_segmenter)

__all__ = [
    "Calibration", "metrics_from_mask", "ParticleMetrics",
    "compute_psd", "PSDResult", "PelletPipeline", "FrameResult",
    "RFDETRSegmenter", "WatershedSegmenter", "build_segmenter",
]
__version__ = "0.1.0"
