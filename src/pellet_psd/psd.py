"""
psd.py
------
"Size and SDP" of the pellet population.

I read SDP as the *Size Distribution Profile* (the PSD: histogram + cumulative
curve + percentile metrics). Shape descriptors (sphericity etc.) are also
computed in geometry.py in case SDP means a *Shape* Descriptor Parameter in
your plant — confirm and we trim. This module produces both number-weighted
and volume-weighted distributions, which is what QA usually wants:

  D10 / D50 / D90 : diameters below which 10 / 50 / 90 % of the population lies
  span            : (D90 - D10) / D50   -> spread / uniformity
  CV              : std / mean           -> coefficient of variation
  volume-weighted : large pellets dominate mass; QA limits are often mass-based
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .geometry import ParticleMetrics
from .calibration import Calibration


@dataclass
class PSDResult:
    n: int
    unit: str
    # number-weighted percentiles
    d10: float
    d50: float
    d90: float
    span: float
    mean: float
    std: float
    cv: float
    mode: float
    min: float
    max: float
    # volume-weighted percentiles (Dv10/50/90)
    dv10: float
    dv50: float
    dv90: float
    # shape summary
    mean_circularity: float
    mean_aspect_ratio: float
    mean_sphericity: float
    # histogram (edges has len(counts)+1)
    hist_counts: list = field(default_factory=list)
    hist_edges: list = field(default_factory=list)
    occlusion_corrected: bool = False

    def summary(self) -> str:
        u = self.unit
        return (
            f"n={self.n} particles | unit={u}\n"
            f"  D10={self.d10:.3f} D50={self.d50:.3f} D90={self.d90:.3f} {u}\n"
            f"  span={self.span:.3f}  mean={self.mean:.3f} std={self.std:.3f} CV={self.cv:.3f}\n"
            f"  Dv10={self.dv10:.3f} Dv50={self.dv50:.3f} Dv90={self.dv90:.3f} {u} (volume-wt)\n"
            f"  circularity={self.mean_circularity:.3f} aspect={self.mean_aspect_ratio:.3f} "
            f"sphericity={self.mean_sphericity:.3f}\n"
            f"  occlusion_corrected={self.occlusion_corrected}"
        )


def _wpercentile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Weighted percentile (q in [0,100])."""
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float("nan")
    cutoff = q / 100.0 * cw[-1]
    idx = np.searchsorted(cw, cutoff)
    return float(v[min(idx, len(v) - 1)])


def compute_psd(
    particles: Sequence[ParticleMetrics],
    calibration: Optional[Calibration] = None,
    weights: Optional[np.ndarray] = None,
    use_amodal: bool = True,
    n_bins: int = 30,
) -> Optional[PSDResult]:
    if len(particles) == 0:
        return None
    cal = calibration or Calibration.identity()
    unit = "mm" if cal.calibrated else "px"

    d_px = np.array(
        [p.best_ecd_px if use_amodal else p.ecd_px for p in particles], dtype=float
    )
    d = d_px * cal.mm_per_px

    if weights is None:
        weights = np.ones_like(d)
    weights = np.asarray(weights, dtype=float)

    # number-weighted stats
    mean = float(np.average(d, weights=weights))
    var = float(np.average((d - mean) ** 2, weights=weights))
    std = float(np.sqrt(max(var, 0.0)))
    d10 = _wpercentile(d, weights, 10)
    d50 = _wpercentile(d, weights, 50)
    d90 = _wpercentile(d, weights, 90)
    span = float((d90 - d10) / d50) if d50 > 0 else float("nan")
    cv = float(std / mean) if mean > 0 else float("nan")

    counts, edges = np.histogram(d, bins=n_bins, weights=weights)
    mode = float((edges[:-1] + edges[1:])[np.argmax(counts)] / 2.0) if counts.sum() else mean

    # volume-weighted (sphere-equivalent volume ~ d^3)
    vol_w = weights * d ** 3
    dv10 = _wpercentile(d, vol_w, 10)
    dv50 = _wpercentile(d, vol_w, 50)
    dv90 = _wpercentile(d, vol_w, 90)

    circ = float(np.average([p.circularity for p in particles], weights=weights))
    aspect = float(np.average([p.aspect_ratio for p in particles], weights=weights))
    spher = float(np.average([p.sphericity_2d for p in particles], weights=weights))

    return PSDResult(
        n=len(particles), unit=unit,
        d10=d10, d50=d50, d90=d90, span=span, mean=mean, std=std, cv=cv,
        mode=mode, min=float(d.min()), max=float(d.max()),
        dv10=dv10, dv50=dv50, dv90=dv90,
        mean_circularity=circ, mean_aspect_ratio=aspect, mean_sphericity=spher,
        hist_counts=counts.tolist(), hist_edges=edges.tolist(),
        occlusion_corrected=weights is not None and not np.allclose(weights, weights[0]),
    )
