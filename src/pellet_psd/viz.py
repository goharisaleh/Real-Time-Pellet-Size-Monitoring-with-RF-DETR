"""viz.py -- annotated overlays and SDP plots."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import cv2

from .geometry import ParticleMetrics
from .psd import PSDResult


def overlay_particles(image_bgr: np.ndarray, masks: Sequence[np.ndarray],
                      particles: Sequence[ParticleMetrics]) -> np.ndarray:
    out = image_bgr.copy()
    rng = np.random.default_rng(0)
    for m, p in zip(masks, particles):
        color = tuple(int(c) for c in rng.integers(60, 255, size=3))
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
        # red contour if occluded/border, else its random color
        c = (0, 0, 255) if (p.occluded or p.touches_border) else color
        cv2.drawContours(out, cnts, -1, c, 1)
        cv2.circle(out, (int(p.centroid_x), int(p.centroid_y)), 1, (255, 255, 255), -1)
    return out


def plot_sdp(psd: PSDResult, path: str, title: str = "Pellet Size Distribution (SDP)") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    edges = np.array(psd.hist_edges)
    counts = np.array(psd.hist_counts)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges)
    cum = np.cumsum(counts) / counts.sum() * 100.0 if counts.sum() else counts

    fig, ax1 = plt.subplots(figsize=(9, 5.5))
    ax1.bar(centers, counts, width=widths * 0.95, color="#4C78A8",
            alpha=0.85, label="Frequency")
    ax1.set_xlabel(f"Equivalent circle diameter ({psd.unit})")
    ax1.set_ylabel("Particle count", color="#4C78A8")
    ax1.tick_params(axis="y", labelcolor="#4C78A8")

    ax2 = ax1.twinx()
    ax2.plot(centers, cum, color="#E45756", lw=2, marker="o", ms=3,
             label="Cumulative %")
    ax2.set_ylabel("Cumulative %", color="#E45756")
    ax2.set_ylim(0, 105)
    ax2.tick_params(axis="y", labelcolor="#E45756")

    for d, lbl in [(psd.d10, "D10"), (psd.d50, "D50"), (psd.d90, "D90")]:
        ax2.axvline(d, color="#555", ls="--", lw=1)
        ax2.text(d, 102, lbl, ha="center", fontsize=8, color="#333")

    txt = (f"n={psd.n}\nD50={psd.d50:.2f} {psd.unit}\n"
           f"span={psd.span:.2f}\nCV={psd.cv:.2f}")
    ax1.text(0.02, 0.97, txt, transform=ax1.transAxes, va="top", fontsize=9,
             bbox=dict(boxstyle="round", fc="white", ec="#ccc", alpha=0.9))

    plt.title(title + ("" if psd.unit == "mm" else "  [UNCALIBRATED: pixels]"))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
