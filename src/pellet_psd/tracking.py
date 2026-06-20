"""
tracking.py
-----------
On a moving feeder the same pellet appears in many frames. Counting it once
per frame would corrupt the PSD. This lightweight centroid tracker assigns a
stable ID so each physical pellet contributes ONE measurement (its sharpest /
most-visible observation) to the distribution.

For a single still image, skip tracking entirely.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import ParticleMetrics


@dataclass
class _Track:
    track_id: int
    last_xy: tuple[float, float]
    best: ParticleMetrics
    missed: int = 0


@dataclass
class CentroidTracker:
    max_dist: float = 40.0        # px; ~ pellet diameter, tune to belt speed
    max_missed: int = 5
    _next_id: int = 0
    tracks: dict[int, _Track] = field(default_factory=dict)
    finalized: list[ParticleMetrics] = field(default_factory=list)

    def update(self, particles: list[ParticleMetrics]) -> None:
        unmatched = set(self.tracks.keys())
        for p in particles:
            xy = (p.centroid_x, p.centroid_y)
            best_id, best_d = None, self.max_dist
            for tid in unmatched:
                t = self.tracks[tid]
                d = float(np.hypot(xy[0] - t.last_xy[0], xy[1] - t.last_xy[1]))
                if d < best_d:
                    best_id, best_d = tid, d
            if best_id is None:
                self.tracks[self._next_id] = _Track(self._next_id, xy, p)
                self._next_id += 1
            else:
                t = self.tracks[best_id]
                t.last_xy = xy
                t.missed = 0
                # keep the observation with highest visibility, then confidence
                if (p.visibility, p.confidence) > (t.best.visibility, t.best.confidence):
                    t.best = p
                unmatched.discard(best_id)

        for tid in list(unmatched):
            self.tracks[tid].missed += 1
            if self.tracks[tid].missed > self.max_missed:
                self.finalized.append(self.tracks.pop(tid).best)

    def results(self) -> list[ParticleMetrics]:
        return self.finalized + [t.best for t in self.tracks.values()]
