"""io_utils.py -- CSV/JSON exports for per-particle and population results."""
from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from .geometry import ParticleMetrics
from .psd import PSDResult


def write_particles_csv(particles: Sequence[ParticleMetrics], path: str) -> None:
    if not particles:
        Path(path).write_text("")
        return
    rows = [p.as_dict() for p in particles]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def write_psd_json(psd: PSDResult, path: str) -> None:
    Path(path).write_text(json.dumps(asdict(psd), indent=2))
