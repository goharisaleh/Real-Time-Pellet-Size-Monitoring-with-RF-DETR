"""
calibration.py
--------------
Your two clips contain NO scale reference (no ruler, coin, or known object),
so the model can only output sizes in PIXELS until calibration is supplied.
This is the single biggest blocker to "size in mm with low error" and is
trivially fixed at the plant. Pick one method:

  A) reference_object  : put an object of known width in the scene once
                         (a 20.00 mm gauge pin / coin) and read its pixel span.
  B) known_field_width : you know the real width the frame covers (e.g. the
                         feeder pan is 250 mm wide and fills the frame).
  C) camera_geometry   : mm_per_px = (pixel_pitch_mm * working_distance) / focal_mm
                         for a calibrated camera at fixed standoff.

Keep the camera distance, zoom and focus FIXED after calibrating.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class Calibration:
    mm_per_px: float
    method: str = "unknown"
    note: str = ""

    # ---- constructors -------------------------------------------------
    @classmethod
    def from_reference_object(cls, known_mm: float, measured_px: float) -> "Calibration":
        if measured_px <= 0:
            raise ValueError("measured_px must be > 0")
        return cls(known_mm / measured_px, "reference_object",
                   f"{known_mm} mm spans {measured_px:.1f} px")

    @classmethod
    def from_field_width(cls, field_width_mm: float, image_width_px: int) -> "Calibration":
        if image_width_px <= 0:
            raise ValueError("image_width_px must be > 0")
        return cls(field_width_mm / image_width_px, "known_field_width",
                   f"frame width = {field_width_mm} mm over {image_width_px} px")

    @classmethod
    def from_camera_geometry(cls, pixel_pitch_mm: float, working_distance_mm: float,
                             focal_length_mm: float) -> "Calibration":
        if focal_length_mm <= 0:
            raise ValueError("focal_length_mm must be > 0")
        return cls(pixel_pitch_mm * working_distance_mm / focal_length_mm,
                   "camera_geometry",
                   f"pitch={pixel_pitch_mm}mm WD={working_distance_mm}mm f={focal_length_mm}mm")

    @classmethod
    def identity(cls) -> "Calibration":
        """No calibration: outputs stay in pixels (mm == px)."""
        return cls(1.0, "identity", "UNCALIBRATED - outputs are in pixels, not mm")

    # ---- conversions --------------------------------------------------
    def px_to_mm(self, px: float) -> float:
        return px * self.mm_per_px

    def area_px_to_mm2(self, area_px: float) -> float:
        return area_px * (self.mm_per_px ** 2)

    @property
    def calibrated(self) -> bool:
        return self.method != "identity"

    # ---- persistence --------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        return cls(**json.loads(Path(path).read_text()))
