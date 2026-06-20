"""
test_geometry_psd.py
--------------------
Synthetic-circle tests: we KNOW the true diameter, so we can assert the
measurement error. This is how you keep "low error" honest as the code evolves.
"""
import numpy as np
import cv2

from pellet_psd.geometry import metrics_from_mask
from pellet_psd.occlusion import amodal_correct, visibility_weighted_correction
from pellet_psd.psd import compute_psd
from pellet_psd.calibration import Calibration


def _circle_mask(d, size=200):
    m = np.zeros((size, size), np.uint8)
    cv2.circle(m, (size // 2, size // 2), d // 2, 1, -1)
    return m


def test_ecd_matches_true_diameter():
    for d in (40, 80, 120):
        m = _circle_mask(d)
        pm = metrics_from_mask(m, image_shape=m.shape)
        assert pm is not None
        # equivalent-circle diameter should be within 2% of the drawn circle
        assert abs(pm.ecd_px - d) / d < 0.02, (pm.ecd_px, d)
        # circularity from a raw pixel contour is biased low by staircasing
        # (~0.9 for a 40 px circle); real pellets are rougher still.
        assert pm.circularity > 0.88
        assert pm.aspect_ratio > 0.95


def test_amodal_recovers_occluded_circle():
    d = 100
    # concave occlusion: a round neighbour overlaps and carves a bite, which
    # is what real overlapping pellets do.
    m = _circle_mask(d)
    cv2.circle(m, (150, 100), 40, 0, -1)
    pm = metrics_from_mask(m, image_shape=m.shape)
    pm = amodal_correct(pm, m)
    # raw diameter is too small; hull-ellipse amodal recovers it within 5%
    assert pm.ecd_amodal_px > pm.ecd_px
    assert abs(pm.ecd_amodal_px - d) / d < 0.05, (pm.ecd_amodal_px, d)
    assert pm.visibility < 1.0
    assert pm.occluded


def test_amodal_recovers_straight_cut():
    # a straight occlusion edge leaves a CONVEX remnant (solidity ~ 1), which
    # solidity-only methods miss but hull-ellipse + visibility catches.
    d = 100
    m = _circle_mask(d)
    m[:, 130:] = 0
    pm = metrics_from_mask(m, image_shape=m.shape)
    pm = amodal_correct(pm, m)
    assert abs(pm.ecd_amodal_px - d) / d < 0.05, (pm.ecd_amodal_px, d)
    assert pm.occluded


def test_calibration_to_mm():
    cal = Calibration.from_field_width(field_width_mm=200.0, image_width_px=200)
    assert abs(cal.mm_per_px - 1.0) < 1e-9
    assert cal.px_to_mm(50) == 50.0


def test_psd_percentiles_monotonic():
    masks = [_circle_mask(d) for d in (40, 50, 60, 70, 80, 90, 100)]
    parts = [metrics_from_mask(m, instance_id=i, image_shape=m.shape)
             for i, m in enumerate(masks)]
    psd = compute_psd(parts, calibration=Calibration.identity())
    assert psd is not None
    assert psd.d10 <= psd.d50 <= psd.d90
    assert psd.dv50 >= psd.d50  # volume weighting shifts toward larger sizes
    assert psd.n == 7


def test_visibility_weights_normalised():
    masks = [_circle_mask(d) for d in (50, 60, 70)]
    parts = []
    for i, m in enumerate(masks):
        pm = metrics_from_mask(m, instance_id=i, image_shape=m.shape)
        parts.append(amodal_correct(pm, m))
    w = visibility_weighted_correction(parts)
    assert abs(w.mean() - 1.0) < 1e-6
