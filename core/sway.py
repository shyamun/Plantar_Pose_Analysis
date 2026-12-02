"""
core/sway.py

Standard posturography sway measures from the CG deviation CSV
(Deviation_x_mm = medio-lateral, Deviation_y_mm = antero-posterior),
using exactly the samples the CG Variation plot shows (first/last 2
settling samples trimmed).

NEW in this version - nothing here changes an existing formula; these are
additional summary numbers for the CG Variation tab and the PDF report.

    hull_area_mm2      area of the convex hull of the CG points (the shaded
                       "sway area" already drawn on the plot)
    ellipse95_area_mm2 95 % prediction ellipse area = pi * chi2(0.95, 2) *
                       sqrt(det(covariance))
    path_length_mm     total distance travelled by the CG
    mean_velocity_mm_s path length / duration (duration from the video fps)
    rms_ml_mm, rms_ap_mm   RMS distance from the mean position (ML / AP)
    range_ml_mm, range_ap_mm
    mean_x_mm, mean_y_mm   mean offset from the frame centre
    samples, duration_s

Romberg quotient = eyes-closed value / eyes-open value.
"""

import math

import numpy as np

from core.sessions import trim_deviation

CHI2_95_2DOF = 5.991464547107979


def sway_metrics(dev_x, dev_y, fps=None):
    x, y = trim_deviation(dev_x, dev_y)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)

    out = {
        "samples": n,
        "duration_s": None,
        "hull_area_mm2": None,
        "ellipse95_area_mm2": None,
        "path_length_mm": None,
        "mean_velocity_mm_s": None,
        "rms_ml_mm": None,
        "rms_ap_mm": None,
        "range_ml_mm": None,
        "range_ap_mm": None,
        "mean_x_mm": None,
        "mean_y_mm": None,
    }
    if n == 0:
        return out

    out["mean_x_mm"] = float(np.mean(x))
    out["mean_y_mm"] = float(np.mean(y))
    out["range_ml_mm"] = float(np.ptp(x))
    out["range_ap_mm"] = float(np.ptp(y))
    out["rms_ml_mm"] = float(np.sqrt(np.mean((x - x.mean()) ** 2)))
    out["rms_ap_mm"] = float(np.sqrt(np.mean((y - y.mean()) ** 2)))

    if n >= 2:
        steps = np.hypot(np.diff(x), np.diff(y))
        out["path_length_mm"] = float(np.sum(steps))
        if fps and fps > 0:
            duration = (n - 1) / float(fps)
            out["duration_s"] = duration
            if duration > 0:
                out["mean_velocity_mm_s"] = out["path_length_mm"] / duration

    if n >= 3:
        pts = np.column_stack((x, y))
        try:
            from scipy.spatial import ConvexHull
            out["hull_area_mm2"] = float(ConvexHull(pts).volume)   # 2-D: volume == area
        except Exception:
            out["hull_area_mm2"] = 0.0
        cov = np.cov(x, y)
        det = float(np.linalg.det(cov))
        out["ellipse95_area_mm2"] = float(math.pi * CHI2_95_2DOF * math.sqrt(det)) if det > 0 else 0.0

    return out


def ellipse95(dev_x, dev_y):
    """(center, width, height, angle_deg) of the 95 % prediction ellipse, or None."""

    x, y = trim_deviation(dev_x, dev_y)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 3:
        return None
    cov = np.cov(x, y)
    vals, vecs = np.linalg.eigh(cov)
    if np.any(vals <= 0):
        return None
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * np.sqrt(CHI2_95_2DOF * vals)
    return (float(np.mean(x)), float(np.mean(y))), float(width), float(height), angle


def romberg(open_value, closed_value):
    """Eyes-closed / eyes-open ratio (None if not computable)."""

    try:
        if open_value is None or closed_value is None or open_value <= 0:
            return None
        return float(closed_value) / float(open_value)
    except (TypeError, ValueError):
        return None


SWAY_ROWS = (
    # (key, label, unit, decimals)
    ("hull_area_mm2", "Sway area (convex hull)", "mm²", 1),
    ("ellipse95_area_mm2", "95 % ellipse area", "mm²", 1),
    ("path_length_mm", "Path length", "mm", 1),
    ("mean_velocity_mm_s", "Mean velocity", "mm/s", 2),
    ("rms_ml_mm", "RMS medio-lateral", "mm", 2),
    ("rms_ap_mm", "RMS antero-posterior", "mm", 2),
    ("range_ml_mm", "Range medio-lateral", "mm", 2),
    ("range_ap_mm", "Range antero-posterior", "mm", 2),
    ("mean_x_mm", "Mean offset X", "mm", 2),
    ("mean_y_mm", "Mean offset Y", "mm", 2),
)

ROMBERG_KEYS = ("hull_area_mm2", "ellipse95_area_mm2", "path_length_mm", "mean_velocity_mm_s")
