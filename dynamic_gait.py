"""
dynamic_gait.py - Dynamic (walking) test: footprint detection, tracking and gait parameters.

COORDINATE CONVENTION  (one convention for the whole Dynamic test: demo mat, analysis, overlay, video)
-------------------------------------------------------------------------------------------------
    frame[row, col]     row index runs ALONG the 135 cm length, col index ACROSS the 45 cm width.
                        row 0 is the INITIAL end of the mat (where the walk starts); it is drawn at the
                        BOTTOM of every picture, so the long axis is the vertical axis and the walker
                        moves UP the picture.
    x_cm = (col + 0.5) * mat_width_cm  / cols          +x = the walker's RIGHT-hand side
    y_cm = (row + 0.5) * mat_length_cm / rows          +y = walking direction
    The cell size comes from the configured mat dimensions (never from a pixel size).

    foot axis        v37: from the centre of the hindfoot contour (Point 2) to the centre of the forefoot
                     contour (Point 1) of the footprint - the Spot Marching method: heel-end / toe-end 40 %
                     of the foot, contour at half of that zone's peak pressure, with two contours in a zone
                     the first one from the heel side (the ball of the foot, not the toes). Falls back to the
                     principal axis of the footprint when a zone has no contour. Heel -> toe is decided from
                     the temporal centre-of-pressure movement during the stance.
    axis angle       atan2(ax, ay) in degrees, measured from the mat's vertical (+y) axis: 0 = pointing
                     straight along the mat, positive = toes turned toward +x.
    FPA              foot progression angle ("angle of the foot"), anatomical and the SAME for both feet:
                         right foot  FPA = +axis angle        left foot  FPA = -axis angle
                     positive = toe-out (outward), negative = toe-in.
    heel point       v37: the area centroid of the heel-end 30 % of the footprint,  u <= u_min + 0.30 *
                     (u_max - u_min), u being the position along the FOOT'S OWN axis. This is the reference
                     point of every distance (step / stride length, step width) and of the mid-axis.
                     (v35-v36 used the toe end, "distal 30 %"; the distal point is still stored.)
    walking direction / mid-axis   v37: the mat's vertical (+y) axis - the mat is not split into halves
                     and the axis is not tilted. The mid-axis is the vertical line through the mean x of
                     the midpoints between successive left / right heel points.
    Left / right     decided from footprints only, never from a fixed half of the mat: footsteps
                     alternate in time, and the two feet lie on opposite sides of the walking mid-axis.
                     The alternation phase (L-R-L... or R-L-R...) that fits the lateral positions best is
                     chosen; with a single footprint the side is reported as "unknown".
    arch index       Cavanagh & Rodgers (1987): the footprint without the toes (the distal 20 % of its length)
                     is divided into thirds along the foot axis; arch index = middle-third area / total area.
                     >= 0.26 flat foot, 0.21 - 0.26 normal (mid) arch, <= 0.21 high arch.

PARAMETER DEFINITIONS (all from detected contact events, calibrated cm and frame timestamps)
    contact event        first / last frame of a tracked footprint (initial contact / toe-off)
    placement distance   distance between the heel points of successive footprints
    step length          progression (along the walking direction) between successive opposite-foot heel points
    stride length        progression between two successive heel points of the SAME foot (left -> left,
                         right -> right)
    step width           lateral separation (perpendicular to the walking direction) between successive
                         opposite-foot heel points
    walking speed        progression of the heel points from the first to the last valid footprint divided by
                         the time between their initial contacts;  cadence = steps per minute
    stance time          toe-off minus initial contact of one foot
    swing time           stride time minus stance time of that foot
    double support       time during which the previous foot is still loaded when the next foot lands
    total path           sum of the distances along the distal-point trajectory
    valid step           a footprint that is complete (not cut by the mat edge), above the noise limits and
                         has a known side
  Timing parameters are only reported when the sampling rate is at least `min_fps_for_timing`.
  Nothing here is a clinical interpretation.
"""

import csv
import json
import math
import os

import numpy as np

try:                       # the analysis itself needs cv2 + scipy only for blur / morphology / labelling
    import cv2
except Exception:          # pragma: no cover
    cv2 = None
try:
    from scipy import ndimage as ndi
except Exception:          # pragma: no cover
    ndi = None

CONVENTION_TEXT = __doc__.split("PARAMETER DEFINITIONS")[0].split("COORDINATE CONVENTION", 1)[1]

DEFAULT_CONFIG = {
    "adc_threshold": 50.0,         # a footprint must reach this ADC value somewhere (noise rejection)
    "low_threshold_ratio": 0.5,    # cells above ratio*threshold belong to a footprint (hysteresis)
    "smooth_cells": 1.0,           # gaussian sigma (cells) before thresholding
    "close_cm": 2.0,               # morphological closing (bridges the midfoot gap)
    "min_area_cm2": 8.0,           # smaller regions are noise
    "min_frames": 3,               # shorter contacts are noise
    "distal_fraction": 0.30,
    "heel_fraction": 0.30,         # v37: heel point = area centroid of the heel-end 30 % of the footprint
    "toe_fraction": 0.20,          # v37: arch index leaves out the distal 20 % (toes)
    "walking_direction": "vertical",   # v37: the mat's long axis ("fitted" = v35 fitted line)
    "axis_px_per_cm": 16,          # resolution of the footprint picture the foot axis is measured on
    "min_fps_for_timing": 10.0,
    "max_cell_cm_for_foot_shape": 3.0,
    "min_foot_length_cm": 12.0,
    "max_foot_length_cm": 40.0,
    "max_single_footprint_cm": 36.0,   # v37: a longer space-time component is touching footprints
    "split_min_gap_s": 0.08,       # v37: touching footprints: smallest pause between two landings
    "split_min_episode_frames": 3,  # v37: cell activity shorter than this is flicker, not a landing
}


# ============================================================
# geometry
# ============================================================

def cell_size_cm(rows, cols, mat_width_cm, mat_length_cm):
    """(cell height along the length, cell width across the width) in cm."""
    return float(mat_length_cm) / rows, float(mat_width_cm) / cols


def cell_centres_cm(rows, cols, mat_width_cm, mat_length_cm):
    ch, cw = cell_size_cm(rows, cols, mat_width_cm, mat_length_cm)
    return (np.arange(cols) + 0.5) * cw, (np.arange(rows) + 0.5) * ch


def _unit(v):
    n = float(np.hypot(v[0], v[1]))
    return np.array([0.0, 1.0]) if n < 1e-9 else np.array([v[0] / n, v[1] / n])


def axis_angle_deg(axis):
    """Angle of the heel->toe unit vector from the mat's vertical (+y) axis, + toward +x."""
    return math.degrees(math.atan2(axis[0], axis[1]))


def fpa_deg(side, angle_deg):
    """Anatomical foot progression angle: + toe-out for both feet."""
    return angle_deg if side == "right" else (-angle_deg if side == "left" else None)


# ============================================================
# detection + tracking
# ============================================================

def _frame_masks(frames, cfg, ch, cw):
    """Boolean (T, R, C): cells that belong to a foot, per frame."""
    T, R, C = frames.shape
    thr_low = max(1.0, float(cfg["adc_threshold"]) * float(cfg["low_threshold_ratio"]))
    sig = float(cfg["smooth_cells"])
    kx = 2 * int(round(float(cfg["close_cm"]) / 2.0 / cw)) + 1
    ky = 2 * int(round(float(cfg["close_cm"]) / 2.0 / ch)) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(1, kx), max(1, ky)))
    masks = np.zeros((T, R, C), dtype=bool)
    for t in range(T):
        f = frames[t].astype(np.float32)
        if sig > 0:
            f = cv2.GaussianBlur(f, (0, 0), sig)
        m = (f >= thr_low).astype(np.uint8)
        if m.any() and (kx > 1 or ky > 1):
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        masks[t] = m.astype(bool)
    return masks


def _component_extent_cm(vox, ch, cw):
    """Length (cm) along the principal axis of the cells a space-time component ever covers."""
    rr, cc = np.nonzero(vox.any(axis=0))
    if rr.size < 3:
        return float(max(ch, cw))
    pts = np.column_stack([(cc + 0.5) * cw, (rr + 0.5) * ch])
    axis, c = _principal_axis(pts)
    u = (pts - c) @ axis
    return float(u.max() - u.min()) + float(max(ch, cw))


def _cells_extent_cm(rr, cc, ch, cw):
    if rr.size < 3:
        return float(max(ch, cw)) * max(1, rr.size)
    pts = np.column_stack([(cc + 0.5) * cw, (rr + 0.5) * ch])
    axis, c = _principal_axis(pts)
    u = (pts - c) @ axis
    return float(u.max() - u.min()) + float(max(ch, cw))


def _split_at_landing(vox, times, cfg, cell_cm=(1.0, 1.0)):
    """Split one space-time component made of two (or more) touching footprints. (vox_a, vox_b) or None.

    The onset of a cell is the first frame of its first real contact (a run of at least
    `split_min_episode_frames` frames; edge flicker is not a contact). The feet land one after the
    other, so a frame f divides the cells into an earlier foot (onset before f) and a later one. Cells
    starting after f that lie closer to the earlier foot than to the landing heel (the cells starting
    in f and f + 1) are the earlier foot's toes touching down while the next heel lands, and stay with
    it. Every onset frame is tried. A landing puts a whole heel down at once, so the next landing is
    the frame with the largest burst of onsets (cells starting in f and f + 1) among the frames that
    leave the earlier part foot-sized (at most `max_single_footprint_cm`) and the later part at least
    `min_foot_length_cm` long. The rest (one or more feet) is split again by the caller.
    """
    T = vox.shape[0]
    flat = vox.reshape(T, -1)
    cols = np.nonzero(flat.any(axis=0))[0]
    a = flat[:, cols]
    min_len = int(cfg.get("split_min_episode_frames", 3))
    run = np.zeros(a.shape[1], dtype=np.int32)
    onset = np.full(a.shape[1], -1, dtype=np.int64)
    for t in range(T):
        run = np.where(a[t], run + 1, 0)
        new = (onset < 0) & (run >= min_len)
        onset[new] = t - min_len + 1
    onset = np.where(onset >= 0, onset, np.argmax(a, axis=0))
    R, C = vox.shape[1:]
    rr, cc = np.divmod(cols, C)
    ch, cw = cell_cm
    min_foot = float(cfg.get("min_foot_length_cm", 12.0))
    max_single = float(cfg.get("max_single_footprint_cm", 36.0))
    t = np.asarray(times, dtype=float)
    first = int(onset.min())
    best = None
    for f in np.unique(onset):
        if f <= first or t[f] - t[first] < float(cfg.get("split_min_gap_s", 0.08)):
            continue
        early = onset < f
        core_b = (onset >= f) & (onset <= f + 1)
        if not core_b.any():
            continue
        grid_a = np.ones((R, C), dtype=np.uint8)
        grid_a[rr[early], cc[early]] = 0
        grid_b = np.ones((R, C), dtype=np.uint8)
        grid_b[rr[core_b], cc[core_b]] = 0
        da = ndi.distance_transform_edt(grid_a, sampling=(ch, cw))[rr, cc]
        db = ndi.distance_transform_edt(grid_b, sampling=(ch, cw))[rr, cc]
        to_a = early | ((onset >= f) & ~core_b & (da < db))
        if to_a.all() or not to_a.any():
            continue
        ea = _cells_extent_cm(rr[to_a], cc[to_a], ch, cw)
        eb = _cells_extent_cm(rr[~to_a], cc[~to_a], ch, cw)
        if min(ea, eb) < min_foot or ea > max_single:
            continue
        burst = int(core_b.sum())
        if best is None or burst > best[0]:
            best = (burst, to_a)
    if best is None:
        return None
    earlier = a & best[1][None, :]
    va = np.zeros_like(flat)
    vb = np.zeros_like(flat)
    va[:, cols] = earlier
    vb[:, cols] = a & ~earlier
    return va.reshape(vox.shape), vb.reshape(vox.shape)


def split_touching_footprints(labels, n, times, cfg, ch, cw):
    """v37: components longer than a foot (touching footprints - short steps or a narrow walk) are split
    at their landings (see _split_at_landing). Returns (labels, n)."""
    max_len = float(cfg.get("max_single_footprint_cm", 36.0))
    if n == 0:
        return labels, n
    slices = ndi.find_objects(labels)
    todo = [(lab, slices[lab - 1]) for lab in range(1, n + 1) if slices[lab - 1] is not None]
    next_label = n + 1
    while todo:
        lab, sl = todo.pop()
        vox = labels[sl] == lab
        if _component_extent_cm(vox, ch, cw) <= max_len:
            continue
        parts = _split_at_landing(vox, np.asarray(times)[sl[0]], cfg, (ch, cw))
        if parts is None:
            continue
        va, vb = parts
        view = labels[sl]
        view[vb] = next_label
        todo.append((lab, sl))
        todo.append((next_label, sl))
        next_label += 1
    return labels, next_label - 1


def merge_foot_parts(labels, ch, cw, cfg):
    """v37: the heel and the forefoot of one foot with no midfoot contact (a high arch) are two space-time
    components that overlap in time. Two components are one foot when their contact times overlap and
    together they are no longer than one footprint (two different feet are a step apart, much longer)."""
    max_len = float(cfg.get("max_single_footprint_cm", 36.0))
    while True:
        n = int(labels.max())
        if n < 2:
            return labels
        slices = ndi.find_objects(labels)
        info = []
        for lab in range(1, n + 1):
            sl = slices[lab - 1]
            if sl is None:
                continue
            vox = labels[sl] == lab
            frames_on = np.nonzero(vox.any(axis=(1, 2)))[0] + sl[0].start
            rr, cc = np.nonzero(vox.any(axis=0))
            info.append((lab, int(frames_on.min()), int(frames_on.max()), rr + sl[1].start, cc + sl[2].start))
        merged = False
        for i in range(len(info)):
            for j in range(i + 1, len(info)):
                la, a0, a1, ra, ca = info[i]
                lb, b0, b1, rb, cb = info[j]
                if a0 > b1 + 1 or b0 > a1 + 1:
                    continue                                   # not on the mat at the same time
                if _cells_extent_cm(np.concatenate([ra, rb]), np.concatenate([ca, cb]), ch, cw) > max_len:
                    continue
                labels[labels == lb] = la
                merged = True
                break
            if merged:
                break
        if not merged:
            out = np.zeros_like(labels)
            for k, lab in enumerate(np.unique(labels[labels > 0]), start=1):
                out[labels == lab] = k
            return out


def detect_and_track(frames, cfg, ch, cw, times=None):
    """Label the footprints in space-time.

    Returns (labels (T,R,C) int32 with 0 = no foot, rejected count). A footprint is one connected
    component of the space-time mask: the same cells in consecutive frames belong to the same foot,
    so the stance / unloading of a foot stays one track and the swing leaves a gap. The next
    footprint is at another place, so it is a new track. Small or short components and anything that
    never reaches the ADC threshold are rejected as noise.
    """
    masks = _frame_masks(frames, cfg, ch, cw)
    struct = np.ones((3, 3, 3), dtype=bool)
    labels, n = ndi.label(masks, structure=struct)
    if times is not None:
        labels, n = split_touching_footprints(labels, n, times, cfg, ch, cw)
    keep = np.zeros(n + 1, dtype=bool)
    rejected = 0
    if n:
        slices = ndi.find_objects(labels)
        for lab in range(1, n + 1):
            sl = slices[lab - 1]
            m = labels[sl] == lab
            fr = frames[sl]
            peak = float(fr[m].max()) if m.any() else 0.0
            per_frame_cells = m.reshape(m.shape[0], -1).sum(axis=1)
            max_area = float(per_frame_cells.max()) * ch * cw
            active_frames = int((per_frame_cells > 0).sum())
            if peak >= float(cfg["adc_threshold"]) and max_area >= float(cfg["min_area_cm2"]) \
                    and active_frames >= int(cfg["min_frames"]):
                keep[lab] = True
            else:
                rejected += 1
    relabel = np.zeros(n + 1, dtype=np.int32)
    relabel[keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
    labels = relabel[labels]
    if times is not None:
        labels = merge_foot_parts(labels, ch, cw, cfg)
    return labels, rejected


def _principal_axis(xy):
    """Unit vector of the largest-variance direction of the points (N,2) and the centroid."""
    c = xy.mean(axis=0)
    d = xy - c
    cov = d.T @ d / max(1, len(d))
    w, v = np.linalg.eigh(cov)
    return _unit(v[:, int(np.argmax(w))]), c


# ============================================================
# v37: foot axis (contour centres), heel point, arch index
# ============================================================

ARCH_FLAT_MIN = 0.26           # Cavanagh & Rodgers (1987)
ARCH_HIGH_MAX = 0.21


def arch_class(ai):
    if ai is None or not math.isfinite(float(ai)):
        return None
    return "Flat foot" if ai >= ARCH_FLAT_MIN else ("High arch" if ai <= ARCH_HIGH_MAX else "Mid arch")


def footprint_picture(xs, ys, values, mask, ch, cw, px_per_cm=16, margin_cells=3, crop=None):
    """High-resolution picture of one footprint, toes UP (row 0 = the far end of the crop).

    crop: optional bool cell mask whose bounding box (+ margin) is the picture area (default: `mask`), so
    pictures of several frames of one footprint share one geometry.
    Returns (pressure_img float32, mask_img bool, geometry) or None. geometry maps picture pixels to the
    mat:  x_cm = x0 + (col + 0.5) / ppc,   y_cm = y_top - (row + 0.5) / ppc.
    """
    if not np.asarray(mask).any():
        return None
    rr, cc = np.nonzero(mask if crop is None else crop)
    if rr.size == 0:
        return None
    R, C = mask.shape
    r0, r1 = max(0, rr.min() - margin_cells), min(R - 1, rr.max() + margin_cells)
    c0, c1 = max(0, cc.min() - margin_cells), min(C - 1, cc.max() + margin_cells)
    sub_v = np.where(mask, values, 0.0)[r0:r1 + 1, c0:c1 + 1].astype(np.float32)
    sub_m = mask[r0:r1 + 1, c0:c1 + 1].astype(np.float32)
    w = max(2, int(round((c1 - c0 + 1) * cw * px_per_cm)))
    h = max(2, int(round((r1 - r0 + 1) * ch * px_per_cm)))
    pres = np.clip(cv2.resize(sub_v, (w, h), interpolation=cv2.INTER_CUBIC), 0.0, None)[::-1]
    msk = (cv2.resize(sub_m, (w, h), interpolation=cv2.INTER_LINEAR) >= 0.5)[::-1]
    geo = {"x0": float(c0 * cw), "y_top": float((r1 + 1) * ch), "ppc": float(px_per_cm),
           "rows": (int(r0), int(r1)), "cols": (int(c0), int(c1))}
    return np.ascontiguousarray(pres), np.ascontiguousarray(msk & (pres > 0)), geo


def picture_to_mat(geo, x_px, y_px):
    return geo["x0"] + (float(x_px) + 0.5) / geo["ppc"], geo["y_top"] - (float(y_px) + 0.5) / geo["ppc"]


def _outline_cm(geo, outline, eps_cm=0.15):
    """Contour outline (picture px, "x,y x,y" text) -> simplified [[x_cm, y_cm], ...] on the mat."""
    from core import spot_geometry as SG
    pts = SG.outline_points(outline)
    if len(pts) < 3:
        return []
    cm = np.array([picture_to_mat(geo, x, y) for x, y in pts], dtype=np.float32).reshape(-1, 1, 2)
    simple = cv2.approxPolyDP(cm, eps_cm, True).reshape(-1, 2)
    return [[round(float(x), 2), round(float(y), 2)] for x, y in simple]


def footprint_axis(xs, ys, values, mask, ch, cw, px_per_cm=16):
    """Foot axis of one footprint with the Spot Marching method (core/spot_geometry.progression_points).

    Returns {"ok", "p1", "p2" ([x_cm, y_cm] forefoot / hindfoot contour centres), "axis_deg" (image /
    mat convention: + = toes toward +x), "fore_outline", "hind_outline" ([[x_cm, y_cm]...]),
    "fore_contours", "hind_contours"} or None. Needs the toes pointing to +y (walking up the mat).
    """
    from core import spot_geometry as SG
    pic = footprint_picture(xs, ys, values, mask, ch, cw, px_per_cm)
    if pic is None:
        return None
    pres, msk, geo = pic
    if not msk.any():
        return None
    pts = SG.progression_points(msk, pres)
    if pts is None:
        return None
    out = {"ok": bool(pts["ok"]), "p1": None, "p2": None, "axis_deg": None,
           "fore_contours": pts["fore_contours"], "hind_contours": pts["hind_contours"],
           "fore_outline": _outline_cm(geo, pts["fore_outline"]), "hind_outline": _outline_cm(geo, pts["hind_outline"])}
    if pts["p1"] is not None:
        out["p1"] = list(picture_to_mat(geo, *pts["p1"]))
    if pts["p2"] is not None:
        out["p2"] = list(picture_to_mat(geo, *pts["p2"]))
    if pts["ok"]:
        out["axis_deg"] = float(SG.progression_angle(pts["p1"], pts["p2"]))
    out["_picture"] = (msk, geo)            # for the arch index (dropped before saving)
    return out


def frame_axis(xs, ys, values, mask, footprint, ch, cw, px_per_cm=16):
    """Foot axis of ONE FRAME of a footprint (v37, Angle tab): the Spot Marching contours drawn on that
    frame's own pressure, in the forefoot / hindfoot zones of the WHOLE footprint (`footprint` = the
    footprint's cells over its stance).

    Walking needs the footprint's zones: in a single frame the contact rarely covers the whole foot (the
    toes land after the heel, the heel lifts before the toes), and zones taken from the frame's own
    extent would move with it. Same return value as footprint_axis (+ "zone_rows")."""
    from core import spot_geometry as SG
    pic = footprint_picture(xs, ys, values, mask, ch, cw, px_per_cm, crop=footprint)
    if pic is None:
        return None
    pres, msk, geo = pic
    if not msk.any():
        return None
    fp = footprint_picture(xs, ys, footprint.astype(np.float32), footprint, ch, cw, px_per_cm, crop=footprint)
    act = np.flatnonzero(fp[1].any(axis=1)) if fp is not None else np.flatnonzero(msk.any(axis=1))
    if act.size == 0:
        return None
    fore_rows, hind_rows = SG.zone_rows(int(act[0]), int(act[-1]))
    fore = SG.zone_contour(msk, pres, fore_rows)
    hind = SG.zone_contour(msk, pres, hind_rows)
    p1 = fore["centre"] if fore else None
    p2 = hind["centre"] if hind else None
    ok = bool(p1 is not None and p2 is not None and p1[1] < p2[1])
    out = {"ok": ok, "p1": None, "p2": None, "axis_deg": None,
           "fore_contours": fore["contours"] if fore else 0, "hind_contours": hind["contours"] if hind else 0,
           "fore_outline": _outline_cm(geo, fore["outline"]) if fore else [],
           "hind_outline": _outline_cm(geo, hind["outline"]) if hind else [],
           "zone_rows": [list(fore_rows), list(hind_rows)]}
    if p1 is not None:
        out["p1"] = list(picture_to_mat(geo, *p1))
    if p2 is not None:
        out["p2"] = list(picture_to_mat(geo, *p2))
    if ok:
        out["axis_deg"] = float(SG.progression_angle(p1, p2))
    return out


def footprint_outline_mask(xs, ys, comp, mask, ch, cw, cfg, px_per_cm=8):
    """The footprint as a smooth high-resolution region: the composite pressure, smoothed like the frames
    the contacts are detected on (gaussian, `smooth_cells`), up-sampled (cubic) and cut at the contact
    level (half the ADC threshold). Independent of how the foot lies on the cell grid.
    Returns (mask_img, geometry) like footprint_picture, or None."""
    sig = float(cfg.get("smooth_cells", 1.0))
    sm = cv2.GaussianBlur(np.where(mask, comp, 0.0).astype(np.float32), (0, 0), sig) if sig > 0 else comp
    near = ndi.binary_dilation(mask, iterations=2)
    pic = footprint_picture(xs, ys, sm, near, ch, cw, px_per_cm)
    if pic is None:
        return None
    pres, _m, geo = pic
    level = max(1.0, float(cfg["adc_threshold"]) * float(cfg["low_threshold_ratio"]))
    return pres >= level, geo


def picture_points_cm(msk, geo, step=2):
    """Mat coordinates (cm) of the footprint picture's pixels (every `step`-th pixel in both directions)."""
    rr, cc = np.nonzero(msk[::step, ::step])
    rr, cc = rr * step, cc * step
    return np.column_stack([geo["x0"] + (cc + 0.5) / geo["ppc"], geo["y_top"] - (rr + 0.5) / geo["ppc"]])


def heel_point(px, axis, frac=0.30):
    """Area centroid of the heel-end `frac` of the footprint cells px (N, 2) along the unit axis heel->toe."""
    u = px @ axis
    u0, u1 = float(u.min()), float(u.max())
    sel = u <= u0 + frac * (u1 - u0)
    return px[sel].mean(axis=0)


def arch_index(px, axis, toe_frac=0.20):
    """Cavanagh-Rodgers arch index of the footprint cells px (N, 2): the footprint without the distal
    `toe_frac` of its length, in thirds along the axis; middle-third area / total area. Equal-size cells."""
    u = px @ axis
    u0, u1 = float(u.min()), float(u.max())
    end = u0 + (1.0 - toe_frac) * (u1 - u0)
    keep = u <= end
    if keep.sum() < 6:
        return None
    third = (end - u0) / 3.0
    mid = keep & (u > u0 + third) & (u <= u0 + 2 * third)
    return float(mid.sum() / keep.sum())


def analyse_track(track_id, labels, frames, times, xs, ys, ch, cw, cfg):
    """Everything about one footprint: size, axis, distal point, timing, per-frame table."""
    T, R, C = labels.shape
    mask3 = labels == track_id
    idx_t = np.nonzero(mask3.any(axis=(1, 2)))[0]
    t_a, t_b = int(idx_t[0]), int(idx_t[-1])
    sub_m = mask3[t_a:t_b + 1]
    sub_f = np.where(sub_m, frames[t_a:t_b + 1], 0.0).astype(np.float32)
    comp = sub_f.max(axis=0)                          # composite footprint pressure (max over stance)
    union = sub_m.any(axis=0)
    rr, cc = np.nonzero(union)
    px = np.column_stack([xs[cc], ys[rr]])
    w = comp[rr, cc].astype(np.float64)
    area = float(union.sum()) * ch * cw
    partial = bool(rr.min() == 0 or rr.max() == R - 1 or cc.min() == 0 or cc.max() == C - 1)

    axis, centroid = _principal_axis(px)
    # per-frame centre of pressure + total load
    per_frame = []
    cop = []
    for k in range(sub_m.shape[0]):
        fk = sub_f[k]
        s = float(fk.sum())
        if s <= 0:
            continue
        r_k, c_k = np.nonzero(sub_m[k])
        wk = fk[r_k, c_k].astype(np.float64)
        cx = float((xs[c_k] * wk).sum() / wk.sum())
        cy = float((ys[r_k] * wk).sum() / wk.sum())
        cop.append((times[t_a + k], cx, cy))
        per_frame.append({"frame": t_a + k, "time_s": float(times[t_a + k]), "area_cm2": float(len(r_k) * ch * cw),
                          "load": s, "peak": float(fk.max()), "cop_x_cm": cx, "cop_y_cm": cy})
    # orientation heel -> toe from the COP movement along the axis during the stance
    method = "cop-progression"
    flip = False
    if len(cop) >= 3:
        tt = np.array([c[0] for c in cop]); u = np.array([(c[1] - centroid[0]) * axis[0] + (c[2] - centroid[1]) * axis[1]
                                                          for c in cop])
        slope = float(np.polyfit(tt - tt.mean(), u, 1)[0]) if np.ptp(tt) > 0 else 0.0
        travel = float(u[-1] - u[0])
        if abs(travel) >= 1.0:
            flip = slope < 0
        else:
            method = "walking-direction"
            flip = axis[1] < 0
    else:
        method = "walking-direction"
        flip = axis[1] < 0
    if flip:
        axis = -axis
    # v37: foot axis from the forefoot / hindfoot contour centres of the composite footprint (Spot Marching
    # method); the principal axis above is the fallback
    axis_method = "principal axis"
    contour = None
    try:
        contour = footprint_axis(xs, ys, comp, union, ch, cw, int(cfg.get("axis_px_per_cm", 16)))
    except Exception:
        contour = None
    if contour and contour["ok"]:
        a = _unit(np.array(contour["p1"]) - np.array(contour["p2"]))
        if float(np.dot(a, axis)) > 0.5:                 # same general heel -> toe direction
            axis = a
            axis_method = "contour centres"
    heel = heel_point(px, axis, float(cfg.get("heel_fraction", 0.30)))
    # arch index on a smooth high-resolution outline of the footprint (the 1-cm cells alias a rotated foot)
    if contour:
        contour.pop("_picture", None)
    try:
        outline = footprint_outline_mask(xs, ys, comp, union, ch, cw, cfg)
    except Exception:
        outline = None
    ai = arch_index(picture_points_cm(*outline, step=1) if outline is not None and outline[0].any() else px,
                    axis, float(cfg.get("toe_fraction", 0.20)))
    u_all = (px - centroid) @ axis
    v_all = (px - centroid) @ np.array([axis[1], -axis[0]])      # axis rotated to the foot's right
    u_min, u_max = float(u_all.min()), float(u_all.max())
    frac = float(cfg["distal_fraction"])
    dist = u_all >= u_max - frac * (u_max - u_min)
    prox = u_all <= u_min + frac * (u_max - u_min)
    wd = np.maximum(w[dist], 1e-6)
    distal_pt = (px[dist] * wd[:, None]).sum(axis=0) / wd.sum()
    wp = np.maximum(w[prox], 1e-6)
    proximal_pt = (px[prox] * wp[:, None]).sum(axis=0) / wp.sum()
    length = u_max - u_min
    width = float(v_all.max() - v_all.min())
    # peak-load frame -> loading / unloading label
    loads = np.array([p["load"] for p in per_frame])
    k_peak = int(np.argmax(loads)) if len(loads) else 0
    for k, p in enumerate(per_frame):
        p["phase"] = "loading" if k < k_peak else ("peak" if k == k_peak else "unloading")
        p["stance_pct"] = float(100.0 * (p["time_s"] - times[t_a]) / max(1e-9, times[t_b] - times[t_a])) if t_b > t_a else 0.0
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
    return {
        "track": int(track_id),
        "first_frame": t_a, "last_frame": t_b,
        "t_contact_s": float(times[t_a]), "t_off_s": float(times[t_b]),
        "stance_s": float(times[t_b] - times[t_a] + dt),
        "n_frames": int(t_b - t_a + 1),
        "area_cm2": area, "length_cm": float(length), "width_cm": width,
        "peak_adc": float(comp.max()),
        "centroid_x_cm": float(centroid[0]), "centroid_y_cm": float(centroid[1]),
        "axis_x": float(axis[0]), "axis_y": float(axis[1]),
        "axis_angle_deg": axis_angle_deg(axis),
        "axis_method": axis_method,
        "contour": contour,
        "heel_x_cm": float(heel[0]), "heel_y_cm": float(heel[1]),
        "arch_index": ai, "arch_class": arch_class(ai),
        "orientation_method": method,
        "distal_x_cm": float(distal_pt[0]), "distal_y_cm": float(distal_pt[1]),
        "proximal_x_cm": float(proximal_pt[0]), "proximal_y_cm": float(proximal_pt[1]),
        "partial": partial,
        "union_cells": [[int(a), int(b)] for a, b in zip(rr.tolist(), cc.tolist())],
        "per_frame": per_frame,
    }


# ============================================================
# left / right, mid-axis, parameters
# ============================================================

def _walk_direction(points):
    """Unit vector of the walking direction from the ordered distal points (+y when undetermined)."""
    if len(points) < 2:
        return np.array([0.0, 1.0])
    p = np.asarray(points, float)
    d, _ = _principal_axis(p)
    if float(np.dot(d, p[-1] - p[0])) < 0:
        d = -d
    return d


def assign_sides(tracks, walk_dir, mid_point):
    """Left / right from the temporal sequence + lateral position (no fixed halves of the mat)."""
    n = len(tracks)
    if n < 2:
        for t in tracks:
            t["side"], t["side_confidence"] = "unknown", 0.0
        return
    right = np.array([walk_dir[1], -walk_dir[0]])               # walker's right in (x, y) coordinates
    off = np.array([float(np.dot(np.array([t["heel_x_cm"], t["heel_y_cm"]]) - mid_point, right)) for t in tracks])
    # hypothesis A: first footprint is LEFT, then alternate; B: first is RIGHT
    sign = np.array([(-1.0 if i % 2 == 0 else 1.0) for i in range(n)])
    score_a = float((sign * off).sum())
    score_b = -score_a
    first_left = score_a >= score_b
    total = float(np.abs(off).sum()) + 1e-9
    conf = float(min(1.0, abs(score_a) / total))
    for i, t in enumerate(tracks):
        left = (i % 2 == 0) == first_left
        t["side"] = "left" if left else "right"
        t["side_confidence"] = conf
        t["lateral_offset_cm"] = float(off[i])


def compute_parameters(tracks, fps, cfg, walk_dir):
    """Step / stride / width / timing from the ordered tracks. All values in cm or s, or None."""
    use_timing = fps >= float(cfg["min_fps_for_timing"])
    n = len(tracks)
    right = np.array([walk_dir[1], -walk_dir[0]])
    pts = [np.array([t["heel_x_cm"], t["heel_y_cm"]]) for t in tracks]          # v37: heel points
    steps = []
    for i, t in enumerate(tracks):
        rec = {"step": i + 1, "side": t["side"], "valid": bool(t.get("valid", False)),
               "t_contact_s": t["t_contact_s"], "t_off_s": t["t_off_s"],
               "heel_x_cm": t["heel_x_cm"], "heel_y_cm": t["heel_y_cm"],
               "distal_x_cm": t["distal_x_cm"], "distal_y_cm": t["distal_y_cm"],
               "axis_angle_deg": t["axis_angle_deg"], "axis_method": t.get("axis_method"),
               "arch_index": t.get("arch_index"), "arch_class": t.get("arch_class"),
               "fpa_deg": fpa_deg(t["side"], t["axis_angle_deg"]),
               "placement_distance_cm": None, "step_length_cm": None, "stride_length_cm": None,
               "step_width_cm": None, "step_time_s": None, "stride_time_s": None, "stance_s": None,
               "swing_s": None, "double_support_s": None,
               "foot_length_cm": t["length_cm"], "foot_width_cm": t["width_cm"], "area_cm2": t["area_cm2"],
               "partial": t["partial"]}
        if i > 0:
            d = pts[i] - pts[i - 1]
            rec["placement_distance_cm"] = float(np.hypot(*d))
            both = t.get("valid") and tracks[i - 1].get("valid") and t["side"] != tracks[i - 1]["side"] \
                and "unknown" not in (t["side"], tracks[i - 1]["side"])
            if both:
                rec["step_length_cm"] = float(abs(np.dot(d, walk_dir)))
                rec["step_width_cm"] = float(abs(np.dot(d, right)))
            if use_timing:
                rec["step_time_s"] = float(t["t_contact_s"] - tracks[i - 1]["t_contact_s"])
                prev_end = tracks[i - 1]["t_off_s"] + t["_dt"]
                ds = max(0.0, prev_end - t["t_contact_s"])
                if not tracks[i - 1].get("truncated_start"):
                    rec["double_support_s"] = float(ds)
        if i > 1 and t.get("valid") and tracks[i - 2].get("valid") and t["side"] == tracks[i - 2]["side"]:
            rec["stride_length_cm"] = float(abs(np.dot(pts[i] - pts[i - 2], walk_dir)))
            if use_timing:
                rec["stride_time_s"] = float(t["t_contact_s"] - tracks[i - 2]["t_contact_s"])
        if use_timing and not t.get("truncated_start") and not t.get("truncated_end"):
            rec["stance_s"] = t["stance_s"]
            if i > 1 and rec["stride_time_s"] is not None:
                prev = tracks[i - 2]
                if not prev.get("truncated_start") and not prev.get("truncated_end"):
                    rec["swing_s"] = float(max(0.0, rec["stride_time_s"] - prev["stance_s"]))   # swing of the previous same-side stride
        steps.append(rec)
    return steps


def _mean_sd(vals):
    v = [x for x in vals if x is not None]
    if not v:
        return {"n": 0, "mean": None, "sd": None}
    return {"n": len(v), "mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0}


def analyse_walk(frames, times, mat_width_cm=45.0, mat_length_cm=135.0, adc_threshold=50.0, config=None,
                 demo=False):
    """Full Dynamic analysis of a recorded walk.

    frames  (T, rows, cols) raw ADC, row 0 = initial end of the mat
    times   (T,) seconds since the start of the recording (the real frame timestamps)
    """
    frames = np.asarray(frames, dtype=np.float32)
    times = np.asarray(times, dtype=np.float64)
    if frames.ndim != 3 or len(frames) != len(times):
        raise ValueError("frames must be (T, rows, cols) with one timestamp per frame")
    T, R, C = frames.shape
    cfg = dict(DEFAULT_CONFIG)
    cfg["adc_threshold"] = float(adc_threshold)
    if config:
        cfg.update(config)
    ch, cw = cell_size_cm(R, C, mat_width_cm, mat_length_cm)
    xs, ys = cell_centres_cm(R, C, mat_width_cm, mat_length_cm)
    dts = np.diff(times) if T > 1 else np.array([0.04])
    dt = float(np.median(dts)) if len(dts) else 0.04
    fps = 1.0 / dt if dt > 0 else 0.0
    warnings = []
    if max(ch, cw) > float(cfg["max_cell_cm_for_foot_shape"]):
        warnings.append(f"Sensor cells are {cw:.1f} x {ch:.1f} cm: too coarse for reliable foot shape / orientation.")
    if fps < float(cfg["min_fps_for_timing"]):
        warnings.append(f"Sampling rate {fps:.1f} Hz is too low for stance / swing / double-support timing.")

    labels, rejected = detect_and_track(frames, cfg, ch, cw, times)
    n_tracks = int(labels.max())
    tracks = [analyse_track(i, labels, frames, times, xs, ys, ch, cw, cfg) for i in range(1, n_tracks + 1)]
    # shape plausibility: a footprint that is far too short / long is not a clean foot
    for t in tracks:
        t["_dt"] = dt
        t["truncated_start"] = t["first_frame"] == 0
        t["truncated_end"] = t["last_frame"] == T - 1
        t["plausible"] = float(cfg["min_foot_length_cm"]) <= t["length_cm"] <= float(cfg["max_foot_length_cm"])
    tracks.sort(key=lambda t: (t["t_contact_s"], t["centroid_y_cm"]))
    remap = np.zeros(int(labels.max()) + 1, dtype=labels.dtype)
    for i, t in enumerate(tracks):
        remap[t["track"]] = i + 1
        t["track"] = i + 1
    labels = remap[labels]                 # label image uses the same time-ordered numbering as the tracks
    # v37: heel points; the walking direction is the mat's vertical axis (the user's definition), the
    # fitted direction is kept for information
    pts = [np.array([t["heel_x_cm"], t["heel_y_cm"]]) for t in tracks]
    fitted_dir = _walk_direction(pts) if pts else np.array([0.0, 1.0])
    walk_dir = fitted_dir if cfg.get("walking_direction") == "fitted" else np.array([0.0, 1.0])
    mid_point = np.mean(pts, axis=0) if pts else np.array([cw * C / 2, 0.0])
    assign_sides(tracks, walk_dir, mid_point)
    for t in tracks:
        t["valid"] = bool((not t["partial"]) and t["plausible"] and t["side"] != "unknown")
    steps = compute_parameters(tracks, fps, cfg, walk_dir)

    # mid-axis: the midpoints between successive opposite-foot heel points; a vertical line through their mean x
    mids = []
    for a, b in zip(tracks, tracks[1:]):
        if a["valid"] and b["valid"] and a["side"] != b["side"]:
            mids.append([0.5 * (a["heel_x_cm"] + b["heel_x_cm"]), 0.5 * (a["heel_y_cm"] + b["heel_y_cm"])])
    mid_axis_x = float(np.mean([m[0] for m in mids])) if mids else (float(mid_point[0]) if pts else None)
    valid = [t for t in tracks if t["valid"]]
    vpts = np.array([[t["heel_x_cm"], t["heel_y_cm"]] for t in valid]) if valid else np.zeros((0, 2))
    path = float(sum(np.hypot(*(vpts[i] - vpts[i - 1])) for i in range(1, len(vpts)))) if len(vpts) > 1 else 0.0
    walk_angle = axis_angle_deg(walk_dir)
    for rec, t in zip(steps, tracks):
        rec["fpa_vs_walking_line_deg"] = fpa_deg(t["side"], t["axis_angle_deg"] - walk_angle) if t["side"] != "unknown" else None

    summary = {
        "valid_steps": len(valid), "detected_footprints": len(tracks), "rejected_noise_regions": int(rejected),
        "total_path_cm": path,
        "walk_extent_y_cm": float(vpts[-1, 1] - vpts[0, 1]) if len(vpts) > 1 else 0.0,
        "walking_direction_angle_deg": walk_angle,
        "fitted_direction_angle_deg": axis_angle_deg(fitted_dir),
        "mid_axis_x_cm": mid_axis_x,
        "duration_s": float(times[-1] - times[0]) if T > 1 else 0.0,
        "mean_walking_speed_cm_s": None,
        "cadence_steps_min": None,
        "step_length_cm": _mean_sd([s["step_length_cm"] for s in steps]),
        "stride_length_cm": _mean_sd([s["stride_length_cm"] for s in steps]),
        "stride_left_cm": _mean_sd([s["stride_length_cm"] for s in steps if s["side"] == "left"]),
        "stride_right_cm": _mean_sd([s["stride_length_cm"] for s in steps if s["side"] == "right"]),
        "arch_index_left": _mean_sd([s["arch_index"] for s in steps if s["valid"] and s["side"] == "left"]),
        "arch_index_right": _mean_sd([s["arch_index"] for s in steps if s["valid"] and s["side"] == "right"]),
        "step_width_cm": _mean_sd([s["step_width_cm"] for s in steps]),
        "placement_distance_cm": _mean_sd([s["placement_distance_cm"] for s in steps if s["valid"]]),
        "step_time_s": _mean_sd([s["step_time_s"] for s in steps if s["valid"]]),
        "stance_s": _mean_sd([s["stance_s"] for s in steps if s["valid"]]),
        "swing_s": _mean_sd([s["swing_s"] for s in steps if s["valid"]]),
        "double_support_s": _mean_sd([s["double_support_s"] for s in steps if s["valid"]]),
        "fpa_left_deg": _mean_sd([s["fpa_deg"] for s in steps if s["valid"] and s["side"] == "left"]),
        "fpa_right_deg": _mean_sd([s["fpa_deg"] for s in steps if s["valid"] and s["side"] == "right"]),
    }
    if len(valid) > 1 and valid[-1]["t_contact_s"] > valid[0]["t_contact_s"]:
        dt_walk = valid[-1]["t_contact_s"] - valid[0]["t_contact_s"]
        # v37: progression along the walking direction (v35-v36: straight distance between distal points)
        summary["mean_walking_speed_cm_s"] = float(abs(np.dot(vpts[-1] - vpts[0], walk_dir)) / dt_walk)
        summary["cadence_steps_min"] = float(60.0 * (len(valid) - 1) / dt_walk)
    for side in ("left", "right"):
        ai = summary[f"arch_index_{side}"]["mean"]
        summary[f"arch_class_{side}"] = arch_class(ai) if ai is not None else None

    for t in tracks:
        t.pop("_dt", None)
    result = {
        "version": 2,
        "demo": bool(demo),
        "mat": {"width_cm": float(mat_width_cm), "length_cm": float(mat_length_cm), "rows": R, "cols": C,
                "cell_height_cm": ch, "cell_width_cm": cw},
        "sampling": {"frames": T, "fps": fps, "median_dt_s": dt},
        "config": cfg,
        "convention": CONVENTION_TEXT.strip(),
        "walking": {"direction_x": float(walk_dir[0]), "direction_y": float(walk_dir[1]),
                    "fit_point_x_cm": float(mid_point[0]), "fit_point_y_cm": float(mid_point[1]),
                    "mid_axis_points_cm": mids},
        "tracks": tracks,
        "steps": steps,
        "summary": summary,
        "warnings": warnings,
    }
    result["_labels"] = labels
    return result


# ============================================================
# saving
# ============================================================

STEP_COLUMNS = ["step", "side", "valid", "partial", "t_contact_s", "t_off_s", "heel_x_cm", "heel_y_cm",
                "distal_x_cm", "distal_y_cm", "axis_angle_deg", "axis_method", "fpa_deg", "fpa_vs_walking_line_deg",
                "placement_distance_cm", "step_length_cm", "stride_length_cm", "step_width_cm", "step_time_s",
                "stride_time_s", "stance_s", "swing_s", "double_support_s", "foot_length_cm", "foot_width_cm",
                "area_cm2", "arch_index", "arch_class"]


def _round(v, n=4):
    return "" if v is None else (round(v, n) if isinstance(v, float) else v)


def save_analysis(result, folder, extra_config=None):
    """Write the DERIVED results into `folder` (the session's analysis/ folder, separate from raw/)."""
    os.makedirs(folder, exist_ok=True)
    labels = result.get("_labels")
    out = {k: v for k, v in result.items() if k != "_labels"}
    tracks_slim = []
    for t in out["tracks"]:
        s = {k: v for k, v in t.items() if k not in ("union_cells", "per_frame")}
        tracks_slim.append(s)
    out["tracks"] = tracks_slim
    with open(os.path.join(folder, "dynamic_analysis.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    cfg = {"analysis": result["config"], "mat": result["mat"], "sampling": result["sampling"],
           "convention": result["convention"]}
    if extra_config:
        cfg.update(extra_config)
    with open(os.path.join(folder, "analysis_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    with open(os.path.join(folder, "dynamic_steps.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(STEP_COLUMNS)
        for s in result["steps"]:
            w.writerow([_round(s.get(c)) for c in STEP_COLUMNS])
    with open(os.path.join(folder, "dynamic_frame_tracks.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "time_s", "track", "side", "phase", "stance_pct", "area_cm2", "load_adc_sum",
                    "peak_adc", "cop_x_cm", "cop_y_cm"])
        rows = []
        for t in result["tracks"]:
            for p in t["per_frame"]:
                rows.append((p["frame"], p["time_s"], t["track"], t["side"], p["phase"], p["stance_pct"],
                             p["area_cm2"], p["load"], p["peak"], p["cop_x_cm"], p["cop_y_cm"]))
        for r in sorted(rows, key=lambda r: (r[0], r[2])):
            w.writerow([r[0], round(r[1], 4), r[2], r[3], r[4], round(r[5], 1), round(r[6], 2), round(r[7], 1),
                        round(r[8], 1), round(r[9], 3), round(r[10], 3)])
    if labels is not None:
        np.savez_compressed(os.path.join(folder, "dynamic_labels.npz"), labels=labels.astype(np.uint8))


def load_analysis(folder):
    """The saved dynamic_analysis.json of a session's analysis folder, or None."""
    try:
        with open(os.path.join(folder, "dynamic_analysis.json"), encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save_raw(folder, frames, times, timestamps_iso, meta):
    """Write the RAW recording: continuous ADC CSV (one line per matrix row, like the other tests),
    the same frames as a binary array, the frame timestamps and the recording metadata."""
    os.makedirs(folder, exist_ok=True)
    frames = np.asarray(frames)
    T, R, C = frames.shape
    csv_path = os.path.join(folder, "dynamic_raw_adc.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Frame", "Timestamp", "Elapsed_Sec", "Row_Index"] + [f"Col_{c}" for c in range(C)])
        for k in range(T):
            ts = timestamps_iso[k] if timestamps_iso is not None and k < len(timestamps_iso) else ""
            el = f"{float(times[k]):.6f}"
            fr = frames[k]
            for r in range(R):
                w.writerow([k, ts, el, r] + [int(v) for v in fr[r]])
    np.savez_compressed(os.path.join(folder, "dynamic_raw_frames.npz"), frames=frames.astype(np.uint16),
                        times_s=np.asarray(times, dtype=np.float64))
    with open(os.path.join(folder, "dynamic_frame_times.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Frame", "Timestamp", "Elapsed_Sec"])
        for k in range(T):
            ts = timestamps_iso[k] if timestamps_iso is not None and k < len(timestamps_iso) else ""
            w.writerow([k, ts, f"{float(times[k]):.6f}"])
    meta = dict(meta)
    meta.update({"frames": int(T), "rows": int(R), "cols": int(C), "coordinate_convention": CONVENTION_TEXT.strip(),
                 "raw_files": ["dynamic_raw_adc.csv", "dynamic_raw_frames.npz", "dynamic_frame_times.csv"]})
    with open(os.path.join(folder, "recording_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return csv_path


def load_raw(folder):
    """(frames (T,R,C) float32, times (T,), meta dict) from a session's raw/ folder."""
    z = np.load(os.path.join(folder, "dynamic_raw_frames.npz"))
    try:
        with open(os.path.join(folder, "recording_meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        meta = {}
    return z["frames"].astype(np.float32), z["times_s"], meta


# ============================================================
# rendering: heatmap frames, overlay, video
# ============================================================

PX_PER_CM = 8                      # video / analysis view resolution: 45 x 135 cm -> 360 x 1080 px
LEFT_BGR = (255, 220, 0)           # left footprint outline / labels  (cyan)
RIGHT_BGR = (0, 230, 255)          # right footprint outline / labels (yellow)
UNKNOWN_BGR = (230, 230, 230)


def display_clean(frame, adc_threshold, cell_cm=1.0):
    """v38.3: a frame as the Dynamic live view shows it - like the Postural / Spot Marching live mat (core/render.py):
    values below the ADC threshold are 0 and the same light gaussian (in cm) smooths the cells. Display only: the
    recording and the analysis keep the raw values."""
    from scipy.ndimage import gaussian_filter
    from core import render as RND
    f = np.asarray(frame, dtype=np.float32).copy()
    thr = float(adc_threshold or 0)
    if thr > 0:
        f[f < thr] = 0.0
    sigma_cm = RND.gaussian_sigma() * 28.0 / 16.0          # the Postural mat: 16 cells over 28 cm
    return gaussian_filter(f, sigma=max(0.0, sigma_cm / max(float(cell_cm), 1e-6)))


def render_frame(frame, vmax, px_per_cm=PX_PER_CM, mat_width_cm=45.0, mat_length_cm=135.0):
    """Heatmap of one ADC frame, true proportions, row 0 at the BOTTOM. Returns BGR uint8."""
    w = int(round(mat_width_cm * px_per_cm))
    h = int(round(mat_length_cm * px_per_cm))
    f = np.asarray(frame, dtype=np.float32)
    f = np.clip(f / max(1.0, float(vmax)), 0.0, 1.0)
    big = cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)
    big = np.clip(big, 0.0, 1.0)
    img = cv2.applyColorMap((big * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return np.ascontiguousarray(img[::-1])


def _render_job(args):
    frame, vmax, px, mw, ml = args
    return render_frame(frame, vmax, px, mw, ml)


def to_px(x_cm, y_cm, px_per_cm, mat_length_cm):
    """Mat coordinates (cm) -> image pixel (row 0 at the bottom)."""
    return int(round(x_cm * px_per_cm)), int(round((mat_length_cm - y_cm) * px_per_cm))


def draw_overlay(img, result, upto_time=None, show_footprints=True, show_points=True, show_orientation=True,
                 show_midaxis=True, px_per_cm=PX_PER_CM):
    """Analysis overlay on a COPY of the heatmap picture (the heatmap itself is never altered)."""
    out = img.copy()
    if result is None:
        return out
    ml = result["mat"]["length_cm"]
    rows, cols = result["mat"]["rows"], result["mat"]["cols"]
    ch, cw = result["mat"]["cell_height_cm"], result["mat"]["cell_width_cm"]
    tracks = result["tracks"]
    lab_cache = result.get("_labels")
    shown = [t for t in tracks if upto_time is None or t["t_contact_s"] <= upto_time + 1e-9]
    thick = max(1, int(round(px_per_cm / 4)))

    def col(t):
        return LEFT_BGR if t["side"] == "left" else (RIGHT_BGR if t["side"] == "right" else UNKNOWN_BGR)

    if show_midaxis:
        pts = [t for t in shown if t.get("valid")]
        hx = lambda t: t.get("heel_x_cm", t["distal_x_cm"])          # noqa: E731  (v35-v36 analyses: distal)
        hy = lambda t: t.get("heel_y_cm", t["distal_y_cm"])          # noqa: E731
        line = [to_px(hx(t), hy(t), px_per_cm, ml) for t in pts]
        mids = [(0.5 * (hx(a) + hx(b)), 0.5 * (hy(a) + hy(b))) for a, b in zip(pts, pts[1:]) if a["side"] != b["side"]]
        if len(line) >= 2:
            for a, b in zip(line, line[1:]):
                cv2.line(out, a, b, (200, 200, 200), 1, cv2.LINE_AA)
        if mids:
            # v37: the mid-axis is vertical, through the mean x of the heel midpoints
            mx = float(np.mean([m[0] for m in mids]))
            y0 = min(m[1] for m in mids) - 15.0
            y1 = max(m[1] for m in mids) + 15.0
            cv2.line(out, to_px(mx, max(0.0, y0), px_per_cm, ml), to_px(mx, min(ml, y1), px_per_cm, ml),
                     (255, 255, 255), thick + 1, cv2.LINE_AA)
            for m in mids:
                cv2.circle(out, to_px(m[0], m[1], px_per_cm, ml), thick + 2, (255, 255, 255), -1, cv2.LINE_AA)
    for t in shown:
        c = col(t)
        if show_footprints and t.get("union_cells"):
            m = np.zeros((rows, cols), np.uint8)
            cells = np.array(t["union_cells"])
            m[cells[:, 0], cells[:, 1]] = 255
            big = cv2.resize(m, (int(round(result["mat"]["width_cm"] * px_per_cm)), int(round(ml * px_per_cm))),
                             interpolation=cv2.INTER_NEAREST)[::-1]
            cnts, _ = cv2.findContours(big, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(out, cnts, -1, c, thick, cv2.LINE_AA)
        cx, cy = to_px(t["centroid_x_cm"], t["centroid_y_cm"], px_per_cm, ml)
        if show_orientation:
            half = 0.5 * t["length_cm"]
            ax, ay = t["axis_x"], t["axis_y"]
            p0 = to_px(t["centroid_x_cm"] - ax * half, t["centroid_y_cm"] - ay * half, px_per_cm, ml)
            p1 = to_px(t["centroid_x_cm"] + ax * half, t["centroid_y_cm"] + ay * half, px_per_cm, ml)
            cv2.arrowedLine(out, p0, p1, c, thick, cv2.LINE_AA, tipLength=0.12)
        if show_points:
            px_, py_ = to_px(t.get("heel_x_cm", t["distal_x_cm"]), t.get("heel_y_cm", t["distal_y_cm"]), px_per_cm, ml)
            cv2.circle(out, (px_, py_), thick * 2 + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(out, (px_, py_), thick * 2 - 1, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(out, (px_, py_), thick * 2 + 1, c, 1, cv2.LINE_AA)
        tag = ("L" if t["side"] == "left" else "R" if t["side"] == "right" else "?") + str(t["track"])
        scale = max(0.4, px_per_cm / 14.0)
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        org = (max(2, min(out.shape[1] - tw - 2, cx - tw // 2)), max(th + 2, cy - int(t["length_cm"] * px_per_cm / 2) - 6))
        cv2.rectangle(out, (org[0] - 2, org[1] - th - 2), (org[0] + tw + 2, org[1] + 3), (0, 0, 0), -1)
        cv2.putText(out, tag, org, cv2.FONT_HERSHEY_SIMPLEX, scale, c, 1, cv2.LINE_AA)
    return out


def draw_scale(img, mat_length_cm=135.0, px_per_cm=PX_PER_CM):
    """Thin ruler on the left edge: tick every 10 cm along the walking direction (labels every 30 cm)."""
    out = img.copy()
    for cm in range(0, int(mat_length_cm) + 1, 10):
        y = out.shape[0] - 1 - int(round(cm * px_per_cm))
        y = max(0, min(out.shape[0] - 1, y))
        L = 10 if cm % 30 == 0 else 5
        cv2.line(out, (0, y), (L, y), (255, 255, 255), 1)
        if cm % 30 == 0 and 0 < cm < mat_length_cm:
            cv2.putText(out, str(cm), (12, min(out.shape[0] - 3, y + 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (255, 255, 255), 1, cv2.LINE_AA)
    return out


def session_vmax(frames, floor=200.0):
    """One colour scale for the whole walk, so brightness is comparable between frames."""
    v = float(np.percentile(frames, 99.99)) if frames.size else 0.0
    return max(float(floor), v)


def write_walk_video(frames, path, fps, vmax, px_per_cm=PX_PER_CM, mat_width_cm=45.0, mat_length_cm=135.0,
                     progress=None):
    """Heatmap video of the whole walk (no analysis overlay; true proportions, fixed colour scale)."""
    from core import parallel
    T = len(frames)
    h = int(round(mat_length_cm * px_per_cm))
    w = int(round(mat_width_cm * px_per_cm))
    fps = float(min(60.0, max(5.0, fps)))
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")
    try:
        items = ((frames[k], vmax, px_per_cm, mat_width_cm, mat_length_cm) for k in range(T))
        for k, img in enumerate(parallel.imap_ordered(_render_job, list(items), min_parallel=24)):
            writer.write(img)
            if progress is not None:
                progress(k + 1, T)
    finally:
        writer.release()
    return path
