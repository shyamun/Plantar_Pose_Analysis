"""Joint angles and posture / movement parameters from skeletons, cleaning of the per-frame curves, quality
figures and the CSV / Excel export.

Picture coordinates: x to the right, y DOWN. OpenPose names the joints by the person's own sides (RKnee is the
right knee whichever way the person faces), so every sign below is anatomical, not "left / right of the picture".

Views
    front   the camera faces the person: sideways (frontal-plane) parameters
    side    the camera looks from the side: forward / backward (sagittal-plane) parameters
    both    one camera of unknown direction (sessions recorded before 1.2, files opened from elsewhere): all of them

Parameters (PARAMS; every one of them goes into <clip>_angles.csv, the per-frame table)
    knee        right / left knee angle: hip-knee-ankle, 180 = straight leg (unchanged)
    ankle       front: ankle turn - the foot (ankle -> middle of the big and small toe) against the shin line;
                       0 = in line, + = toe turned outward (away from the body's middle), - = inward
                side:  ankle up / down - shin (knee -> ankle) against the foot (heel -> toes) minus 90;
                       0 = right angle, + = toes up (dorsiflexion), - = toes down (plantarflexion)
                both:  knee-ankle-big toe inside angle as in 1.0 / 1.1 is kept as right_ankle_raw (CSV only)
    trunk       front: sideways lean of the hip -> neck line, + toward the person's right
                side:  forward lean, + forward
                (trunk_lean / trunk_lean_signed of 1.1 stay in the CSV)
    knee_align  front: 180 - knee angle, + = knee outward of the hip-ankle line (bow-leg), - = inward (knock-knee)
    tilt        front: pelvis (hips) and shoulders against the horizontal, + = the right side higher
    head        front: head tilt (eyes, else ears), + = right side higher
                side:  head forward - neck -> ear line against the vertical, + = ear ahead (also in cm)
    plumb       side:  how far ear, shoulder, hip and knee are ahead (+) of the vertical through the ankle, cm
    thigh       side:  hip -> knee against straight down, + = knee forward (hip flexion)
    sway        hip (mid-hip) and neck sideways (front, + toward the right) or forward / back (side, + forward):
                position against the clip's median, cm; smoothed over 0.4 s.  Summary: range, RMS, path length,
                mean speed. Eyes closed / eyes open ratio per camera folder (write_folder_summary)
    marching    knee and foot lift above the standing level (cm); a step = the foot up for >= 0.15 s.
                Summary: steps (right, left, all), cadence (steps / min), mean peak knee / foot lift per leg,
                knee-lift symmetry 100 * (R - L) / mean(R, L), side view: mean peak thigh angle
    gait        side, walking: heel and toe position ahead of the hip along the walking direction (cm). Heel strike
                = heel furthest ahead, toe off = toe furthest behind (Zeni et al. 2008, the usual video method).
                Summary: heel strikes, cadence, stride / stance / swing time per foot, stance %, step time

Distances in cm need the patient's height (session details): neck (= shoulder height, 0.818 H) to ankle
(0.039 H) is 0.779 x height (Drillis & Contini). Without a height the cm columns stay empty.
"""
import csv
import os
import warnings

import numpy as np

NECK_TO_ANKLE = 0.779        # of body height: shoulder height 0.818 H - ankle height 0.039 H
ANGLE_WIN_S = 0.12           # smoothing window of angles and lifts
SWAY_WIN_S = 0.4             # smoothing window of sway
FRONT, SIDE, BOTH_VIEWS = ("front",), ("side",), ("front", "side")


class Param:
    """One per-frame parameter: CSV column(s), tile, curve."""

    def __init__(self, key, label, title, unit, views, group, meaning, tile=True, pos="", neg="", tests=None,
                 smooth=ANGLE_WIN_S):
        self.key, self.label, self.title, self.unit = key, label, title, unit
        self.views, self.group, self.meaning = tuple(views), group, meaning
        self.tile, self.pos, self.neg, self.tests, self.smooth = tile, pos, neg, tests, smooth

    @property
    def column(self):
        return self.key + "_deg" if self.unit == "deg" else self.key

    @property
    def smooth_column(self):
        return self.key + "_smooth"

    def fits(self, view):
        return view == "both" or view in self.views


PARAMS = [
    Param("right_knee", "Right knee angle", "Right knee", "deg", BOTH_VIEWS, "knee",
          "hip-knee-ankle inside angle, 180 = straight leg"),
    Param("left_knee", "Left knee angle", "Left knee", "deg", BOTH_VIEWS, "knee",
          "hip-knee-ankle inside angle, 180 = straight leg"),
    Param("right_ankle_turn", "Right ankle turn", "Right ankle", "deg", FRONT, "ankle",
          "front view: foot against the shin line, 0 = in line, + = toe outward, - = toe inward", pos="out", neg="in"),
    Param("left_ankle_turn", "Left ankle turn", "Left ankle", "deg", FRONT, "ankle",
          "front view: foot against the shin line, 0 = in line, + = toe outward, - = toe inward", pos="out", neg="in"),
    Param("right_ankle_flex", "Right ankle up / down", "Right ankle", "deg", SIDE, "ankle",
          "side view: shin against foot (heel-toes) minus 90, 0 = right angle, + = toes up, - = toes down",
          pos="up", neg="down"),
    Param("left_ankle_flex", "Left ankle up / down", "Left ankle", "deg", SIDE, "ankle",
          "side view: shin against foot (heel-toes) minus 90, 0 = right angle, + = toes up, - = toes down",
          pos="up", neg="down"),
    Param("right_ankle_raw", "Right ankle angle (knee-ankle-big toe)", "Right ankle (raw)", "deg", BOTH_VIEWS, "ankle",
          "knee-ankle-big toe inside angle - the ankle angle of version 1.0 / 1.1", tile=False),
    Param("left_ankle_raw", "Left ankle angle (knee-ankle-big toe)", "Left ankle (raw)", "deg", BOTH_VIEWS, "ankle",
          "knee-ankle-big toe inside angle - the ankle angle of version 1.0 / 1.1", tile=False),
    Param("trunk_side", "Trunk lean sideways", "Trunk lean", "deg", FRONT, "trunk",
          "front view: hip-to-neck line against the vertical, + = toward the person's right, - = left",
          pos="R", neg="L"),
    Param("trunk_forward", "Trunk lean forward", "Trunk lean", "deg", SIDE, "trunk",
          "side view: hip-to-neck line against the vertical, + = forward, - = backward", pos="fwd", neg="back"),
    Param("trunk_lean", "Trunk lean", "Trunk lean", "deg", BOTH_VIEWS, "trunk",
          "hip-to-neck line against the vertical, size only (version 1.1)", tile=False),
    Param("trunk_lean_signed", "Trunk lean (signed)", "Trunk lean", "deg", BOTH_VIEWS, "trunk",
          "hip-to-neck line against the vertical, + = toward the right of the PICTURE (version 1.1)", tile=False),
    Param("right_knee_align", "Right knee alignment", "R knee alignment", "deg", FRONT, "knee_align",
          "front view: 180 - knee angle, + = knee outward (bow-leg), - = knee inward (knock-knee)", pos="out", neg="in"),
    Param("left_knee_align", "Left knee alignment", "L knee alignment", "deg", FRONT, "knee_align",
          "front view: 180 - knee angle, + = knee outward (bow-leg), - = knee inward (knock-knee)", pos="out", neg="in"),
    Param("pelvic_tilt", "Pelvic tilt", "Pelvic tilt", "deg", FRONT, "tilt",
          "front view: hip line against the horizontal, + = right hip higher, - = left hip higher",
          pos="R up", neg="L up"),
    Param("shoulder_tilt", "Shoulder tilt", "Shoulder tilt", "deg", FRONT, "tilt",
          "front view: shoulder line against the horizontal, + = right shoulder higher, - = left higher",
          pos="R up", neg="L up"),
    Param("head_tilt", "Head tilt", "Head tilt", "deg", FRONT, "head",
          "front view: eye line (else ear line) against the horizontal, + = right side higher", pos="R up", neg="L up"),
    Param("head_forward", "Head forward", "Head forward", "deg", SIDE, "head",
          "side view: neck-to-ear line against the vertical, + = ear ahead of the neck (head forward)",
          pos="fwd", neg="back"),
    Param("head_forward_cm", "Head forward distance", "Head forward", "cm", SIDE, "head",
          "side view: how far the ear is ahead (+) of the neck point", tile=False),
    Param("plumb_ear_cm", "Ear ahead of the ankle", "Plumb line · ear", "cm", SIDE, "plumb",
          "side view: ear ahead (+) / behind (-) the vertical through the ankle"),
    Param("plumb_shoulder_cm", "Shoulder ahead of the ankle", "Plumb line", "cm", SIDE, "plumb",
          "side view: shoulder ahead (+) / behind (-) the vertical through the ankle", tile=False),
    Param("plumb_hip_cm", "Hip ahead of the ankle", "Plumb line", "cm", SIDE, "plumb",
          "side view: hip ahead (+) / behind (-) the vertical through the ankle", tile=False),
    Param("plumb_knee_cm", "Knee ahead of the ankle", "Plumb line", "cm", SIDE, "plumb",
          "side view: knee ahead (+) / behind (-) the vertical through the ankle", tile=False),
    Param("right_thigh", "Right thigh angle", "Right thigh", "deg", SIDE, "thigh",
          "side view: hip-to-knee line against straight down, + = knee forward (hip flexion)", pos="fwd", neg="back"),
    Param("left_thigh", "Left thigh angle", "Left thigh", "deg", SIDE, "thigh",
          "side view: hip-to-knee line against straight down, + = knee forward (hip flexion)", pos="fwd", neg="back"),
    Param("sway_hip_cm", "Hip sway", "Sway · hip", "cm", BOTH_VIEWS, "sway",
          "mid-hip against its median position; front: + toward the person's right, side: + forward "
          "(both: + toward the picture's right); smoothed over 0.4 s", smooth=SWAY_WIN_S),
    Param("sway_neck_cm", "Neck sway", "Sway · neck", "cm", BOTH_VIEWS, "sway",
          "neck point against its median position; front: + toward the person's right, side: + forward "
          "(both: + toward the picture's right); smoothed over 0.4 s", smooth=SWAY_WIN_S),
    Param("right_knee_lift_cm", "Right knee lift", "R knee lift", "cm", BOTH_VIEWS, "marching",
          "right knee above its standing height", tile=False),
    Param("left_knee_lift_cm", "Left knee lift", "L knee lift", "cm", BOTH_VIEWS, "marching",
          "left knee above its standing height", tile=False),
    Param("right_foot_lift_cm", "Right foot lift", "R foot lift", "cm", BOTH_VIEWS, "marching",
          "right ankle above its standing height", tile=False),
    Param("left_foot_lift_cm", "Left foot lift", "L foot lift", "cm", BOTH_VIEWS, "marching",
          "left ankle above its standing height", tile=False),
    Param("right_foot_up", "Right foot up", "R foot up", "flag", BOTH_VIEWS, "marching",
          "1 while the right foot is lifted (a marching step), else 0", tile=False),
    Param("left_foot_up", "Left foot up", "L foot up", "flag", BOTH_VIEWS, "marching",
          "1 while the left foot is lifted (a marching step), else 0", tile=False),
    Param("right_heel_cm", "Right heel ahead of the hip", "R heel", "cm", SIDE, "gait",
          "side view, walking: right heel ahead (+) of the mid-hip along the walking direction", tile=False),
    Param("left_heel_cm", "Left heel ahead of the hip", "L heel", "cm", SIDE, "gait",
          "side view, walking: left heel ahead (+) of the mid-hip along the walking direction", tile=False),
    Param("right_toe_cm", "Right toes ahead of the hip", "R toes", "cm", SIDE, "gait",
          "side view, walking: right toes ahead (+) of the mid-hip along the walking direction", tile=False),
    Param("left_toe_cm", "Left toes ahead of the hip", "L toes", "cm", SIDE, "gait",
          "side view, walking: left toes ahead (+) of the mid-hip along the walking direction", tile=False),
    Param("right_heel_strike", "Right heel strike", "R heel strike", "flag", SIDE, "gait",
          "1 at a right heel strike, else 0", tile=False),
    Param("left_heel_strike", "Left heel strike", "L heel strike", "flag", SIDE, "gait",
          "1 at a left heel strike, else 0", tile=False),
    Param("right_toe_off", "Right toe off", "R toe off", "flag", SIDE, "gait", "1 at a right toe off, else 0",
          tile=False),
    Param("left_toe_off", "Left toe off", "L toe off", "flag", SIDE, "gait", "1 at a left toe off, else 0", tile=False),
]
BY_KEY = {p.key: p for p in PARAMS}

# groups of parameters that can be shown or hidden in Pose Analysis (Settings -> Cameras & Pose); the CSV files
# always have all of them
GROUPS = [
    # key,          title,                                         views,       default
    ("knee", "Knee angle", BOTH_VIEWS, True),
    ("ankle", "Ankle angle (front: out + / in −, side: up + / down −)", BOTH_VIEWS, True),
    ("trunk", "Trunk lean (front: sideways, side: forward)", BOTH_VIEWS, True),
    ("sway", "Body sway (hip and neck) with eyes closed / open ratio", BOTH_VIEWS, True),
    ("tilt", "Pelvis and shoulder tilt", FRONT, True),
    ("head", "Head (front: tilt, side: forward position)", BOTH_VIEWS, True),
    ("plumb", "Plumb line (ear, shoulder, hip, knee vs ankle)", SIDE, True),
    ("thigh", "Thigh (hip) angle", SIDE, True),
    ("marching", "Spot Marching: steps, cadence, knee lift", BOTH_VIEWS, True),
    ("gait", "Walking: heel strike, toe off, stance, swing", SIDE, True),
    ("knee_align", "Knee alignment (knock-knee − / bow-leg +)", FRONT, False),
]
GROUP_KEYS = [g[0] for g in GROUPS]

# the 1.1 names, kept for the few places that still ask for them
ANGLE_KEYS = ["right_knee", "left_knee", "right_ankle_raw", "left_ankle_raw", "trunk_lean", "trunk_lean_signed"]
ANGLE_LABELS = {k: BY_KEY[k].label for k in ANGLE_KEYS}


def keys_for(view):
    """The parameters of a clip seen from `view`, in table order."""
    return [p.key for p in PARAMS if p.fits(view)]


# =====================================================================================================
# geometry helpers (arrays of shape (..., 2), NaN = joint not seen)
# =====================================================================================================
def _angle_at(a, b, c):
    """Angle at b (degrees) between b->a and b->c, for arrays of shape (..., 2)."""
    u, v = a - b, c - b
    nu, nv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(u * v, axis=-1) / (nu * nv)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _between(u, v):
    """Unsigned angle (0..180 degrees) between direction vectors u and v."""
    nu, nv = np.linalg.norm(u, axis=-1), np.linalg.norm(v, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.sum(u * v, axis=-1) / (nu * nv)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def _perp_x(d, ref):
    """x part of d perpendicular to the direction ref (which side of the ref line d points to)."""
    n = np.linalg.norm(ref, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = ref / n
    along = np.sum(d * u, axis=-1, keepdims=True)
    return (d - along * u)[..., 0]


def _pt(xy, idx):
    if idx is None:
        return np.full(xy.shape[:-2] + (2,), np.nan)
    return xy[..., idx, :]


def _mid(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN slices are expected
        return np.nanmean(np.stack([a, b]), axis=0)


def _either(a, b):
    """a where it is known, else b."""
    return np.where(np.isnan(a), b, a)


def _tilt(right, left):
    """Line from the right point to the left point against the horizontal: + = right side higher."""
    dx = np.abs(left[..., 0] - right[..., 0])
    dy = left[..., 1] - right[..., 1]                       # y grows downward: a higher right point has smaller y
    with np.errstate(invalid="ignore"):
        return np.degrees(np.arctan2(dy, dx))


def _median(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return float(np.median(a)) if a.size else float("nan")


def _sign(a):
    m = _median(a)
    return 0.0 if not np.isfinite(m) or m == 0 else float(np.sign(m))


# =====================================================================================================
# the 1.1 angles (still used for the 1.1 CSV columns)
# =====================================================================================================
def angles_from_xy(xy, spec):
    """xy: (..., n_joints, 2) with NaN for missing joints. Returns dict of angle arrays (the 1.1 set).

    Knee angle: hip-knee-ankle, 180 = straight leg (the report's convention).
    Ankle angle (raw): knee-ankle-big toe (BODY_25 only), about 100-120 when standing.
    Trunk lean: angle between the hip-to-neck line and the vertical.
    The signed version is positive when the trunk tips toward the right of the picture.
    """
    xy = np.asarray(xy, dtype=np.float64)
    j = spec["joints"]
    out = {
        "right_knee": _angle_at(_pt(xy, j["rhip"]), _pt(xy, j["rknee"]), _pt(xy, j["rank"])),
        "left_knee": _angle_at(_pt(xy, j["lhip"]), _pt(xy, j["lknee"]), _pt(xy, j["lank"])),
        "right_ankle_raw": _angle_at(_pt(xy, j["rknee"]), _pt(xy, j["rank"]), _pt(xy, j["rtoe"])),
        "left_ankle_raw": _angle_at(_pt(xy, j["lknee"]), _pt(xy, j["lank"]), _pt(xy, j["ltoe"])),
    }
    out["right_ankle"], out["left_ankle"] = out["right_ankle_raw"], out["left_ankle_raw"]
    hip, top = _hip(xy, j), _neck(xy, j)
    v = top - hip
    with np.errstate(invalid="ignore"):
        signed = np.degrees(np.arctan2(v[..., 0], -v[..., 1]))   # image y grows downward
    out["trunk_lean_signed"] = signed
    out["trunk_lean"] = np.abs(signed)
    return out


def _hip(xy, j):
    hip = _pt(xy, j.get("midhip"))
    return _either(hip, _mid(_pt(xy, j["rhip"]), _pt(xy, j["lhip"])))


def _neck(xy, j):
    return _either(_pt(xy, j["neck"]), _mid(_pt(xy, j["rsh"]), _pt(xy, j["lsh"])))


def _toes(xy, j, side):
    """Middle of the big and small toe (the foot's long axis), the big toe alone when the small one is missing."""
    big, small = _pt(xy, j.get(side + "toe")), _pt(xy, j.get(side + "small"))
    return _either(_mid(big, small), big)


# =====================================================================================================
# per-clip context: which way the person faces, the pixel scale
# =====================================================================================================
def clip_context(xy, spec, fps, height_cm=None):
    """lat   +1 when the person's right side is on the picture's right, -1 when on its left (facing the camera)
    fwd     +1 when the person faces the picture's right (side view), -1 when its left
    walk    +1 / -1 when the hip moves right / left by more than half the body during the clip, else 0
    body_px neck-to-ankle height in pixels (median), px_per_cm from the patient's height (NaN without one)"""
    j = spec["joints"]
    P = lambda name: _pt(xy, j.get(name))
    lat = (_sign(P("rhip")[:, 0] - P("lhip")[:, 0]) or _sign(P("rsh")[:, 0] - P("lsh")[:, 0])
           or _sign(P("rank")[:, 0] - P("lank")[:, 0]) or -1.0)
    foot = np.concatenate([_toes(xy, j, "r")[:, 0] - P("rheel")[:, 0], _toes(xy, j, "l")[:, 0] - P("lheel")[:, 0]])
    ears = _mid(P("rear"), P("lear"))
    fwd = _sign(foot) or _sign(P("nose")[:, 0] - ears[:, 0]) or 1.0
    neck = _neck(xy, j)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        low = np.nanmax(np.stack([P("rank")[:, 1], P("lank")[:, 1]]), axis=0)
    span = low - neck[:, 1]
    body = _median(span[span > 0])
    px_per_cm = float("nan")
    try:
        h = float(height_cm) if height_cm is not None else float("nan")
    except (TypeError, ValueError):
        h = float("nan")
    if np.isfinite(h) and 50.0 <= h <= 250.0 and np.isfinite(body) and body > 0:
        px_per_cm = body / (NECK_TO_ANKLE * h)
    else:
        h = float("nan")
    walk = 0.0
    hx = _hip(xy, j)[:, 0]
    good = np.isfinite(hx)
    if good.sum() >= 2 and np.isfinite(body):
        first, last = hx[good][: max(1, int(fps * 0.3))].mean(), hx[good][-max(1, int(fps * 0.3)):].mean()
        if abs(last - first) > 0.5 * body:
            walk = float(np.sign(last - first))
    return {"lat": float(lat), "fwd": float(fwd), "walk": walk, "body_px": body, "px_per_cm": px_per_cm,
            "height_cm": h}


# =====================================================================================================
# per-frame parameters
# =====================================================================================================
def parameters_from_xy(xy, spec, ctx, view="both"):
    """Raw (unsmoothed) per-frame values of every parameter that fits `view` (flags and gait come later)."""
    xy = np.asarray(xy, dtype=np.float64)
    j = spec["joints"]
    P = lambda name: _pt(xy, j.get(name))
    lat, fwd, scale = ctx["lat"], ctx["fwd"], ctx["px_per_cm"]
    out = angles_from_xy(xy, spec)
    want = set(keys_for(view))
    hip, neck = _hip(xy, j), _neck(xy, j)
    for side, lx in (("right", lat), ("left", -lat)):          # lx: x direction of this side's outside
        s = side[0]
        H, K, A = P(s + "hip"), P(s + "knee"), P(s + "ank")
        tip, heel = _toes(xy, j, s), P(s + "heel")
        if side + "_ankle_turn" in want:
            d1, d2 = A - K, tip - A
            out[side + "_ankle_turn"] = np.sign(_perp_x(d2, d1) * lx) * _between(d1, d2)
        if side + "_ankle_flex" in want:
            out[side + "_ankle_flex"] = 90.0 - _between(K - A, tip - heel)
        if side + "_knee_align" in want:
            out[side + "_knee_align"] = np.sign(_perp_x(K - H, A - H) * lx) * _between(K - H, A - K)
        if side + "_thigh" in want:
            v = K - H
            with np.errstate(invalid="ignore"):
                out[side + "_thigh"] = np.degrees(np.arctan2(v[..., 0] * fwd, v[..., 1]))
    if "trunk_side" in want:
        out["trunk_side"] = out["trunk_lean_signed"] * lat
    if "trunk_forward" in want:
        out["trunk_forward"] = out["trunk_lean_signed"] * fwd
    if "pelvic_tilt" in want:
        out["pelvic_tilt"] = _tilt(P("rhip"), P("lhip"))
    if "shoulder_tilt" in want:
        out["shoulder_tilt"] = _tilt(P("rsh"), P("lsh"))
    if "head_tilt" in want:
        out["head_tilt"] = _either(_tilt(P("reye"), P("leye")), _tilt(P("rear"), P("lear")))
    ears = _mid(P("rear"), P("lear"))
    if "head_forward" in want:
        v = ears - neck
        with np.errstate(invalid="ignore"):
            out["head_forward"] = np.degrees(np.arctan2(v[..., 0] * fwd, -v[..., 1]))
        out["head_forward_cm"] = v[..., 0] * fwd / scale
    if "plumb_ear_cm" in want:
        ankle_x = _mid(P("rank"), P("lank"))[..., 0]
        for key, point in (("plumb_ear_cm", ears), ("plumb_shoulder_cm", _mid(P("rsh"), P("lsh"))),
                           ("plumb_hip_cm", hip), ("plumb_knee_cm", _mid(P("rknee"), P("lknee")))):
            out[key] = (point[..., 0] - ankle_x) * fwd / scale
    if "sway_hip_cm" in want:
        axis = lat if view == "front" else fwd if view == "side" else 1.0
        for key, point in (("sway_hip_cm", hip), ("sway_neck_cm", neck)):
            x = point[..., 0]
            out[key] = (x - _median(x)) * axis / scale
    for side in ("right", "left"):                              # lift above the standing level (y is down)
        s = side[0]
        for part, name in (("knee", s + "knee"), ("foot", s + "ank")):
            y = P(name)[..., 1]
            base = np.nanpercentile(y, 85) if np.isfinite(y).any() else np.nan
            out[f"{side}_{part}_lift_px"] = base - y
            out[f"{side}_{part}_lift_cm"] = (base - y) / scale
    return out


def _fill_gaps(y, max_gap):
    """Linear interpolation across runs of NaN no longer than max_gap samples."""
    y = y.copy()
    good = np.isfinite(y)
    if good.sum() < 2:
        return y
    idx = np.arange(len(y))
    filled = np.interp(idx, idx[good], y[good])
    bad = ~good
    start = None
    for i in range(len(y) + 1):
        if i < len(y) and bad[i]:
            if start is None:
                start = i
        elif start is not None:
            inside = start > 0 and i < len(y)               # never extrapolate at the ends
            if inside and (i - start) <= max_gap:
                y[start:i] = filled[start:i]
            start = None
    return y


def _smooth(y, win):
    """Centred moving average that ignores NaN and keeps NaN where data is missing."""
    if win < 2:
        return y.copy()
    win |= 1
    good = np.isfinite(y)
    k = np.ones(win)
    num = np.convolve(np.where(good, y, 0.0), k, mode="same")
    den = np.convolve(good.astype(float), k, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~good] = np.nan
    return out


def _window(seconds, fps):
    return max(int(round(seconds * float(fps))), 1)


# =====================================================================================================
# events: marching steps, walking heel strikes / toe offs
# =====================================================================================================
def _runs(mask):
    """[(start, end)] of the True runs of a boolean array (end exclusive)."""
    runs, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            runs.append((start, i))
            start = None
    return runs


def _marching(series, ctx, fps):
    """Steps from the foot lift: the foot is up while its lift is above a threshold for at least 0.15 s."""
    n = len(series["time"])
    body = ctx["body_px"]
    scale = ctx["px_per_cm"]
    win = _window(ANGLE_WIN_S, fps)
    stats = {}
    starts = []
    for side in ("right", "left"):
        foot = _smooth(series.pop(f"{side}_foot_lift_px"), win)
        knee = _smooth(series.pop(f"{side}_knee_lift_px"), win)
        flag = np.zeros(n)
        peaks_knee, peaks_foot, peaks_thigh = [], [], []
        if np.isfinite(foot).sum() >= 3 and np.isfinite(body):
            hi = np.nanpercentile(foot, 98)
            thr = max(0.03 * body, 0.3 * hi)
            up = np.nan_to_num(foot, nan=-1e9) > thr
            min_len = max(2, int(round(0.15 * fps)))
            merged = []
            for a, b in _runs(up):                            # gaps shorter than 0.1 s are jitter
                if merged and a - merged[-1][1] <= max(1, int(round(0.1 * fps))):
                    merged[-1] = (merged[-1][0], b)
                else:
                    merged.append((a, b))
            for a, b in merged:
                if b - a < min_len:
                    continue
                flag[a:b] = 1
                starts.append(a / float(fps))
                peaks_foot.append(np.nanmax(foot[a:b]))
                if np.isfinite(knee[a:b]).any():
                    peaks_knee.append(np.nanmax(knee[a:b]))
                th = series.get(side + "_thigh_smooth")
                if th is not None and np.isfinite(th[a:b]).any():
                    peaks_thigh.append(np.nanmax(th[a:b]))
        series[side + "_foot_up"] = flag
        stats[side] = {"steps": int(len(peaks_foot)),
                       "knee_cm": float(np.mean(peaks_knee)) / scale if peaks_knee else float("nan"),
                       "foot_cm": float(np.mean(peaks_foot)) / scale if peaks_foot else float("nan"),
                       "thigh_deg": float(np.mean(peaks_thigh)) if peaks_thigh else float("nan")}
    starts.sort()
    total = stats["right"]["steps"] + stats["left"]["steps"]
    cadence = 60.0 * (len(starts) - 1) / (starts[-1] - starts[0]) if len(starts) >= 2 and starts[-1] > starts[0] \
        else float("nan")
    r, l = stats["right"]["knee_cm"], stats["left"]["knee_cm"]
    sym = 100.0 * (r - l) / ((r + l) / 2.0) if np.isfinite(r) and np.isfinite(l) and (r + l) > 0 else float("nan")
    return {"steps_right": stats["right"]["steps"], "steps_left": stats["left"]["steps"], "steps_total": total,
            "cadence_steps_min": cadence, "knee_lift_right_cm": r, "knee_lift_left_cm": l,
            "knee_lift_symmetry_pct": sym, "foot_lift_right_cm": stats["right"]["foot_cm"],
            "foot_lift_left_cm": stats["left"]["foot_cm"], "thigh_peak_right_deg": stats["right"]["thigh_deg"],
            "thigh_peak_left_deg": stats["left"]["thigh_deg"]}


def _peaks(y, fps):
    """Indices of the clear maxima of y (NaN-tolerant), at least 0.35 s apart."""
    good = np.isfinite(y)
    if good.sum() < 5:
        return np.array([], dtype=int)
    idx = np.arange(len(y))
    filled = np.interp(idx, idx[good], y[good])
    span = float(np.nanmax(y) - np.nanmin(y))
    if span <= 0:
        return np.array([], dtype=int)
    try:
        from scipy.signal import find_peaks
        found, _ = find_peaks(filled, distance=max(1, int(round(0.35 * fps))), prominence=0.15 * span)
    except ImportError:                                       # scipy is in requirements.txt; this is a fallback
        found = [i for i in range(1, len(filled) - 1) if filled[i] >= filled[i - 1] and filled[i] > filled[i + 1]
                 and filled[i] - min(filled[max(0, i - 3):i + 4]) > 0.15 * span]
    return np.array([i for i in found if good[i]], dtype=int)


def _gait(xy, spec, series, ctx, fps):
    """Heel strike = the heel furthest ahead of the hip, toe off = the toes furthest behind (Zeni et al. 2008)."""
    j = spec["joints"]
    n = len(series["time"])
    direction = ctx["walk"]
    scale = ctx["px_per_cm"]
    out = {}
    hip_x = _hip(xy, j)[:, 0]
    win = _window(ANGLE_WIN_S, fps)
    events = {}
    for side in ("right", "left"):
        s = side[0]
        heel = (_pt(xy, j.get(s + "heel"))[:, 0] - hip_x) * (direction or 1.0)
        toe = (_toes(xy, j, s)[:, 0] - hip_x) * (direction or 1.0)
        heel_s, toe_s = _smooth(heel, win), _smooth(toe, win)
        series[side + "_heel_cm"] = heel / scale
        series[side + "_heel_cm_smooth"] = heel_s / scale
        series[side + "_toe_cm"] = toe / scale
        series[side + "_toe_cm_smooth"] = toe_s / scale
        hs = _peaks(heel_s, fps) if direction else np.array([], dtype=int)
        to = _peaks(-toe_s, fps) if direction else np.array([], dtype=int)
        for key, idx in ((side + "_heel_strike", hs), (side + "_toe_off", to)):
            flag = np.zeros(n)
            flag[idx] = 1
            series[key] = flag
        events[side] = (hs, to)
    t = series["time"]
    allhs = sorted([(t[i], "right") for i in events["right"][0]] + [(t[i], "left") for i in events["left"][0]])
    out["walking"] = int(direction)
    for side in ("right", "left"):
        hs, to = events[side]
        stride = np.diff(t[hs]) if len(hs) >= 2 else np.array([])
        stance, swing = [], []
        for k, h in enumerate(hs):
            nxt = hs[k + 1] if k + 1 < len(hs) else None
            after = [o for o in to if o > h and (nxt is None or o < nxt)]
            if after:
                stance.append(t[after[0]] - t[h])
                if nxt is not None:
                    swing.append(t[nxt] - t[after[0]])
        out[f"heel_strikes_{side}"] = int(len(hs))
        out[f"toe_offs_{side}"] = int(len(to))
        out[f"stride_time_{side}_s"] = float(np.mean(stride)) if stride.size else float("nan")
        out[f"stance_time_{side}_s"] = float(np.mean(stance)) if stance else float("nan")
        out[f"swing_time_{side}_s"] = float(np.mean(swing)) if swing else float("nan")
        st, sw = out[f"stance_time_{side}_s"], out[f"swing_time_{side}_s"]
        out[f"stance_pct_{side}"] = 100.0 * st / (st + sw) if np.isfinite(st) and np.isfinite(sw) and st + sw > 0 \
            else float("nan")
    steps = [b[0] - a[0] for a, b in zip(allhs, allhs[1:]) if a[1] != b[1]]
    out["step_time_s"] = float(np.mean(steps)) if steps else float("nan")
    out["cadence_steps_min"] = 60.0 * (len(allhs) - 1) / (allhs[-1][0] - allhs[0][0]) \
        if len(allhs) >= 2 and allhs[-1][0] > allhs[0][0] else float("nan")
    return out


def _sway(series, fps):
    out = {}
    for name, key in (("hip", "sway_hip_cm"), ("neck", "sway_neck_cm")):
        y = series.get(key + "_smooth")
        if y is None:
            continue
        good = y[np.isfinite(y)]
        if good.size < 2:
            for stat in ("range_cm", "rms_cm", "path_cm", "speed_cm_s"):
                out[f"{name}_{stat}"] = float("nan")
            continue
        path = float(np.nansum(np.abs(np.diff(y))))
        idx = np.nonzero(np.isfinite(y))[0]
        seconds = (idx[-1] - idx[0]) / float(fps) if len(idx) >= 2 else 0.0
        out[f"{name}_range_cm"] = float(good.max() - good.min())
        out[f"{name}_rms_cm"] = float(np.sqrt(np.mean((good - good.mean()) ** 2)))
        out[f"{name}_path_cm"] = path
        out[f"{name}_speed_cm_s"] = path / seconds if seconds > 0 else float("nan")
    return out


# =====================================================================================================
# the whole clip
# =====================================================================================================
def compute_series(kps, fps, spec, conf_th=0.1, step=1, view="both", height_cm=None):
    """kps: (N, n_joints, 3). Returns per-frame raw and smoothed parameters plus cleaned joints and the clip's
    summary values (series["stats"]: sway, marching, gait)."""
    kps = np.asarray(kps, dtype=np.float64)
    n = len(kps)
    fps = float(fps) if fps else 30.0
    xy = kps[:, :, :2].copy()
    xy[~(kps[:, :, 2] >= conf_th)] = np.nan                  # low confidence or missing
    seen = np.isfinite(xy[:, :, 0])                          # before any gap filling
    max_gap = max(int(round(0.25 * fps)), int(step))
    for j in range(xy.shape[1]):
        for c in range(2):
            xy[:, j, c] = _fill_gaps(xy[:, j, c], max_gap)
    view = view if view in ("front", "side") else "both"
    ctx = clip_context(xy, spec, fps, height_cm)
    raw = parameters_from_xy(xy, spec, ctx, view)
    series = {"time": np.arange(n) / fps, "xy": xy, "fps": fps, "seen": seen, "step": int(step), "view": view,
              "context": ctx, "keys": keys_for(view)}
    for key in series["keys"]:
        p = BY_KEY[key]
        if p.unit == "flag" or p.group == "gait":
            continue
        series[key] = raw[key]
        series[key + "_smooth"] = _smooth(raw[key], _window(p.smooth, fps))
    series["trunk_lean_smooth"] = np.abs(series["trunk_lean_signed_smooth"])
    for side in ("right", "left"):                            # pixel lifts: for the step detection only
        for part in ("knee", "foot"):
            series[f"{side}_{part}_lift_px"] = raw[f"{side}_{part}_lift_px"]
    stats = {"sway": _sway(series, fps), "marching": _marching(series, ctx, fps)}
    if view in ("side", "both"):
        stats["gait"] = _gait(xy, spec, series, ctx, fps)
    series["stats"] = stats
    return series


def frame_value(series, key, index):
    """Smoothed value of one parameter at one frame (NaN when missing)."""
    y = series.get(key + "_smooth", series.get(key))
    if y is None or not len(y):
        return float("nan")
    return float(y[int(min(max(index, 0), len(y) - 1))])


def curve_stats(series):
    """{key: (min, max, range, mean, frames)} of the smoothed curves (frames = 0: never seen)."""
    out = {}
    for key in series["keys"]:
        y = series.get(key + "_smooth")
        if y is None:
            y = series.get(key)
        if y is None or BY_KEY[key].unit == "flag":
            continue
        y = y[np.isfinite(y)]
        out[key] = (float(y.min()), float(y.max()), float(y.max() - y.min()), float(y.mean()), int(len(y))) \
            if len(y) else (float("nan"),) * 4 + (0,)
    return out


def summarise(series):
    """Statistics of the smoothed curves: [label, min, max, range, mean, frames]."""
    rows = []
    for key, (mn, mx, rg, mean, frames) in curve_stats(series).items():
        label = BY_KEY[key].label
        if not frames:
            rows.append([label, "", "", "", "", 0])
        else:
            rows.append([label, round(mn, 2), round(mx, 2), round(rg, 2), round(mean, 2), frames])
    return rows


def stat_rows(series):
    """[(section, parameter, value, unit, meaning)] of the clip's summary values (sway, marching, gait)."""
    rows = []
    s = series.get("stats") or {}
    sway = s.get("sway") or {}
    for name in ("hip", "neck"):
        for stat, unit, meaning in (("range_cm", "cm", "largest minus smallest position"),
                                    ("rms_cm", "cm", "root mean square around the mean position"),
                                    ("path_cm", "cm", "total distance moved"),
                                    ("speed_cm_s", "cm/s", "mean speed (path / time)")):
            if f"{name}_{stat}" in sway:
                rows.append(("sway", f"{name}_{stat}", sway[f"{name}_{stat}"], unit, f"{name} sway: {meaning}"))
    m = s.get("marching") or {}
    for key, unit, meaning in (("steps_right", "steps", "right foot lifts of at least 0.15 s"),
                               ("steps_left", "steps", "left foot lifts of at least 0.15 s"),
                               ("steps_total", "steps", "right + left"),
                               ("cadence_steps_min", "steps/min", "steps a minute between the first and last step"),
                               ("knee_lift_right_cm", "cm", "mean highest right knee lift per step"),
                               ("knee_lift_left_cm", "cm", "mean highest left knee lift per step"),
                               ("knee_lift_symmetry_pct", "%", "100 x (right - left) / mean of both"),
                               ("foot_lift_right_cm", "cm", "mean highest right foot lift per step"),
                               ("foot_lift_left_cm", "cm", "mean highest left foot lift per step"),
                               ("thigh_peak_right_deg", "deg", "side view: mean highest right thigh angle per step"),
                               ("thigh_peak_left_deg", "deg", "side view: mean highest left thigh angle per step")):
        if key in m:
            rows.append(("marching", key, m[key], unit, meaning))
    g = s.get("gait")
    if g:
        rows.append(("gait", "walking", {1: "toward the picture's right", -1: "toward the picture's left"}.get(
            g.get("walking"), "not walking across the picture"), "", "walking direction found from the hip"))
        for side in ("right", "left"):
            for key, unit, meaning in ((f"heel_strikes_{side}", "", "heel strikes found"),
                                       (f"toe_offs_{side}", "", "toe offs found"),
                                       (f"stride_time_{side}_s", "s", "heel strike to the next heel strike"),
                                       (f"stance_time_{side}_s", "s", "heel strike to toe off"),
                                       (f"swing_time_{side}_s", "s", "toe off to the next heel strike"),
                                       (f"stance_pct_{side}", "%", "stance / (stance + swing)")):
                rows.append(("gait", key, g.get(key), unit, f"{side}: {meaning}"))
        rows.append(("gait", "step_time_s", g.get("step_time_s"), "s", "one foot's heel strike to the other's"))
        rows.append(("gait", "cadence_steps_min", g.get("cadence_steps_min"), "steps/min",
                     "heel strikes a minute"))
    return rows


def quality(kps, series, spec):
    """How trustworthy this analysis is, without needing a reference system.

    detection      share of analysed frames in which a person was found
    confidence     mean OpenPose confidence of the joints that were found
    joints         per joint: share of analysed frames found, mean confidence
    noise          per parameter: RMS of (raw - smoothed), the frame-to-frame jitter (degrees / cm)
    coverage       per parameter: share of all frames that end up with a value
    segments       thigh and shank length: variation over time in percent. A rigid bone seen
                   from the side at a steady distance should stay near constant.
    """
    kps = np.asarray(kps, dtype=np.float64)
    step = series.get("step", 1)
    seen = series["seen"][::step]
    conf = kps[::step, :, 2]
    n = max(len(seen), 1)
    person = seen.any(axis=1)
    found_conf = conf[seen]
    q = {
        "frames_analysed": int(len(seen)),
        "detection_pct": round(100.0 * person.sum() / n, 1),
        "mean_confidence": round(float(found_conf.mean()), 3) if found_conf.size else 0.0,
        "joints": [], "noise": {}, "coverage": {}, "segments": {},
    }
    for j, name in enumerate(spec["names"]):
        c = conf[seen[:, j], j]
        q["joints"].append([name, round(100.0 * seen[:, j].sum() / n, 1),
                            round(float(c.mean()), 3) if c.size else ""])
    for key in series["keys"]:
        raw, sm = series.get(key), series.get(key + "_smooth")
        if raw is None or sm is None or BY_KEY[key].unit == "flag":
            continue
        # below ~12.5 frames a second the angle window is < 2 frames and nothing is smoothed, so raw - smoothed
        # is zero by construction - the jitter is then "not measured" instead of a false 0.0
        smoothed = _window(BY_KEY[key].smooth, series.get("fps") or 0) >= 2
        d = (raw - sm)[np.isfinite(raw) & np.isfinite(sm)]
        q["noise"][key] = round(float(np.sqrt(np.mean(d ** 2))), 2) if d.size and smoothed else ""
        q["coverage"][key] = round(100.0 * np.isfinite(sm).sum() / max(len(sm), 1), 1)
    xy, jn = series["xy"], spec["joints"]
    for label, a, b in (("Right thigh", "rhip", "rknee"), ("Right shank", "rknee", "rank"),
                        ("Left thigh", "lhip", "lknee"), ("Left shank", "lknee", "lank")):
        length = np.linalg.norm(_pt(xy, jn[a]) - _pt(xy, jn[b]), axis=-1)
        length = length[np.isfinite(length)]
        q["segments"][label] = round(100.0 * float(length.std() / length.mean()), 1) if length.size > 2 and length.mean() > 0 else ""
    return q


def quality_headline(q, view):
    keys = ("right_knee", "left_knee") if view == "Side" else ("trunk_lean_signed",)
    noise = [q["noise"].get(k, "") for k in keys if q["noise"].get(k, "") != ""]
    text = "Person found in %.0f%% of frames, mean confidence %.2f" % (q["detection_pct"], q["mean_confidence"])
    if noise:
        text += ", %s jitter %.1f deg" % ("knee" if view == "Side" else "trunk", max(noise))
    return text


QUALITY_HEAD = ["person", "file", "view", "model", "frames_analysed", "detection_pct", "mean_confidence",
                "right_knee_noise_deg", "left_knee_noise_deg", "right_ankle_noise_deg", "left_ankle_noise_deg",
                "trunk_noise_deg", "right_knee_coverage_pct", "left_knee_coverage_pct", "trunk_coverage_pct",
                "right_thigh_var_pct", "right_shank_var_pct", "left_thigh_var_pct", "left_shank_var_pct",
                "right_knee_min", "right_knee_max", "left_knee_min", "left_knee_max", "trunk_lean_mean", "trunk_lean_max"]


def quality_row(person, name, view, model, q, series):
    stats = {r[0]: r for r in summarise(series)}
    rk, lk, tl = stats["Right knee angle"], stats["Left knee angle"], stats["Trunk lean"]
    noise, cover = q["noise"], q["coverage"]
    return [person, name, view, model, q["frames_analysed"], q["detection_pct"], q["mean_confidence"],
            noise.get("right_knee", ""), noise.get("left_knee", ""), noise.get("right_ankle_raw", ""),
            noise.get("left_ankle_raw", ""), noise.get("trunk_lean_signed", ""), cover.get("right_knee", ""),
            cover.get("left_knee", ""), cover.get("trunk_lean_signed", ""), q["segments"]["Right thigh"],
            q["segments"]["Right shank"], q["segments"]["Left thigh"], q["segments"]["Left shank"],
            rk[1], rk[2], lk[1], lk[2], tl[4], tl[2]]


def write_quality_table(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(QUALITY_HEAD)
        w.writerows(rows)


# =====================================================================================================
# text for the exported skeleton video
# =====================================================================================================
def fmt_value(key, value, signed_words=True):
    """'+8.2° out', '174.6°', '+1.3 cm' (or '--')."""
    if value is None or not np.isfinite(value):
        return "--"
    if abs(value) < 0.05:
        value = 0.0                                        # no "-0.0"
    p = BY_KEY.get(key)
    unit = "°" if p is None or p.unit == "deg" else " " + p.unit
    if p is not None and (p.pos or p.neg):
        word = p.pos if value > 0.05 else p.neg if value < -0.05 else ""
        if not word:
            return "0.0%s" % unit
        return "%+.1f%s%s" % (value, unit, (" " + word) if signed_words else "")
    if p is not None and p.unit == "cm":
        return ("%+.1f%s" % (value, unit)) if value else "0.0" + unit
    return "%.1f%s" % (value, unit)


def frame_lines(series, index, groups=None):
    """The values of one frame for the skeleton video: one line per shown parameter."""
    shown = set(groups) if groups is not None else set(GROUP_KEYS)
    sway = {"front": "Sideways sway", "side": "Fwd-back sway"}.get(series.get("view"), "Sway")
    lines = []
    for key in series.get("keys", []):
        p = BY_KEY[key]
        if not p.tile or p.group not in shown or p.group == "marching":
            continue
        value = frame_value(series, key, index)
        title = p.title.replace("Sway", sway) if p.group == "sway" else p.title
        lines.append("%s: %s" % (title, fmt_value(key, value).replace("°", " deg")))
    m = (series.get("stats") or {}).get("marching") or {}
    if "marching" in shown and m.get("steps_total"):
        lines.append("Steps: %d (R %d, L %d)" % (m["steps_total"], m["steps_right"], m["steps_left"]))
    return lines


# =====================================================================================================
# export
# =====================================================================================================
def _cell(v):
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else round(float(v), 4)
    return v


def frame_table(series):
    """(header, rows) of the per-frame CSV."""
    keys = [k for k in series["keys"] if k in series]
    curves = [k for k in keys if BY_KEY[k].unit != "flag"]
    flags = [k for k in keys if BY_KEY[k].unit == "flag"]
    head = ["frame", "time_s"] + [BY_KEY[k].column for k in curves] + [BY_KEY[k].smooth_column for k in curves]
    head += ["right_knee_flexion", "left_knee_flexion"] + flags
    rows = []
    n = len(series["time"])
    for i in range(n):
        r = [i, round(float(series["time"][i]), 4)]
        r += [_cell(round(float(series[k][i]), 3)) if np.isfinite(series[k][i]) else "" for k in curves]
        r += [_cell(round(float(series[k + "_smooth"][i]), 3)) if np.isfinite(series[k + "_smooth"][i]) else ""
              for k in curves]
        for key in ("right_knee_smooth", "left_knee_smooth"):
            v = float(series[key][i])
            r.append(round(180.0 - v, 2) if np.isfinite(v) else "")
        r += [int(series[k][i]) for k in flags]
        rows.append(r)
    return head, rows


def summary_table(series, q, info):
    """[(section, parameter, statistic, value, unit, meaning)] - every summary value of the clip."""
    ctx = series.get("context") or {}
    rows = []
    for key, value, unit, meaning in (
            ("file", info.get("file", ""), "", "the clip"),
            ("view", series.get("view", ""), "", "front / side / both (one camera, direction unknown)"),
            ("test", info.get("test", ""), "", "the test the clip belongs to"),
            ("phase", info.get("phase", ""), "", "the part of the test (Marching, EyesOpen, ...)"),
            ("frames", len(series["time"]), "", ""),
            ("fps", series.get("fps"), "1/s", "frames a second"),
            ("seconds", len(series["time"]) / float(series.get("fps") or 30.0), "s", "length of the clip"),
            ("model", info.get("model", ""), "", "OpenPose model"),
            ("height_cm", ctx.get("height_cm"), "cm", "patient height used for the cm values (session details)"),
            ("px_per_cm", ctx.get("px_per_cm"), "px/cm", "picture pixels per cm at the person (from the height)"),
            ("person_right_side", {1.0: "picture right", -1.0: "picture left"}.get(ctx.get("lat"), ""), "",
             "where the person's right side is in the picture"),
            ("facing", {1.0: "picture right", -1.0: "picture left"}.get(ctx.get("fwd"), ""), "",
             "side view: the direction the person faces"),
            ("detection_pct", q.get("detection_pct"), "%", "analysed frames with the person found"),
            ("mean_confidence", q.get("mean_confidence"), "0-1", "mean OpenPose confidence of the found joints")):
        rows.append(("clip", key, "value", _cell(value), unit, meaning))
    for key, (mn, mx, rg, mean, frames) in curve_stats(series).items():
        p = BY_KEY[key]
        for stat, value in (("mean", mean), ("min", mn), ("max", mx), ("range", rg)):
            rows.append(("curves", key, stat, _cell(value) if frames else "", p.unit, p.meaning))
        rows.append(("curves", key, "frames", frames, "", "frames with a value"))
        noise = q.get("noise", {}).get(key, "")
        rows.append(("curves", key, "jitter", noise, p.unit, "RMS of raw minus smoothed ('' = not smoothed)"))
    for section, key, value, unit, meaning in stat_rows(series):
        rows.append((section, key, "value", _cell(value), unit, meaning))
    return rows


SUMMARY_HEAD = ["section", "parameter", "statistic", "value", "unit", "meaning"]


def export_data(out_dir, stem, kps, series, spec, view, source, info=None):
    """Write <stem>_angles.csv (every parameter, every frame), <stem>_summary.csv (every summary value) and
    <stem>_gait.xlsx (the same + quality and keypoint sheets). Returns the list of files written."""
    os.makedirs(out_dir, exist_ok=True)
    info = dict(info or {})
    info.setdefault("file", os.path.basename(source))
    info.setdefault("model", spec["name"])
    n = len(kps)
    head, rows = frame_table(series)
    q = quality(kps, series, spec)
    summary = summary_table(series, q, info)
    files = []
    csv_path = os.path.join(out_dir, stem + "_angles.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(head)
        w.writerows(rows)
    files.append(csv_path)
    sum_path = os.path.join(out_dir, stem + "_summary.csv")
    with open(sum_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(SUMMARY_HEAD)
        w.writerows(summary)
    files.append(sum_path)

    try:
        from openpyxl import Workbook
    except ImportError:
        return files
    wb = Workbook(write_only=True)
    ws = wb.create_sheet("Angles")
    ws.append(head)
    for r in rows:
        ws.append(r)

    ws = wb.create_sheet("Summary")
    ws.append(["Source", source])
    ws.append(["Model", spec["name"]])
    ws.append(["Camera view", view])
    ws.append(["Frames", n])
    ws.append(["Frames per second", series["fps"]])
    ws.append([])
    ws.append(SUMMARY_HEAD)
    for r in summary:
        ws.append(list(r))
    ws.append([])
    ws.append(["Parameter", "Column", "Unit", "Meaning"])
    for key in series["keys"]:
        p = BY_KEY[key]
        ws.append([p.label, p.column, p.unit, p.meaning])
    ws.append(["Knee flexion", "right_knee_flexion / left_knee_flexion", "deg", "180 - smoothed knee angle"])
    ws.append([])
    ws.append(["Trust sideways parameters from the front camera and forward / backward ones from the side camera."])

    ws = wb.create_sheet("Quality")
    ws.append(["Frames analysed", q["frames_analysed"]])
    ws.append(["Person found (% of analysed frames)", q["detection_pct"]])
    ws.append(["Mean joint confidence (0 to 1)", q["mean_confidence"]])
    ws.append([])
    ws.append(["Parameter", "Jitter: RMS of raw minus smoothed", "Frames with a value (%)"])
    for key in series["keys"]:
        if key in q["noise"] and key != "trunk_lean":
            ws.append([BY_KEY[key].label, q["noise"][key], q["coverage"][key]])
    ws.append([])
    ws.append(["Segment", "Length variation over the clip (%)"])
    for label, v in q["segments"].items():
        ws.append([label, v])
    ws.append(["Segment length should stay near constant in a side view at a steady distance. In a front view the person grows as they approach, so ignore it there."])
    ws.append([])
    ws.append(["Joint", "Found (% of analysed frames)", "Mean confidence"])
    for r in q["joints"]:
        ws.append(r)

    ws = wb.create_sheet("Keypoints")
    kh = ["frame"]
    for name in spec["names"]:
        kh += [name + "_x", name + "_y", name + "_conf"]
    ws.append(kh)
    for i in range(n):
        r = [i]
        for j in range(spec["n"]):
            r += [_cell(round(float(v), 2)) for v in kps[i, j]]
        ws.append(r)
    xlsx_path = os.path.join(out_dir, stem + "_gait.xlsx")
    wb.save(xlsx_path)
    files.append(xlsx_path)
    return files


# =====================================================================================================
# one table for a whole Camera folder (all clips, eyes closed / eyes open ratio)
# =====================================================================================================
FOLDER_HEAD = ["phase", "view", "file"] + SUMMARY_HEAD
FOLDER_SUMMARY = "pose_summary.csv"


def read_summary(path):
    try:
        with open(path, "r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    except (OSError, ValueError):
        return []


def romberg(summaries):
    """Eyes closed / eyes open ratios of the sway, per view: {view: [(parameter, closed, open, ratio)]}.
    summaries: {(phase, view): rows of read_summary}."""
    out = {}
    views = {v for (_ph, v) in summaries}
    for view in sorted(views):
        eo, ec = summaries.get(("EyesOpen", view)), summaries.get(("EyesClosed", view))
        if not eo or not ec:
            continue
        rows = []
        for param in ("hip_path_cm", "hip_rms_cm", "hip_range_cm", "neck_path_cm", "neck_rms_cm"):
            a = _float_of(ec, param)
            b = _float_of(eo, param)
            ratio = a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else float("nan")
            rows.append((param, a, b, ratio))
        out[view] = rows
    return out


def _float_of(rows, param, section="sway"):
    for r in rows:
        if r.get("section") == section and r.get("parameter") == param:
            try:
                return float(r.get("value"))
            except (TypeError, ValueError):
                return float("nan")
    return float("nan")


def write_folder_summary(out_dir, clips):
    """<out_dir>/pose_summary.csv: every analysed clip's summary rows + the eyes closed / open ratios.
    clips: [(phase, view, file name, path of its _summary.csv)]. Returns the path or None (nothing analysed)."""
    table, by = [], {}
    for phase, view, name, path in clips:
        rows = read_summary(path)
        if not rows:
            continue
        by[(phase, view)] = rows
        for r in rows:
            table.append([phase, view, name] + [r.get(h, "") for h in SUMMARY_HEAD])
    for view, rows in romberg(by).items():
        for param, closed, opened, ratio in rows:
            table.append(["EyesClosed / EyesOpen", view, "", "romberg", param, "ratio", _cell(ratio), "",
                          f"eyes closed {_cell(closed)} / eyes open {_cell(opened)}"])
    path = os.path.join(out_dir, FOLDER_SUMMARY)
    if not table:
        try:
            os.remove(path)
        except OSError:
            pass
        return None
    os.makedirs(out_dir, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(FOLDER_HEAD)
        w.writerows(table)
    os.replace(tmp, path)
    return path
