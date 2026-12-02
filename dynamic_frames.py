"""
dynamic_frames.py (v37) - the static stance, the frame-by-frame values and the pictures of the Dynamic test.

dynamic_gait.py finds the footprints of the walk and the gait parameters. This module adds what Data
Retrieval -> Dynamic shows besides them:

    static stance     the test starts standing still on the mat (like the Spot Marching baseline):
                      both feet are found as the two contact regions (left = the one at smaller x, the mat
                      is not split into halves), and each gets contact area, force, share of the body
                      weight, average / maximum pressure, COP, heel point, foot axis and angle (Spot
                      Marching method), length / width, arch index and its four quadrants
    calibration       ADC -> newtons for the whole test: in the static stance the feet carry the body
                      weight, so  N per ADC count = body weight x g / (sum of the contact cells' ADC).
                      Every frame of the walk uses that factor - a foot's force rises and falls through
                      its stance, the two feet share the load in double support, and a frame where only
                      part of the weight is on the mat (first / last step) is not scaled up to the body
                      weight. Without a static stance (sessions saved before v37) the factor comes from
                      the single-support frames of the walk (their mean total = body weight).
                      The velostat is not linear, so this is a body-weight scaling, not a calibrated
                      pressure (same limitation as every other test).
    frame records     for every frame and each foot on the mat: area, force, average / maximum pressure,
                      COP, maximum-pressure point, area as % of that footprint's largest area; in frames
                      where the foot is flat on the mat - its area is at least VALID_RATIO (95 %) of that
                      footprint's largest - the foot angle measured on that frame: the Spot Marching
                      contours (half of the zone's peak) drawn on the frame's own pressure, in the
                      forefoot / hindfoot zones (toe-end / heel-end 40 %) of the whole footprint.
                      Why 95 % and not the 85 % of Spot Marching: a walking foot is flat for only a few
                      frames; at 85 - 93 % it is landing (heel only, toes not down yet) or pushing off
                      (heel lifting), and the contours then follow the rolling load (heel -> lateral
                      midfoot -> ball -> big toe) instead of the foot's axis - on the demo mat that moved
                      the angle by up to 14 deg, at >= 95 % by at most 3 deg.
                      In double-support frames the distance between the feet: heel point to heel point
                      of the two footprints on the mat (across = step width, along = step length). The
                      footprints' heel points are used because in double support the back foot is already
                      pushing off - its heel is no longer on the mat.
    pictures          heat-map crops (true proportions, toes up) with the COP / COP 4Q / MAX / angle /
                      distance overlays and the walkway diagram of the Info tab - drawn on demand from
                      the raw frames, nothing is re-calculated from pictures

Units: cm, s, N, kPa (g/cm2 = N/cm2 x 101.97, kPa = N/cm2 x 10). Coordinates and angle signs are the
ones documented in dynamic_gait.py (x across, +x = walker's right, y along the walk, toe-out = +).
"""

import json
import math

import numpy as np

try:
    import cv2
except Exception:          # pragma: no cover
    cv2 = None
from scipy import ndimage as ndi

import dynamic_gait as G

G_ACC = 9.80665
KPA_PER_N_CM2 = 10.0
GCM2_PER_N_CM2 = 101.9716
KPA_TO_GCM2 = GCM2_PER_N_CM2 / KPA_PER_N_CM2     # 1 kPa = 10.197 g/cm2
FRAMES_VERSION = 2             # analysis/dynamic_frames.json (1 = 85 % / own-extent zones, before the v37 release)
VALID_RATIO = 0.95             # foot flat: frame area >= 95 % of that footprint's largest (see the notes)
QUADRANTS = (("fore_medial", "Fore medial"), ("fore_lateral", "Fore lateral"),
             ("hind_medial", "Hind medial"), ("hind_lateral", "Hind lateral"))
SIDE_BGR = {"left": G.LEFT_BGR, "right": G.RIGHT_BGR, "unknown": G.UNKNOWN_BGR}
SIDE_HEX = {"left": "#0891b2", "right": "#d97706"}          # plots (readable on white and dark)
WHITE, DARK = (255, 255, 255), (25, 25, 25)
MAGENTA, GREEN = (255, 60, 255), (60, 220, 60)


def _cfg(adc_threshold=50.0, config=None):
    cfg = dict(G.DEFAULT_CONFIG)
    cfg["adc_threshold"] = float(adc_threshold)
    if config:
        cfg.update(config)
    return cfg


def _geometry(shape, mat_width_cm, mat_length_cm):
    R, C = shape
    ch, cw = G.cell_size_cm(R, C, mat_width_cm, mat_length_cm)
    xs, ys = G.cell_centres_cm(R, C, mat_width_cm, mat_length_cm)
    return ch, cw, xs, ys


def _f(v, nd=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if math.isfinite(v) else None


def _stats(values):
    v = [float(x) for x in values if x is not None and math.isfinite(float(x))]
    if not v:
        return {"n": 0, "mean": None, "sd": None, "min": None, "max": None}
    a = np.asarray(v)
    return {"n": len(v), "mean": float(a.mean()), "sd": float(a.std(ddof=1)) if len(v) > 1 else 0.0,
            "min": float(a.min()), "max": float(a.max())}


# ============================================================
# one foot in one frame
# ============================================================

def measure_foot(frame, mask, xs, ys, ch, cw, n_per_adc, cfg=None, with_axis=False, side=None):
    """Area, force, pressures, COP and peak of the contact cells `mask` of `frame` (raw ADC).

    with_axis: also the foot axis (forefoot / hindfoot contour centres), heel point and arch index."""
    rr, cc = np.nonzero(mask)
    if rr.size == 0:
        return None
    adc = np.maximum(frame[rr, cc].astype(np.float64), 0.0)
    cell = ch * cw
    s = float(adc.sum())
    force = float(n_per_adc * s)
    area = float(rr.size * cell)
    k = int(np.argmax(adc))
    out = {
        "area_cm2": area, "force_N": force, "adc_sum": s,
        "avg_kpa": force / area * KPA_PER_N_CM2 if area > 0 else 0.0,
        "max_kpa": float(n_per_adc * adc[k] / cell * KPA_PER_N_CM2),
        "cop": [float((xs[cc] * adc).sum() / s), float((ys[rr] * adc).sum() / s)] if s > 0 else
               [float(xs[cc].mean()), float(ys[rr].mean())],
        "peak": [float(xs[cc[k]]), float(ys[rr[k]])],
    }
    if with_axis:
        out.update(foot_shape(frame, mask, xs, ys, ch, cw, cfg or _cfg(), side))
    return out


def foot_shape(values, mask, xs, ys, ch, cw, cfg, side=None):
    """Axis (Spot Marching contour method, principal axis as fallback), heel point, length, width,
    arch index of one footprint. The toes must point to +y."""
    rr, cc = np.nonzero(mask)
    px = np.column_stack([xs[cc], ys[rr]])
    axis, centroid = G._principal_axis(px)
    if axis[1] < 0:
        axis = -axis
    method = "principal axis"
    contour = None
    try:
        contour = G.footprint_axis(xs, ys, values, mask, ch, cw, int(cfg.get("axis_px_per_cm", 16)))
    except Exception:
        contour = None
    if contour:
        contour.pop("_picture", None)
        if contour["ok"]:
            a = G._unit(np.array(contour["p1"]) - np.array(contour["p2"]))
            if float(np.dot(a, axis)) > 0.5:
                axis, method = a, "contour centres"
    heel = G.heel_point(px, axis, float(cfg.get("heel_fraction", 0.30)))
    u = (px - centroid) @ axis
    v = (px - centroid) @ np.array([axis[1], -axis[0]])
    pix = max(ch, cw)
    try:
        outline = G.footprint_outline_mask(xs, ys, values, mask, ch, cw, cfg)
        pts = G.picture_points_cm(*outline, step=1) if outline is not None and outline[0].any() else px
    except Exception:
        pts = px
    ai = G.arch_index(pts, axis, float(cfg.get("toe_fraction", 0.20)))
    ang = G.axis_angle_deg(axis)
    return {"axis": [float(axis[0]), float(axis[1])], "axis_deg": ang, "axis_method": method,
            "fpa_deg": G.fpa_deg(side, ang) if side in ("left", "right") else None,
            "contour": contour, "centroid": [float(centroid[0]), float(centroid[1])],
            "heel": [float(heel[0]), float(heel[1])],
            "length_cm": float(np.ptp(u) + pix), "width_cm": float(np.ptp(v) + pix),
            "arch_index": ai, "arch_class": G.arch_class(ai)}


def quadrants(frame, mask, xs, ys, side, axis, centre, n_per_adc, ch, cw):
    """Fore / hind (along the foot axis) x medial / lateral (across it) through the footprint centroid."""
    rr, cc = np.nonzero(mask)
    if rr.size == 0:
        return {}
    adc = np.maximum(frame[rr, cc].astype(np.float64), 0.0)
    d = np.column_stack([xs[cc], ys[rr]]) - np.asarray(centre)
    a = np.asarray(axis, dtype=float)
    u = d @ a
    s = d @ np.array([a[1], -a[0]])                          # + = toward the foot's own right
    medial = (s < 0) if side == "right" else (s > 0)         # the big toe side faces the other foot
    total = float(adc.sum()) or 1.0
    out = {}
    for key, sel in (("fore_medial", (u >= 0) & medial), ("fore_lateral", (u >= 0) & ~medial),
                     ("hind_medial", (u < 0) & medial), ("hind_lateral", (u < 0) & ~medial)):
        if not sel.any():
            out[key] = {"share_pct": 0.0, "force_N": 0.0, "area_cm2": 0.0, "avg_kpa": None, "max_kpa": None,
                        "cop": None}
            continue
        w = adc[sel]
        f = float(n_per_adc * w.sum())
        ar = float(sel.sum() * ch * cw)
        out[key] = {"share_pct": 100.0 * float(w.sum()) / total, "force_N": f, "area_cm2": ar,
                    "avg_kpa": f / ar * KPA_PER_N_CM2, "max_kpa": float(n_per_adc * w.max() / (ch * cw) * KPA_PER_N_CM2),
                    "cop": [float((xs[cc][sel] * w).sum() / max(w.sum(), 1e-9)),
                            float((ys[rr][sel] * w).sum() / max(w.sum(), 1e-9))]}
    return out


# ============================================================
# static stance
# ============================================================

def static_regions(frame, cfg, ch, cw):
    """The standing feet: contact masks, left (smaller x) first, and a note when something was unusual.

    A foot can show as several contact regions (heel and forefoot apart - a high arch - or separate toes),
    so the regions are grouped into two feet by their position across the mat: the feet stand side by
    side, a heel and its forefoot lie one behind the other. The mat is not split into fixed halves."""
    m = G._frame_masks(np.asarray(frame, np.float32)[None], cfg, ch, cw)[0]
    lab, n = ndi.label(m, structure=np.ones((3, 3), dtype=bool))
    comps = []
    for k in range(1, n + 1):
        mk = lab == k
        if float(frame[mk].max()) >= float(cfg["adc_threshold"]) * 0.5 and mk.sum() * ch * cw >= 2.0:
            comps.append(mk)
    note = None
    if not comps:
        return [], None
    xs_c = np.array([float((np.nonzero(mk)[1].mean() + 0.5) * cw) for mk in comps])
    areas = np.array([float(mk.sum()) for mk in comps])
    if len(comps) == 1:
        mk = comps[0]
        if mk.sum() * ch * cw <= 160.0:
            return [mk], "Only one foot was found in the static frame."
        # one region bigger than a foot: the feet touch - split it across x where it is narrowest
        rr, cc = np.nonzero(mk)
        cols = np.arange(cc.min(), cc.max() + 1)
        counts = np.array([(cc == c).sum() for c in cols])
        mid = len(cols) // 2
        lo, hi = max(1, mid - len(cols) // 4), min(len(cols) - 1, mid + len(cols) // 4)
        cut = cols[lo + int(np.argmin(counts[lo:hi]))] if hi > lo else cols[mid]
        left = mk.copy()
        left[:, cut:] = False
        return [left, mk & ~left], "The feet touch on the mat: they were separated where the contact is narrowest."
    # two groups by x (1-D 2-means, area weighted): the largest gap between the region centres
    order = np.argsort(xs_c)
    xs_sorted = xs_c[order]
    gaps = np.diff(xs_sorted)
    g = int(np.argmax(gaps))
    if gaps[g] < 6.0:
        note = "The feet could not be told apart clearly in the static frame."
    left_ids, right_ids = order[:g + 1], order[g + 1:]
    feet = []
    for ids in (left_ids, right_ids):
        mk = np.zeros_like(comps[0])
        for i in ids:
            mk |= comps[i]
        feet.append(mk)
    # tiny groups (a stray toe, noise) are not a foot
    feet = [mk for mk in feet if mk.sum() * ch * cw >= float(cfg["min_area_cm2"])]
    del areas
    return feet, note


def analyse_static(frame, weight_kg, mat_width_cm=45.0, mat_length_cm=135.0, adc_threshold=50.0, config=None):
    """The static stance at the start of the Dynamic test. Returns a dict (see the module notes)."""
    frame = np.asarray(frame, dtype=np.float32)
    cfg = _cfg(adc_threshold, config)
    ch, cw, xs, ys = _geometry(frame.shape, mat_width_cm, mat_length_cm)
    comps, note = static_regions(frame, cfg, ch, cw)
    warnings = [note] if note else []
    out = {"ok": False, "weight_kg": float(weight_kg) if weight_kg else None, "feet": {}, "both": {},
           "calibration": None, "warnings": warnings,
           "mat": {"width_cm": float(mat_width_cm), "length_cm": float(mat_length_cm), "rows": frame.shape[0],
                   "cols": frame.shape[1], "cell_height_cm": ch, "cell_width_cm": cw}}
    if not comps:
        warnings.append("No foot was found in the static frame.")
        return out
    total_adc = float(sum(np.maximum(frame[mk], 0).sum() for mk in comps))
    weight_n = float(weight_kg or 0.0) * G_ACC
    k = weight_n / total_adc if total_adc > 0 and weight_n > 0 else 0.0
    out["calibration"] = {"n_per_adc": k, "source": "static stance", "adc_sum": total_adc, "weight_N": weight_n}
    sides = ("left", "right") if len(comps) == 2 else ("unknown",)
    if len(comps) == 1:
        warnings.append("Only one foot was found in the static frame.")
    for side, mk in zip(sides, comps):
        rec = measure_foot(frame, mk, xs, ys, ch, cw, k, cfg, with_axis=True, side=side)
        rec["share_pct"] = 100.0 * rec["adc_sum"] / total_adc if total_adc else None
        rec["quadrants"] = quadrants(frame, mk, xs, ys, side, rec["axis"], rec["centroid"], k, ch, cw)
        rr, cc = np.nonzero(mk)
        rec["cells"] = [[int(a), int(b)] for a, b in zip(rr.tolist(), cc.tolist())]
        out["feet"][side] = rec
    both = {"area_cm2": float(sum(f["area_cm2"] for f in out["feet"].values())),
            "force_N": float(sum(f["force_N"] for f in out["feet"].values()))}
    all_cells = np.zeros(frame.shape, dtype=bool)
    for mk in comps:
        all_cells |= mk
    rr, cc = np.nonzero(all_cells)
    w = np.maximum(frame[rr, cc], 0).astype(np.float64)
    both["cop"] = [float((xs[cc] * w).sum() / w.sum()), float((ys[rr] * w).sum() / w.sum())] if w.sum() > 0 else None
    both["avg_kpa"] = both["force_N"] / both["area_cm2"] * KPA_PER_N_CM2 if both["area_cm2"] else None
    both["max_kpa"] = max((f["max_kpa"] for f in out["feet"].values()), default=None)
    if "left" in out["feet"] and "right" in out["feet"]:
        hl, hr = out["feet"]["left"]["heel"], out["feet"]["right"]["heel"]
        both["heel_distance_across_cm"] = abs(hr[0] - hl[0])
        both["heel_distance_along_cm"] = abs(hr[1] - hl[1])
        both["mid_x_cm"] = 0.5 * (hl[0] + hr[0])
    out["both"] = both
    out["ok"] = len(comps) == 2
    return out


# ============================================================
# calibration
# ============================================================

def calibration_from_walk(frames, labels, weight_kg):
    """N per ADC count when there is no static stance: the mean total load of the single-support frames
    (one footprint on the mat) is taken as the body weight."""
    sums = []
    for t in range(len(frames)):
        ids = np.unique(labels[t])
        ids = ids[ids > 0]
        if len(ids) == 1:
            sums.append(float(np.maximum(frames[t][labels[t] == ids[0]], 0).sum()))
    weight_n = float(weight_kg or 0.0) * G_ACC
    if not sums or weight_n <= 0:
        return {"n_per_adc": 0.0, "source": "none", "adc_sum": None, "weight_N": weight_n}
    m = float(np.mean(sums))
    return {"n_per_adc": weight_n / m, "source": "single-support frames of the walk", "adc_sum": m,
            "weight_N": weight_n}


# ============================================================
# the walk, frame by frame
# ============================================================

def frame_records(frames, times, labels, result, calibration, cfg=None, valid_ratio=VALID_RATIO, progress=None):
    """One record per frame (see the module notes). `result` = dynamic_gait.analyse_walk(...)."""
    frames = np.asarray(frames, dtype=np.float32)
    T, R, C = frames.shape
    mat = result["mat"]
    ch, cw, xs, ys = _geometry((R, C), mat["width_cm"], mat["length_cm"])
    cfg = cfg or _cfg(result["config"]["adc_threshold"], result.get("config"))
    k = float((calibration or {}).get("n_per_adc") or 0.0)
    tracks = {t["track"]: t for t in result["tracks"]}
    max_cells, footprints = {}, {}
    for tid in tracks:
        counts = (labels == tid).reshape(T, -1).sum(axis=1)
        max_cells[tid] = int(counts.max()) if counts.size else 0
        footprints[tid] = (labels == tid).any(axis=0)
    ppc = int(cfg.get("axis_px_per_cm", 16))
    records = []
    for t in range(T):
        rec = {"frame": t, "time_s": float(times[t]), "left": None, "right": None, "other": [],
               "total": None, "distance": None, "centre_y_cm": None}
        ids = np.unique(labels[t])
        ids = ids[ids > 0]
        all_mask = np.zeros((R, C), dtype=bool)
        for tid in ids:
            tr = tracks.get(int(tid))
            if tr is None:
                continue
            mask = labels[t] == tid
            all_mask |= mask
            side = tr.get("side", "unknown")
            m = measure_foot(frames[t], mask, xs, ys, ch, cw, k)
            m["track"] = int(tid)
            m["area_pct"] = 100.0 * mask.sum() / max(1, max_cells[int(tid)])
            m["valid"] = bool(m["area_pct"] >= 100.0 * valid_ratio and tr.get("valid", False))
            m["angle"] = None
            if m["valid"] and side in ("left", "right"):
                try:
                    ax = G.frame_axis(xs, ys, frames[t], mask, footprints[int(tid)], ch, cw, ppc)
                except Exception:
                    ax = None
                if ax and ax["ok"]:
                    m["angle"] = G.fpa_deg(side, ax["axis_deg"])
                    m["points"] = {"p1": ax["p1"], "p2": ax["p2"], "fore_outline": ax["fore_outline"],
                                   "hind_outline": ax["hind_outline"], "fore_contours": ax["fore_contours"],
                                   "hind_contours": ax["hind_contours"]}
            m.pop("adc_sum", None)
            if side in ("left", "right") and (rec[side] is None or m["area_cm2"] > rec[side]["area_cm2"]):
                if rec[side] is not None:
                    rec["other"].append(rec[side])
                rec[side] = m
            else:
                rec["other"].append(m)
        if all_mask.any():
            tot = measure_foot(frames[t], all_mask, xs, ys, ch, cw, k)
            tot.pop("adc_sum", None)
            rec["total"] = tot
            rec["centre_y_cm"] = tot["cop"][1]
        if rec["left"] and rec["right"]:
            tl, tr_ = tracks[rec["left"]["track"]], tracks[rec["right"]["track"]]
            hl = (tl["heel_x_cm"], tl["heel_y_cm"])
            hr = (tr_["heel_x_cm"], tr_["heel_y_cm"])
            rec["distance"] = {"across_cm": abs(hr[0] - hl[0]), "along_cm": abs(hr[1] - hl[1]),
                               "straight_cm": math.hypot(hr[0] - hl[0], hr[1] - hl[1]),
                               "left_heel": list(hl), "right_heel": list(hr)}
        records.append(rec)
        if progress is not None and (t % 10 == 0 or t == T - 1):
            progress(t + 1, T)
    # frames with nothing on the mat: centre the views on the nearest frame that has contact
    ys_known = [(r["frame"], r["centre_y_cm"]) for r in records if r["centre_y_cm"] is not None]
    if ys_known:
        f_arr = np.array([a for a, _ in ys_known])
        y_arr = np.array([b for _, b in ys_known])
        for r in records:
            if r["centre_y_cm"] is None:
                r["centre_y_cm"] = float(y_arr[int(np.argmin(np.abs(f_arr - r["frame"])))])
    return records


def summarise_frames(records):
    """Angle / distance statistics over the frames (Angle tab) and the peak values per foot."""
    out = {"angle": {}, "distance": {}, "per_foot": {}}
    for side in ("left", "right"):
        out["angle"][side] = _stats([r[side]["angle"] for r in records if r[side] and r[side].get("angle") is not None])
        recs = [r[side] for r in records if r[side]]
        out["per_foot"][side] = {
            "frames": len(recs),
            "valid_frames": sum(1 for x in recs if x["valid"]),
            "max_area_cm2": max((x["area_cm2"] for x in recs), default=None),
            "max_force_N": max((x["force_N"] for x in recs), default=None),
            "max_kpa": max((x["max_kpa"] for x in recs), default=None),
            "mean_avg_kpa": _stats([x["avg_kpa"] for x in recs])["mean"],
        }
    for key in ("across_cm", "along_cm", "straight_cm"):
        out["distance"][key] = _stats([r["distance"][key] for r in records if r["distance"]])
    return out


# ============================================================
# Info tab
# ============================================================

def info_table(result, static=None, demo_plan=None):
    """Rows (key, label, measured text, demo value text or None, unit) of the Info tab."""
    s = result["summary"]
    truth = (demo_plan or {}).get("truth") or {}

    def ms(block, nd=1, signed=False):
        if not block or block.get("mean") is None:
            return "–"
        m = f"{block['mean']:+.{nd}f}" if signed else f"{block['mean']:.{nd}f}"
        return m + (f" ± {block['sd']:.{nd}f}" if block.get("n", 0) > 1 else "")

    def tv(key, fmt="{:g}"):
        v = truth.get(key)
        return None if v is None else fmt.format(v)

    speed = s.get("mean_walking_speed_cm_s")
    rows = [
        ("speed", "Average walking speed", "–" if speed is None else f"{speed / 100:.2f} m/s  ({speed * 0.036:.2f} km/h)",
         None if truth.get("speed_m_s") is None else f"{truth['speed_m_s']:g} m/s", ""),
        ("cadence", "Cadence", "–" if s.get("cadence_steps_min") is None else f"{s['cadence_steps_min']:.0f} steps/min",
         None if truth.get("cadence_steps_min") is None else f"{truth['cadence_steps_min']:.0f} steps/min", ""),
        ("width", "Distance between the feet across (step width)", _u(ms(s.get("step_width_cm")), " cm"),
         tv("step_width_cm", "{:g} cm"), "cm"),
        ("fpa_left", "Angle of the left foot (+ toe-out)", _u(ms(s.get("fpa_left_deg"), signed=True), "°"),
         tv("fpa_left_deg", "{:+g}°"), "°"),
        ("fpa_right", "Angle of the right foot (+ toe-out)", _u(ms(s.get("fpa_right_deg"), signed=True), "°"),
         tv("fpa_right_deg", "{:+g}°"), "°"),
        ("stride_left", "Left foot → next left foot (stride)", _u(ms(s.get("stride_left_cm")), " cm"),
         tv("stride_left_cm", "{:g} cm"), "cm"),
        ("stride_right", "Right foot → next right foot (stride)", _u(ms(s.get("stride_right_cm")), " cm"),
         tv("stride_right_cm", "{:g} cm"), "cm"),
        ("step", "Step length (left ↔ right, along)", _u(ms(s.get("step_length_cm")), " cm"),
         None if not truth.get("step_lengths_cm") else ", ".join(f"{v:.1f}" for v in truth["step_lengths_cm"]) + " cm", "cm"),
        ("arch_left", "Foot index (arch) – left", _arch_text(s.get("arch_index_left"), s.get("arch_class_left")),
         truth.get("foot_type"), ""),
        ("arch_right", "Foot index (arch) – right", _arch_text(s.get("arch_index_right"), s.get("arch_class_right")),
         truth.get("foot_type"), ""),
        ("stance", "Stance time", _u(ms(s.get("stance_s"), 2), " s"), tv("stance_s", "{:.2f} s"), "s"),
        ("swing", "Swing time", _u(ms(s.get("swing_s"), 2), " s"), None, "s"),
        ("double", "Double support", _u(ms(s.get("double_support_s"), 2), " s"), None, "s"),
        ("steps", "Footprints (valid)", f"{s['valid_steps']} of {s['detected_footprints']}",
         None if truth.get("footprints") is None else str(truth["footprints"]), ""),
    ]
    if static and static.get("feet"):
        st = static["both"]
        if st.get("heel_distance_across_cm") is not None:
            rows.append(("static_width", "Static stance: heel distance across", f"{st['heel_distance_across_cm']:.1f} cm",
                         None, "cm"))
    return rows


def _u(text, unit):
    return text if text == "–" else text + unit


def _arch_text(block, cls):
    if not block or block.get("mean") is None:
        return "–"
    return f"{block['mean']:.3f}  ({cls or '–'})"


# ============================================================
# saving / loading
# ============================================================

def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return float(f"{v:.6g}") if math.isfinite(v) else None      # 6 significant digits (N per ADC ~0.03)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_clean(data), f, indent=1)


def load_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


# ============================================================
# pictures
# ============================================================

def crop_rows(centre_y_cm, half_cm, mat_length_cm, rows):
    """Row range [r0, r1] of a window `2 * half_cm` long around centre_y (clamped to the mat)."""
    ch = mat_length_cm / rows
    span = min(rows, int(round(2 * half_cm / ch)))
    r0 = int(round(centre_y_cm / ch - span / 2.0))
    r0 = max(0, min(rows - span, r0))
    return r0, r0 + span - 1


def bbox_rows_cols(points_cm, mat, margin_cm=4.0, min_w_cm=26.0, min_h_cm=32.0):
    """Row / column range around points (cm) with a margin and a minimum size (clamped to the mat)."""
    R, C = mat["rows"], mat["cols"]
    ch, cw = mat["cell_height_cm"], mat["cell_width_cm"]
    pts = np.asarray(points_cm, dtype=float).reshape(-1, 2)
    x0, x1 = pts[:, 0].min() - margin_cm, pts[:, 0].max() + margin_cm
    y0, y1 = pts[:, 1].min() - margin_cm, pts[:, 1].max() + margin_cm
    if x1 - x0 < min_w_cm:
        c = 0.5 * (x0 + x1)
        x0, x1 = c - min_w_cm / 2, c + min_w_cm / 2
    if y1 - y0 < min_h_cm:
        c = 0.5 * (y0 + y1)
        y0, y1 = c - min_h_cm / 2, c + min_h_cm / 2
    c0, c1 = max(0, int(math.floor(x0 / cw))), min(C - 1, int(math.ceil(x1 / cw)) - 1)
    r0, r1 = max(0, int(math.floor(y0 / ch))), min(R - 1, int(math.ceil(y1 / ch)) - 1)
    return (r0, max(r0, r1)), (c0, max(c0, c1))


class Picture:
    """A heat-map crop of the mat with its mapping cm <-> pixels (toes up, true proportions).

    white_below: pixels whose (interpolated) ADC is below this value are painted white;
    white_level: pixels whose colour level (0..255 of the colour scale) is below this are painted white -
                 the "Remove background" setting of the other tests (Settings -> Dynamic)."""

    def __init__(self, frame, vmax, mat, rows=None, cols=None, px_per_cm=12, white_below=None, white_level=None):
        R, C = mat["rows"], mat["cols"]
        self.ch, self.cw = mat["cell_height_cm"], mat["cell_width_cm"]
        self.r0, self.r1 = rows if rows else (0, R - 1)
        self.c0, self.c1 = cols if cols else (0, C - 1)
        self.ppc = float(px_per_cm)
        self.frame = np.asarray(frame, np.float32)
        sub = self.frame[self.r0:self.r1 + 1, self.c0:self.c1 + 1]
        w = max(2, int(round((self.c1 - self.c0 + 1) * self.cw * self.ppc)))
        h = max(2, int(round((self.r1 - self.r0 + 1) * self.ch * self.ppc)))
        big = cv2.resize(sub, (w, h), interpolation=cv2.INTER_CUBIC)
        lev = (np.clip(big / max(1.0, float(vmax)), 0.0, 1.0) * 255).astype(np.uint8)
        img = cv2.applyColorMap(lev, cv2.COLORMAP_JET)
        if white_below is not None and float(white_below) > 0:
            img[big < float(white_below)] = 255
        if white_level is not None and float(white_level) > 0:
            img[lev < float(white_level)] = 255
        self.adc = np.ascontiguousarray(big[::-1])            # interpolated ADC per pixel
        self.img = np.ascontiguousarray(img[::-1])
        self.x0 = self.c0 * self.cw
        self.y_top = (self.r1 + 1) * self.ch
        self.s = max(0.6, self.img.shape[1] / 420.0)          # line / text scale

    def cell_at(self, fx, fy):
        """(row, col, raw ADC) of the sensor cell under a relative picture position (0..1, y down)."""
        x, y = self.cm(fx, fy)
        r, c = self.cell(x, y)
        return r, c, float(self.frame[r, c])

    def px(self, x_cm, y_cm):
        return (int(round((x_cm - self.x0) * self.ppc)), int(round((self.y_top - y_cm) * self.ppc)))

    def cm(self, fx, fy):
        """Relative picture position (0..1, y down) -> mat cm."""
        h, w = self.img.shape[:2]
        return self.x0 + fx * w / self.ppc, self.y_top - fy * h / self.ppc

    def cell(self, x_cm, y_cm):
        c = int(min(max(math.floor(x_cm / self.cw), self.c0), self.c1))
        r = int(min(max(math.floor(y_cm / self.ch), self.r0), self.r1))
        return r, c


def _text(img, text, org, scale, color, thick=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    x = int(max(2, min(org[0], img.shape[1] - tw - 4)))
    y = int(max(th + 4, min(org[1], img.shape[0] - base - 2)))
    ov = img.copy()
    cv2.rectangle(ov, (x - 3, y - th - 4), (x + tw + 3, y + base + 2), DARK, -1)
    cv2.addWeighted(ov, 0.65, img, 0.35, 0, img)
    cv2.putText(img, text, (x, y), font, scale, color, thick, cv2.LINE_AA)


def _marker(img, p, color, r, ring=DARK):
    cv2.circle(img, p, r + 2, ring, -1, cv2.LINE_AA)
    cv2.circle(img, p, r, color, -1, cv2.LINE_AA)


def _dashed(img, a, b, color, thick=1, dash=9, gap=6):
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = float(np.hypot(*(b - a)))
    if L < 1:
        return
    u = (b - a) / L
    pos = 0.0
    while pos < L:
        e = min(pos + dash, L)
        cv2.line(img, tuple(int(round(v)) for v in a + u * pos), tuple(int(round(v)) for v in a + u * e), color,
                 thick, cv2.LINE_AA)
        pos = e + gap


def _poly_cm(pic, pts_cm):
    return np.array([pic.px(x, y) for x, y in pts_cm], dtype=np.int32).reshape(-1, 1, 2)


def _label_tag(side, track):
    return ("L" if side == "left" else "R" if side == "right" else "?") + str(track)


def draw_cop(pic, record, records, tracks, show_path=True, body_bgr=WHITE, body_line_bgr=WHITE):
    """Each foot's COP (L cyan / R yellow marker) and its path through that foot's stance so far; the
    whole-body COP (cross, `body_bgr`) and its path (`body_line_bgr`) - the Dynamic COP colours of
    Settings."""
    img = pic.img.copy()
    s = pic.s
    upto = record["frame"]
    for side in ("left", "right"):
        m = record.get(side)
        if not m:
            continue
        col = SIDE_BGR[side]
        if show_path:
            path = [pic.px(*r[side]["cop"]) for r in records[:upto + 1]
                    if r.get(side) and r[side]["track"] == m["track"]]
            if len(path) >= 2:
                cv2.polylines(img, [np.array(path, np.int32)], False, col, max(1, int(2 * s)), cv2.LINE_AA)
        _marker(img, pic.px(*m["cop"]), col, int(6 * s))
    tot = record.get("total")
    if tot:
        if show_path:
            path = [pic.px(*r["total"]["cop"]) for r in records[:upto + 1] if r.get("total")]
            if len(path) >= 2:
                cv2.polylines(img, [np.array(path, np.int32)], False, body_line_bgr, max(1, int(s)), cv2.LINE_AA)
        p = pic.px(*tot["cop"])
        cv2.drawMarker(img, p, DARK, cv2.MARKER_CROSS, int(22 * s), max(2, int(4 * s)), cv2.LINE_AA)
        cv2.drawMarker(img, p, body_bgr, cv2.MARKER_CROSS, int(20 * s), max(1, int(2 * s)), cv2.LINE_AA)
    return img


def draw_max(pic, record, records, unit="kPa"):
    """Each foot's maximum-pressure point (and its path through the stance so far) with the value
    (unit "kPa", "g/cm2" or, 1.3, "N/m2")."""
    img = pic.img.copy()
    s = pic.s
    upto = record["frame"]
    for side in ("left", "right"):
        m = record.get(side)
        if not m:
            continue
        col = SIDE_BGR[side]
        path = [pic.px(*r[side]["peak"]) for r in records[:upto + 1] if r.get(side) and r[side]["track"] == m["track"]]
        if len(path) >= 2:
            cv2.polylines(img, [np.array(path, np.int32)], False, col, max(1, int(s)), cv2.LINE_AA)
        p = pic.px(*m["peak"])
        cv2.circle(img, p, int(9 * s), DARK, max(2, int(4 * s)), cv2.LINE_AA)
        cv2.circle(img, p, int(9 * s), col, max(1, int(2 * s)), cv2.LINE_AA)
        _marker(img, p, MAGENTA, int(3 * s))
        v = m["max_kpa"] * (KPA_TO_GCM2 if unit == "g/cm2" else 1000.0 if unit == "N/m2" else 1.0)
        label = {"g/cm2": "g/cm2", "N/m2": "N/m2"}.get(unit, "kPa")     # OpenCV text: plain ASCII
        _text(img, f"{v:.0f} {label}", (p[0] + 12 * s, p[1] - 8 * s), 0.45 * s, col, max(1, int(s)))
    return img


def draw_cop4q(pic, record, frame, mat, tracks, n_per_adc):
    """Four quadrants of each foot (fore / hind x medial / lateral through its centroid, along its axis):
    quadrant COPs and their share of that foot's load."""
    img = pic.img.copy()
    s = pic.s
    ch, cw, xs, ys = _geometry((mat["rows"], mat["cols"]), mat["width_cm"], mat["length_cm"])
    for side in ("left", "right"):
        m = record.get(side)
        if not m:
            continue
        tr = tracks.get(m["track"])
        if tr is None:
            continue
        col = SIDE_BGR[side]
        axis = np.array([tr["axis_x"], tr["axis_y"]])
        c = np.array([tr["centroid_x_cm"], tr["centroid_y_cm"]])
        half = 0.55 * tr["length_cm"]
        r = np.array([axis[1], -axis[0]])
        wid = 0.6 * max(tr["width_cm"], 6.0)
        _dashed(img, pic.px(*(c - axis * half)), pic.px(*(c + axis * half)), WHITE, max(1, int(s)))
        _dashed(img, pic.px(*(c - r * wid)), pic.px(*(c + r * wid)), WHITE, max(1, int(s)))
        mask = record.get("_mask_" + side)
        if mask is None:
            continue
        q = quadrants(frame, mask, xs, ys, side, axis, c, n_per_adc, ch, cw)
        for key, _name in QUADRANTS:
            v = q.get(key) or {}
            if not v.get("cop") or v["share_pct"] <= 0:
                continue
            p = pic.px(*v["cop"])
            _marker(img, p, col, int(4 * s))
            _text(img, f"{v['share_pct']:.0f}%", (p[0] + 6 * s, p[1] - 6 * s), 0.4 * s, WHITE, 1)
    return img


def draw_angle(pic, record, title=None, point_bgr=GREEN):
    """Forefoot / hindfoot contours, Point 1 / Point 2 (`point_bgr`), foot axis, vertical reference and the
    angle."""
    img = pic.img.copy()
    s = pic.s
    for side in ("left", "right"):
        m = record.get(side)
        if not m or m.get("angle") is None or not m.get("points"):
            continue
        pts = m["points"]
        col = SIDE_BGR[side]
        for key in ("fore_outline", "hind_outline"):
            if pts.get(key):
                poly = _poly_cm(pic, pts[key])
                cv2.polylines(img, [poly], True, DARK, max(2, int(3 * s)), cv2.LINE_AA)
                cv2.polylines(img, [poly], True, WHITE, max(1, int(1.5 * s)), cv2.LINE_AA)
        a, b = pic.px(*pts["p1"]), pic.px(*pts["p2"])
        top = int(min(a[1], b[1]) - 25 * s)
        _dashed(img, b, (b[0], max(0, top)), WHITE, max(1, int(2 * s)))
        cv2.line(img, b, a, col, max(2, int(3 * s)), cv2.LINE_AA)
        ang_img = G.axis_angle_deg(np.array(pts["p1"]) - np.array(pts["p2"]))
        start, end = sorted((-90.0, -90.0 + ang_img))
        cv2.ellipse(img, b, (int(40 * s), int(40 * s)), 0, start, end, WHITE, max(1, int(2 * s)), cv2.LINE_AA)
        _marker(img, a, point_bgr, int(6 * s))
        _marker(img, b, point_bgr, int(6 * s))
        _text(img, f"{side[0].upper()} {m['angle']:+.1f} deg", (a[0] - 40 * s, a[1] - 22 * s), 0.55 * s, col,
              max(1, int(2 * s)))
    if title:
        _text(img, title, (8 * s, 22 * s), 0.5 * s, WHITE, max(1, int(s)))
    return img


def _footprint_contours(pic, mat, cells):
    """Outline (picture px) of a footprint given as cell list [[row, col], ...]."""
    if not cells:
        return []
    m = np.zeros((mat["rows"], mat["cols"]), np.uint8)
    cc = np.asarray(cells)
    m[cc[:, 0], cc[:, 1]] = 255
    sub = m[pic.r0:pic.r1 + 1, pic.c0:pic.c1 + 1]
    if not sub.any():
        return []
    big = cv2.resize(sub, pic.img.shape[1::-1], interpolation=cv2.INTER_LINEAR)[::-1]
    cnts, _ = cv2.findContours((big >= 128).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return cnts


ALONG_BGR = GREEN


def draw_distance(pic, record, title=None, tracks=None, mat=None):
    """Heel points of the two footprints on the mat and the distance across (step width, magenta) and along
    (step length, green); with `tracks` / `mat` also the two footprints' outlines (the back foot's heel has
    already lifted - its footprint shows where the heel point is)."""
    img = pic.img.copy()
    s = pic.s
    d = record.get("distance")
    if d:
        if tracks and mat:
            for side in ("left", "right"):
                m = record.get(side)
                t = tracks.get(m["track"]) if m else None
                if t:
                    cv2.drawContours(img, _footprint_contours(pic, mat, t.get("union_cells")), -1, SIDE_BGR[side],
                                     max(1, int(1.5 * s)), cv2.LINE_AA)
        hl, hr = d["left_heel"], d["right_heel"]
        pl, pr = pic.px(*hl), pic.px(*hr)
        corner = pic.px(hr[0], hl[1])
        cv2.line(img, pl, corner, MAGENTA, max(2, int(3 * s)), cv2.LINE_AA)          # across
        cv2.line(img, corner, pr, ALONG_BGR, max(2, int(3 * s)), cv2.LINE_AA)        # along
        _dashed(img, pl, pr, WHITE, max(1, int(s)))
        _marker(img, pl, SIDE_BGR["left"], int(6 * s))
        _marker(img, pr, SIDE_BGR["right"], int(6 * s))
        _text(img, f"across {d['across_cm']:.1f} cm", ((pl[0] + corner[0]) // 2 - 40 * s, pl[1] + 24 * s),
              0.55 * s, MAGENTA, max(1, int(s)))
        _text(img, f"along {d['along_cm']:.1f} cm", (corner[0] + 10 * s, (corner[1] + pr[1]) // 2), 0.55 * s,
              ALONG_BGR, max(1, int(s)))
    elif title is None:
        title = "Distance needs both feet on the mat."
    if title:
        _text(img, title, (8 * s, 22 * s), 0.5 * s, WHITE, max(1, int(s)))
    return img


def draw_walkway(pic, result, selected=None, show_axes=True):
    """Info tab diagram: every footprint (outline), heel points, foot axes, the vertical mid-axis, the
    distance across between successive left / right heels (magenta) and the stride of the same foot
    (arrows at the outer side). `selected` = a track number to highlight."""
    img = pic.img.copy()
    s = pic.s
    ts = 1.0 * s                                         # labels: readable when the tall picture is shrunk
    tt = max(1, int(round(2 * s)))
    mat = result["mat"]
    tracks = list(result["tracks"])
    ml = mat["length_cm"]
    mid_x = result["summary"].get("mid_axis_x_cm")
    if mid_x is not None and tracks:
        y0 = max(0.0, min(t["heel_y_cm"] for t in tracks) - 12)
        y1 = min(ml, max(t["heel_y_cm"] for t in tracks) + 30)
        _dashed(img, pic.px(mid_x, y0), pic.px(mid_x, y1), WHITE, max(1, int(2 * s)), 14, 8)
    for t in tracks:
        col = SIDE_BGR.get(t.get("side"), G.UNKNOWN_BGR)
        cnts = _footprint_contours(pic, mat, t.get("union_cells"))
        if selected == t["track"]:
            cv2.drawContours(img, cnts, -1, WHITE, max(3, int(6 * s)), cv2.LINE_AA)
            cv2.drawContours(img, cnts, -1, col, max(2, int(3 * s)), cv2.LINE_AA)
        else:
            cv2.drawContours(img, cnts, -1, col, max(1, int(1.5 * s)), cv2.LINE_AA)
        if show_axes:
            c = t.get("contour") or {}
            if c.get("p1") and c.get("p2"):
                cv2.line(img, pic.px(*c["p2"]), pic.px(*c["p1"]), col, max(1, int(2 * s)), cv2.LINE_AA)
        p = pic.px(t["heel_x_cm"], t["heel_y_cm"])
        _marker(img, p, col, int((7 if selected == t["track"] else 5) * s))
        right = t.get("side") == "right"
        _text(img, _label_tag(t.get("side"), t["track"]), (p[0] + (14 * s if right else -60 * s), p[1] + 8 * s),
              ts, col, tt)
    # across: successive opposite feet
    for a, b in zip(tracks, tracks[1:]):
        if a.get("side") == b.get("side") or not (a.get("valid") and b.get("valid")):
            continue
        ya = b["heel_y_cm"]
        pa, pb = pic.px(a["heel_x_cm"], ya), pic.px(b["heel_x_cm"], ya)
        cv2.line(img, pa, pb, MAGENTA, max(1, int(2 * s)), cv2.LINE_AA)
        _dashed(img, pic.px(a["heel_x_cm"], a["heel_y_cm"]), pa, MAGENTA, max(1, int(s)), 5, 4)
        _text(img, f"{abs(b['heel_x_cm'] - a['heel_x_cm']):.1f}", ((pa[0] + pb[0]) // 2 - 26 * s, pa[1] - 10 * s),
              ts * 0.85, MAGENTA, tt)
    # strides: same foot, drawn at the outer side of that foot
    for side, xoff in (("left", -1), ("right", 1)):
        feet = [t for t in tracks if t.get("side") == side and t.get("valid")]
        for a, b in zip(feet, feet[1:]):
            x = (a["heel_x_cm"] + b["heel_x_cm"]) / 2 + xoff * 7.5
            pa, pb = pic.px(x, a["heel_y_cm"]), pic.px(x, b["heel_y_cm"])
            col = SIDE_BGR[side]
            cv2.arrowedLine(img, pa, pb, col, max(1, int(2 * s)), cv2.LINE_AA, tipLength=0.04)
            cv2.arrowedLine(img, pb, pa, col, max(1, int(2 * s)), cv2.LINE_AA, tipLength=0.04)
            org = (pa[0] - 70 * s, (pa[1] + pb[1]) // 2) if side == "left" else (pa[0] + 8 * s, (pa[1] + pb[1]) // 2)
            _text(img, f"{abs(b['heel_y_cm'] - a['heel_y_cm']):.1f}", org, ts * 0.85, col, tt)
    return img


def footprint_masks_at(labels_t, record):
    """Attach the contact masks of the frame's feet to a record (for draw_cop4q / hover)."""
    out = dict(record)
    for side in ("left", "right"):
        m = record.get(side)
        out["_mask_" + side] = (labels_t == m["track"]) if m else None
    return out


# ============================================================
# static stance pictures
# ============================================================

STATIC_IMAGES = (("heatmap", "Heatmap"), ("cop", "COP"), ("cop4q", "COP 4Q"), ("max", "MAX"), ("angle", "Angle"))


def static_pictures(frame, static, px_per_cm=12, white_level=None, point_bgr=GREEN, body_bgr=WHITE, unit="kPa"):
    """Heat map / COP / COP 4Q / MAX / angle pictures of the static stance.

    Returns (Picture, {key: BGR image}) - the Picture maps the images back to the mat (hover) - or
    (None, {}) when no foot was found."""
    mat = static["mat"]
    feet = static.get("feet") or {}
    pts = [f["heel"] for f in feet.values()]
    for f in feet.values():
        for r, c in f.get("cells", [])[::7]:
            pts.append([(c + 0.5) * mat["cell_width_cm"], (r + 0.5) * mat["cell_height_cm"]])
    if not pts:
        return None, {}
    frame = np.asarray(frame, dtype=np.float32)
    rows, cols = bbox_rows_cols(pts, mat, margin_cm=5.0, min_w_cm=34.0, min_h_cm=36.0)
    vmax = max(50.0, float(np.percentile(frame, 99.9)))
    base = Picture(frame, vmax, mat, rows, cols, px_per_cm=px_per_cm, white_level=white_level)
    rec = {"frame": 0, "left": None, "right": None, "total": None}
    for side in ("left", "right"):
        f = feet.get(side)
        if not f:
            continue
        c = f.get("contour") or {}
        rec[side] = {"track": 1 if side == "left" else 2, "cop": f["cop"], "peak": f["peak"], "max_kpa": f["max_kpa"],
                     "angle": f.get("fpa_deg") if f.get("axis_method") == "contour centres" else None,
                     "points": {"p1": c.get("p1"), "p2": c.get("p2"), "fore_outline": c.get("fore_outline"),
                                "hind_outline": c.get("hind_outline")} if c else None}
    if static["both"].get("cop"):
        rec["total"] = {"cop": static["both"]["cop"]}
    images = {"heatmap": base.img, "cop": draw_cop(base, rec, [rec], {}, show_path=False, body_bgr=body_bgr),
              "max": draw_max(base, rec, [rec], unit), "angle": draw_angle(base, rec, point_bgr=point_bgr)}
    # COP 4Q: quadrant lines + quadrant COPs and load shares of each foot
    img = base.img.copy()
    s = base.s
    for side, f in feet.items():
        if side not in ("left", "right"):
            continue
        col = SIDE_BGR[side]
        axis, c = np.array(f["axis"]), np.array(f["centroid"])
        r = np.array([axis[1], -axis[0]])
        half, wid = 0.55 * f["length_cm"], 0.6 * max(f["width_cm"], 6.0)
        _dashed(img, base.px(*(c - axis * half)), base.px(*(c + axis * half)), WHITE, max(1, int(s)))
        _dashed(img, base.px(*(c - r * wid)), base.px(*(c + r * wid)), WHITE, max(1, int(s)))
        for key, _name in QUADRANTS:
            q = (f.get("quadrants") or {}).get(key) or {}
            if q.get("cop"):
                p = base.px(*q["cop"])
                _marker(img, p, col, int(4 * s))
                _text(img, f"{q['share_pct']:.0f}%", (p[0] + 6 * s, p[1] - 6 * s), 0.4 * s, WHITE, 1)
    images["cop4q"] = img
    return base, images


# ============================================================
# reading a saved session (Data Retrieval -> Dynamic)
# ============================================================

def _float(v, default=None):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def load_session(folder, progress=None):
    """Everything Data Retrieval -> Dynamic shows, read from one session folder (no Qt, any thread).

    Sessions saved before v37 (analysis version 1, no analysis/dynamic_frames.json) are analysed again IN
    MEMORY with the v37 method when they are opened - nothing is written to their folder - and have no
    static stance (the pressure calibration then comes from the single-support frames of the walk)."""
    import os
    from core import sessions as S

    def prog(done, total, text=""):
        if progress is not None:
            progress(done, total, text)

    ana, raw = os.path.join(folder, "analysis"), os.path.join(folder, "raw")
    out = {"folder": folder, "info": {}, "session": None, "meta": None, "video": None, "frames": None,
           "times": None, "result": None, "frames_data": None, "static": None, "static_frame": None,
           "plan": None, "config": None, "vmax": None, "weight_kg": None, "reanalysed": False, "notes": [],
           "legacy": None}
    try:
        out["info"] = S.read_session_info(folder) or {}
    except Exception:
        out["info"] = {}
    out["session"] = load_json(os.path.join(folder, "dynamic_session.json"))
    out["meta"] = load_json(os.path.join(raw, "recording_meta.json"))
    out["config"] = load_json(os.path.join(ana, "analysis_config.json"))
    video = os.path.join(folder, "dynamic_walk.mp4")
    if os.path.isfile(video):
        out["video"] = video
    else:
        try:
            for n in sorted(os.listdir(folder)):
                if n.lower().endswith((".mp4", ".avi")):
                    out["video"] = os.path.join(folder, n)
                    break
        except OSError:
            pass
    sess, meta, info = out["session"] or {}, out["meta"] or {}, out["info"]
    out["plan"] = meta.get("demo_plan")
    out["weight_kg"] = _float(info.get("weight_kg")) or _float((out["plan"] or {}).get("weight_kg"))
    if out["session"] is None and out["meta"] is None:
        out["legacy"] = load_json(os.path.join(folder, "dynamic_metadata.json"))
    prog(5, 100, "Reading the recorded frames…")
    try:
        z = np.load(os.path.join(raw, "dynamic_raw_frames.npz"))
        out["frames"] = np.asarray(z["frames"], dtype=np.float32)
        out["times"] = np.asarray(z["times_s"], dtype=np.float64)
    except Exception:
        out["frames"] = None
    frames, times = out["frames"], out["times"]
    mat = sess.get("mat") or {}
    mat_w = _float(mat.get("width_cm")) or _float(meta.get("mat_width_cm")) or 45.0
    mat_l = _float(mat.get("length_cm")) or _float(meta.get("mat_length_cm")) or 135.0
    cfg_saved = (out["config"] or {}).get("analysis") or {}
    thr = _float(cfg_saved.get("adc_threshold"))
    if thr is None:
        thr = _float(info.get("adc_threshold"), 50.0)
    demo = bool(sess.get("is_demo") or meta.get("is_demo"))

    # ---- the walk analysis (saved v37, or again in memory)
    prog(20, 100, "Reading the analysis…")
    result = G.load_analysis(ana)
    labels = None
    if result is not None and int(result.get("version", 1)) >= 2:
        try:
            labels = np.load(os.path.join(ana, "dynamic_labels.npz"))["labels"].astype(np.int32)
        except Exception:
            labels = None
    if (result is None or int(result.get("version", 1)) < 2 or labels is None) and frames is not None:
        prog(30, 100, "Older session: analysing the walk with the v37 method…")
        result = G.analyse_walk(frames, times, mat_w, mat_l, thr, demo=demo)
        labels = result.pop("_labels")
        out["reanalysed"] = True
        out["notes"].append("Recorded before v37: the walk was analysed again with the v37 method when the "
                            "session was opened (heel points, contour foot axis, arch index). Nothing was "
                            "written to the session folder.")
    elif result is not None and int(result.get("version", 1)) < 2:
        out["notes"].append("Recorded before v37 without the raw frames: only the saved values are shown.")
    if result is not None and labels is not None:
        for t in result["tracks"]:
            rr, cc = np.nonzero((labels == t["track"]).any(axis=0))
            t["union_cells"] = np.column_stack([rr, cc]).tolist()
    out["result"], out["labels"] = result, labels
    if frames is not None:
        out["vmax"] = _float((out["config"] or {}).get("video_vmax_adc")) or G.session_vmax(frames)

    # ---- static stance
    prog(55, 100, "Static stance…")
    sf = os.path.join(raw, "static_stance_adc.csv")
    if os.path.isfile(sf):
        try:
            out["static_frame"] = np.loadtxt(sf, delimiter=",", dtype=np.float32, ndmin=2)
        except Exception:
            out["static_frame"] = None
    static = load_json(os.path.join(ana, "dynamic_static.json"))
    if static is None and out["static_frame"] is not None and result is not None:
        static = analyse_static(out["static_frame"], out["weight_kg"], result["mat"]["width_cm"],
                                result["mat"]["length_cm"], thr)
    out["static"] = static

    # ---- frame by frame
    prog(65, 100, "Frame-by-frame values…")
    fd = None if out["reanalysed"] else load_json(os.path.join(ana, "dynamic_frames.json"))
    if fd is not None and int(fd.get("version", 1)) < FRAMES_VERSION:
        fd = None
    if fd is None and result is not None and frames is not None and labels is not None:
        cal = result.get("calibration")
        if not (cal or {}).get("n_per_adc"):
            if static and static.get("ok") and (static.get("calibration") or {}).get("n_per_adc"):
                cal = static["calibration"]
            else:
                cal = calibration_from_walk(frames, labels, out["weight_kg"])
        recs = frame_records(frames, times, labels, result, cal,
                             progress=lambda d, t: prog(65 + int(30 * d / max(1, t)), 100, "Frame-by-frame values…"))
        fd = {"version": FRAMES_VERSION, "valid_ratio": VALID_RATIO, "calibration": cal,
              "summary": summarise_frames(recs), "frames": recs}
    out["frames_data"] = fd
    if result is not None and fd is not None and not result.get("calibration"):
        result["calibration"] = fd.get("calibration")
    prog(100, 100, "")
    return out
