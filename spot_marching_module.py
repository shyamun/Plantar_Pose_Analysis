"""
Spot Marching analysis
======================

Runs ONCE after acquisition (collection page, background thread) and writes
spot_marching_analysis.json + Angle_Frames/. Data Retrieval and the PDF only
read those results (legacy sessions are analysed the first time they are
opened).

Everything uses the SAME decoding as Mid-Frame Overview / Static Info:
    maps = core.pressure.compute_pressure_maps(frame, weight)        (OpenCV jet)
    per-foot area = region_static_info(maps)["individual"][foot]     (cm2)
    per-foot mask = core.pressure.foot_masks(maps)                   (same split)
No other pixel-to-cm2 conversion or contact-area algorithm exists here.

Baseline
--------
The static capture before marching is drawn with core.render.render_heatmap,
the exact renderer of the recorded frames, from its 16 x 16 ADC matrix
(baseline_Heatmap_Static.png). Only then is "area >= 85 % of baseline" a
like-for-like comparison.

Per frame, LEFT and RIGHT independently
---------------------------------------
    valid   = foot area >= VALID_RATIO x that foot's baseline area   (angle)
    stance  = foot area >= the stance ratio x that foot's baseline area (stance/swing) - Settings ->
              Spot Matching -> Stance / swing threshold (spot_stance_ratio, default 5 %; v38.3)
    angle   = core.spot_geometry (Point 1 / Point 2 = centres of the forefoot /
              hindfoot contours) only for a valid foot; the other foot does not matter
    distance (forefoot / hindfoot: front ends / back ends of the two extended
              progression lines) only when BOTH feet are valid

Statistics
----------
    angle: avg / max / min / SD (sample SD, n-1) of the valid measurements of
           that foot only - Eyes Open, Eyes Closed and both pooled ("all")
    distance: mean / SD / min / max over the frames where both feet are valid
    stance / swing: % of recorded time, total seconds, and the mean duration
           of one complete stance / swing phase (first and last, possibly cut,
           phases are not used for the mean)
"""

import csv
import json
import math
import os
import re
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from core import parallel
from core import pressure as P
from core import render as RND
from core import sessions as S
from core import spot_geometry as G

ANALYSIS_VERSION = 6          # 6 = angle sign: outward +, inward - (left foot flipped); 5 = Point 1 / Point 2 = forefoot / hindfoot contour centres (4: row mid-points)
VALID_RATIO = 0.85            # default; Settings -> "spot_valid_ratio" overrides
CONTACT_RATIO = 0.05          # default stance/swing threshold (fraction of baseline area); Settings -> "spot_stance_ratio"
BASELINE_SOURCES = ("static", "postural_mid")     # v38.3: Settings -> "spot_baseline_source"
BASELINE_MID_CSV = "baseline_ADC_PosturalMid.csv"  # the Postural eyes-open middle matrix, when it is the baseline
BASELINE_SOURCE_JSON = "baseline_source.json"     # which baseline the session uses
ANGLE_FRAME_DIR = "Angle_Frames"
EYES = ("open", "closed")
EYE_DIR = {"open": "Frames_EyesOpen", "closed": "Frames_EyesClosed"}
EYE_LABEL = {"open": "Eyes Open", "closed": "Eyes Closed"}


def configured_valid_ratio():
    try:
        import app_settings
        value = float(app_settings.get("spot_valid_ratio"))
        if 0.05 <= value <= 1.5:
            return value
    except Exception:
        pass
    return VALID_RATIO


def configured_contact_ratio():
    """v38.3 stance / swing threshold (fraction of the foot's baseline area) from Settings."""
    try:
        import app_settings
        value = float(app_settings.get("spot_stance_ratio"))
        if 0.0 < value <= 1.0:
            return value
    except Exception:
        pass
    return CONTACT_RATIO


def configured_baseline_source():
    try:
        import app_settings
        value = app_settings.get("spot_baseline_source")
    except Exception:
        value = None
    return value if value in BASELINE_SOURCES else "static"


def baseline_source(session_dir):
    """{"source": "static" | "postural_mid", ...} of a session (sessions without the file: the static capture)."""
    try:
        with open(os.path.join(str(session_dir), BASELINE_SOURCE_JSON), "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and data.get("source") in BASELINE_SOURCES:
            return data
    except (OSError, ValueError):
        pass
    return {"source": "static"}


def choose_baseline(session_dir, source=None, threshold=None):
    """v38.3: write the baseline the analysis and the report use (baseline_Heatmap_Static.png, drawn like a frame).

    source "static"        the static capture at the start of the test (what v38.2 always used)
           "postural_mid"  the middle matrix of the Postural test's eyes-open recording (also saved as
                           baseline_ADC_PosturalMid.csv); without a Postural recording -> the static capture
    None = Settings. Called when a Spot Marching session has been recorded. Returns what was used.
    """
    from core import processing as PR
    session_dir = os.path.abspath(str(session_dir))
    source = source if source in BASELINE_SOURCES else configured_baseline_source()
    mid_csv = os.path.join(session_dir, BASELINE_MID_CSV)
    info = {"source": "static"}
    if source == "postural_mid":
        sub = S.spot_postural_path(session_dir)
        csv_path = S.find_continuous_csv(sub, "open") if sub else None
        times, mats = PR.read_continuous_recording(csv_path) if csv_path else ([], [])
        if mats:
            i = len(mats) // 2
            np.savetxt(mid_csv, np.asarray(mats[i]), fmt="%d", delimiter=",")
            render_baseline(session_dir, matrix=np.asarray(mats[i], dtype=float), threshold=threshold)
            info = {"source": "postural_mid", "frame": i, "frames": len(mats),
                    "time_s": round(float(times[i]) - float(times[0]), 3)}
        else:
            info["note"] = "no Postural eyes-open recording - the static capture is the baseline"
    if info["source"] == "static" and os.path.isfile(mid_csv):
        os.remove(mid_csv)                              # a Postural baseline chosen before: back to the capture
        render_baseline(session_dir, threshold=threshold)
    with open(os.path.join(session_dir, BASELINE_SOURCE_JSON), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    return info


# ============================================================
# SMALL HELPERS
# ============================================================

def _finite(v):
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _clean(obj):
    """JSON-safe copy: numpy -> python, NaN/inf -> None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    return obj


def _stats(values):
    a = np.asarray([float(v) for v in values if _finite(v)], float)
    if a.size == 0:
        return {"avg": None, "max": None, "min": None, "sd": None, "n": 0}
    return {"avg": float(a.mean()), "max": float(a.max()), "min": float(a.min()),
            "sd": float(a.std(ddof=1)) if a.size > 1 else 0.0, "n": int(a.size)}


def _frame_number(path, fallback):
    m = re.search(r"(?:frame|image)[_\-]?(\d+)", Path(path).stem, re.I)
    return int(m.group(1)) if m else int(fallback)


def _frame_paths(session, eye):
    d = Path(session) / EYE_DIR[eye]
    if not d.is_dir():
        return []
    return sorted(str(x) for x in d.iterdir() if x.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))


def _recording_times(session, eye, n):
    """Seconds since the phase started for each recorded frame (frame i = matrix i)."""
    if int(n) <= 1:
        return np.arange(max(0, int(n)), dtype=float) * 0.05
    meta = Path(session) / "recording_meta.json"
    key = "EYES_OPEN" if eye == "open" else "EYES_CLOSED"
    try:
        with open(meta, "r", encoding="utf-8") as f:
            elapsed = json.load(f)[key]["elapsed"]
        if len(elapsed) >= n:
            t = np.asarray(elapsed[:n], float)
            return t - t[0] if len(t) else t
    except Exception:
        pass
    # continuous_<Eye>_*.csv: 16 rows per matrix, Elapsed_Sec on each row
    files = sorted(Path(session).glob(f"continuous_Eyes{'Open' if eye == 'open' else 'Closed'}_*.csv"))
    vals = []
    if files:
        try:
            with open(files[0], newline="", encoding="utf-8-sig") as f:
                last_key = None
                for row in csv.DictReader(f):
                    k = (row.get("Timestamp"), row.get("Elapsed_Sec"))
                    if k == last_key:
                        continue
                    last_key = k
                    try:
                        vals.append(float(row.get("Elapsed_Sec")))
                    except (TypeError, ValueError):
                        pass
        except Exception:
            vals = []
    if len(vals) >= n and n:
        t = np.asarray(vals[:n], float)
        return t - t[0]
    fps = S.video_fps(S.find_postural_videos(session)[0 if eye == "open" else 1])
    step = 1.0 / fps if fps else (float(np.median(np.diff(vals))) if len(vals) >= 2 else 0.05)
    return np.arange(n, dtype=float) * step


# ============================================================
# BASELINE
# ============================================================

def render_baseline(session_dir, matrix=None, threshold=None):
    """Write baseline_Heatmap_Static.png from the captured matrix (or its ADC CSV). Returns the path or None.

    threshold: ADC threshold (core/render.py step 0); None = the one the session was recorded with
    (0 for sessions recorded before v29), so the baseline always matches the marching frames.
    """
    session = Path(session_dir)
    out = session / S.SPOT_BASELINE_IMAGE
    if matrix is None:
        adc = S.find_spot_baseline(str(session)).get("adc")
        matrix = RND.read_adc_csv(adc) if adc else None
    if matrix is None:
        return None
    if out.is_file():
        existing = P.read_image(str(out))
        if existing is not None and existing.shape[:2] != (RND.RECORDING_SIZE, RND.RECORDING_SIZE):
            # v19-v25 copied the matplotlib snapshot under this name; keep it, but aside
            try:
                os.replace(out, session / "baseline_Heatmap_Static_legacy_snapshot.png")
            except OSError:
                pass
    if threshold is None:
        threshold = RND.session_adc_threshold(str(session))
    RND.write_image(str(out), RND.render_for_saving(matrix, threshold=threshold))     # + Remove background
    return str(out)


def _baseline_image(session_dir):
    """(path, colormap, legacy_flag) of the baseline image to analyse."""
    found = S.find_spot_baseline(session_dir)
    path = found.get("render")
    if path:
        img = P.read_image(path)
        if img is not None and img.shape[:2] == (RND.RECORDING_SIZE, RND.RECORDING_SIZE):
            return path, "opencv", False
    rendered = render_baseline(session_dir)
    if rendered:
        return rendered, "opencv", False
    if found.get("snapshot"):
        # no raw matrix saved: the matplotlib snapshot is all there is (flagged in the UI/report)
        return found["snapshot"], "matplotlib", True
    raise FileNotFoundError("Spot Marching baseline not found (no baseline image or ADC matrix).")


def _foot_record(mask, area, base_area, valid_ratio, cal, with_points=True, pressure=None, foot=None,
                 contact_ratio=None):
    pct = 100.0 * area / base_area if base_area else float("nan")
    contact = CONTACT_RATIO if contact_ratio is None else contact_ratio
    rec = {"area_cm2": float(area), "area_pct": pct,
           "valid": bool(base_area and area >= valid_ratio * base_area),
           "stance": bool(base_area and area >= contact * base_area),
           "angle": None, "points": None}
    if rec["valid"] and with_points:
        pts = G.progression_points(mask, pressure)
        if pts is not None:
            rec["points"] = pts
            if pts["ok"]:
                rec["angle"] = G.progression_angle(pts["p1"], pts["p2"], foot)
    return rec


def analyse_baseline(session_dir, weight_kg, valid_ratio=VALID_RATIO):
    path, colormap, legacy = _baseline_image(session_dir)
    maps = P.compute_pressure_maps(path, weight_kg if weight_kg else 1.0, colormap=colormap)
    if maps is None:
        raise ValueError("The baseline heatmap has no contact pixels.")
    info = P.region_static_info(maps)
    cal = {"cm_per_px_x": maps["mat_width_cm"] / maps["width"], "cm_per_px_y": maps["mat_height_cm"] / maps["height"]}
    left, right = P.foot_masks(maps)
    feet = {}
    for foot, mask in (("left", left), ("right", right)):
        area = info["individual"][foot]["contact_area_cm2"]
        pts = G.progression_points(mask, maps["relative"])
        angle = G.progression_angle(pts["p1"], pts["p2"], foot) if pts and pts["ok"] else None
        length, width = G.foot_dimensions(mask, pts, cal["cm_per_px_x"], cal["cm_per_px_y"]) if pts else (None, None)
        feet[foot] = {"area_cm2": area, "points": pts, "angle": angle, "length_cm": length, "width_cm": width,
                      "stats": info["individual"][foot]}
        # v38.4: foot type (arch index) of the baseline, on the same axis as the length / width
        feet[foot].update(G.arch_indices(mask, pts, maps["relative"], cal["cm_per_px_x"], cal["cm_per_px_y"]) or
                          {"arch_index": None, "arch_index_pressure": None, "foot_type": None, "borderline": False})
    lp, rp = feet["left"]["points"], feet["right"]["points"]
    distance = (G.inner_border_distances(left, right, lp, rp, cal["cm_per_px_x"], cal["cm_per_px_y"])
                if lp and rp and lp["ok"] and rp["ok"] else None)
    combined = P.stats_from_pressure_maps(maps)
    return {
        "image": os.path.relpath(path, session_dir),
        "colormap": colormap,
        "legacy_render": legacy,
        "weight_kg": weight_kg,
        "area_cm2": {"left": feet["left"]["area_cm2"], "right": feet["right"]["area_cm2"]},
        "feet": feet,
        "combined": combined,
        "four_quadrant": info["4_quadrant"],
        "distance": distance,
        "load_split": P.left_right_split(maps),
    }, cal


def write_baseline_images(session_dir, weight_kg):
    """baseline_COP.png / _MAX.png (capture pipeline style) and _COP4Q.png of the baseline render."""
    path = os.path.join(session_dir, S.SPOT_BASELINE_IMAGE)
    if not os.path.isfile(path):
        return {}
    out = {}
    try:
        import cop_pipeline_2
        cop = os.path.join(session_dir, "baseline_COP.png")
        mx = os.path.join(session_dir, "baseline_MAX.png")
        cop_pipeline_2.process_image(path, cop, mx)
        out.update(cop=cop, max=mx)
    except Exception as exc:
        print(f"Baseline COP/MAX image failed: {exc}")
    try:
        import video_to_cop
        img = P.read_image(path)
        maps = P.compute_pressure_maps(path, weight_kg or 1.0, image=img)
        if img is not None and maps is not None:
            q = os.path.join(session_dir, "baseline_COP4Q.png")
            RND.write_image(q, video_to_cop.draw_quadrant_cops(img, maps))
            out["cop4q"] = q
    except Exception as exc:
        print(f"Baseline COP 4Q image failed: {exc}")
    return out


# ============================================================
# PER FRAME
# ============================================================

def _analyse_frame(args):
    i, path, t, weight, base_areas, valid_ratio, cal, contact_ratio = args
    maps = P.compute_pressure_maps(path, weight if weight else 1.0)
    rec = {"index": i, "frame": _frame_number(path, i), "time_s": float(t), "image": path,
           "left": None, "right": None, "both_valid": False, "distance": None}
    if maps is None:
        for foot in ("left", "right"):
            rec[foot] = _foot_record(None, 0.0, base_areas[foot], valid_ratio, cal, with_points=False,
                                     contact_ratio=contact_ratio)
        return rec
    individual = P.region_static_info(maps)["individual"]
    masks = dict(zip(("left", "right"), P.foot_masks(maps)))
    for foot in ("left", "right"):
        rec[foot] = _foot_record(masks[foot], individual[foot]["contact_area_cm2"], base_areas[foot], valid_ratio, cal,
                                 pressure=maps["relative"], foot=foot, contact_ratio=contact_ratio)
    lv, rv = rec["left"], rec["right"]
    rec["both_valid"] = bool(lv["valid"] and rv["valid"])
    if rec["both_valid"] and lv["points"] and rv["points"] and lv["points"]["ok"] and rv["points"]["ok"]:
        rec["distance"] = G.inner_border_distances(masks["left"], masks["right"], lv["points"], rv["points"],
                                                   cal["cm_per_px_x"], cal["cm_per_px_y"])
    return rec


def _durations(records, foot):
    """Stance / swing totals and mean complete-phase durations for one eye."""
    if not records:
        return {"stance_pct": None, "swing_pct": None, "stance_s": None, "swing_s": None,
                "stance_phase_s": None, "swing_phase_s": None, "stance_phases": 0, "swing_phases": 0}
    t = np.asarray([r["time_s"] for r in records], float)
    stance = np.asarray([bool(r[foot]["stance"]) for r in records], bool)
    dt = np.diff(t)
    step = float(np.median(dt)) if dt.size else 0.0
    dt = np.r_[dt, step]
    stance_s = float(dt[stance].sum())
    swing_s = float(dt[~stance].sum())
    total = stance_s + swing_s
    # contiguous runs
    runs = []
    start = 0
    for i in range(1, len(stance) + 1):
        if i == len(stance) or stance[i] != stance[start]:
            runs.append((bool(stance[start]), float(dt[start:i].sum())))
            start = i
    inner = runs[1:-1]
    st = [d for s, d in inner if s]
    sw = [d for s, d in inner if not s]
    return {"stance_pct": 100.0 * stance_s / total if total else None,
            "swing_pct": 100.0 * swing_s / total if total else None,
            "stance_s": stance_s, "swing_s": swing_s,
            "stance_phase_s": float(np.mean(st)) if st else None,
            "swing_phase_s": float(np.mean(sw)) if sw else None,
            "stance_phases": len(st), "swing_phases": len(sw)}


def _pool_durations(parts):
    st = sum((p["stance_s"] or 0.0) for p in parts)
    sw = sum((p["swing_s"] or 0.0) for p in parts)
    total = st + sw
    n_st = sum(p["stance_phases"] for p in parts)
    n_sw = sum(p["swing_phases"] for p in parts)
    mean_st = (sum((p["stance_phase_s"] or 0.0) * p["stance_phases"] for p in parts) / n_st) if n_st else None
    mean_sw = (sum((p["swing_phase_s"] or 0.0) * p["swing_phases"] for p in parts) / n_sw) if n_sw else None
    return {"stance_pct": 100.0 * st / total if total else None, "swing_pct": 100.0 * sw / total if total else None,
            "stance_s": st, "swing_s": sw, "stance_phase_s": mean_st, "swing_phase_s": mean_sw,
            "stance_phases": n_st, "swing_phases": n_sw}


def summarise(eyes):
    """Angle / distance / stance-swing statistics from the per-frame records."""
    out = {"angle": {}, "distance": {}, "stance_swing": {}, "valid_frames": {}}
    for foot in ("left", "right"):
        per = {eye: [r[foot]["angle"] for r in eyes[eye]["frames"] if r[foot]["valid"] and _finite(r[foot]["angle"])]
               for eye in EYES}
        out["angle"][foot] = {"all": _stats(per["open"] + per["closed"]),
                              "open": _stats(per["open"]), "closed": _stats(per["closed"])}
        out["valid_frames"][foot] = {eye: [r["frame"] for r in eyes[eye]["frames"]
                                           if r[foot]["valid"] and _finite(r[foot]["angle"])] for eye in EYES}
        parts = {eye: _durations(eyes[eye]["frames"], foot) for eye in EYES}
        out["stance_swing"][foot] = dict(parts, all=_pool_durations([parts[e] for e in EYES if eyes[e]["frames"]]))
    for key in ("forefoot", "hindfoot", "overall"):
        per = {eye: [r["distance"][f"{key}_cm"] for r in eyes[eye]["frames"] if r.get("distance")] for eye in EYES}
        out["distance"][key] = {"all": _dist_stats(per["open"] + per["closed"]),
                                "open": _dist_stats(per["open"]), "closed": _dist_stats(per["closed"])}
    out["valid_frames"]["both"] = {eye: [r["frame"] for r in eyes[eye]["frames"] if r.get("distance")] for eye in EYES}
    return out


def _dist_stats(values):
    s = _stats(values)
    return {"mean": s["avg"], "sd": s["sd"], "min": s["min"], "max": s["max"], "n": s["n"]}


# ============================================================
# ANGLE FRAME IMAGES
# ============================================================

def _angle_frame_job(args):
    """One frame -> its annotated JPEG (module level so a worker process can run it)."""
    eye, r, src, out, valid_ratio, session_dir = args
    img = P.read_image(src)
    if img is None:
        return None
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    drawn = G.draw_angle_overlay(img, r, EYE_LABEL[eye], valid_ratio, factor=2)
    ok, buf = cv2.imencode(".jpg", drawn, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return None
    buf.tofile(str(out))
    return {"eye": eye, "frame": r["frame"], "path": os.path.relpath(out, session_dir)}


def write_angle_frames(session_dir, result, progress=None):
    """Angle_Frames/<Open|Closed>/frame_NNNNN.jpg for every frame with at least one valid foot angle.

    The frames are drawn on worker processes (core/parallel.py); the index keeps the frame order.
    """
    root = Path(session_dir) / ANGLE_FRAME_DIR
    jobs = []
    for eye in EYES:
        for r in result["eyes"][eye]["frames"]:
            if any(r[f]["valid"] and _finite(r[f]["angle"]) for f in ("left", "right")):
                out = root / ("Open" if eye == "open" else "Closed") / f"frame_{int(r['frame']):05d}.jpg"
                jobs.append((eye, r, os.path.join(session_dir, r["image"]), str(out), result["valid_ratio"], str(session_dir)))

    def report(done, total):
        if progress and (done % 10 == 0 or done == total):
            progress(done, total, "Angle frames")

    if progress:                                   # v38.2: the step starts now (Data Processing's one progress bar)
        progress(0, max(len(jobs), 1), "Angle frames")
    entries = parallel.map_ordered(_angle_frame_job, jobs, progress=report)
    return [e for e in entries if e is not None]


# ============================================================
# MAIN
# ============================================================

_LOCKS = {}
_LOCKS_GUARD = threading.Lock()


def _session_lock(session_dir):
    """One lock per session folder: two analyses of the same folder never run at the same time."""
    key = os.path.normcase(os.path.abspath(str(session_dir)))
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(key, threading.Lock())


def analyze_session(session_dir, weight_kg=None, valid_ratio=None, progress=None, write_images=True, workers=None):
    """Analyse one Spot Marching session folder and save spot_marching_analysis.json. Returns the result dict."""
    with _session_lock(session_dir):
        return _analyze(session_dir, weight_kg, valid_ratio, progress, write_images, workers)


def _analyze(session_dir, weight_kg, valid_ratio, progress, write_images, workers):
    session_dir = os.path.abspath(str(session_dir))
    if valid_ratio is None:
        valid_ratio = configured_valid_ratio()
    contact_ratio = configured_contact_ratio()
    info = S.read_session_info(session_dir)
    if weight_kg is None:
        weight_kg = info.get("weight_kg")

    def step(done, total, text):
        if progress:
            try:
                progress(done, total, text)
            except TypeError:
                progress(done, total)

    baseline, cal = analyse_baseline(session_dir, weight_kg, valid_ratio)
    base_areas = baseline["area_cm2"]
    if write_images:
        baseline["images"] = {k: os.path.relpath(v, session_dir) for k, v in write_baseline_images(session_dir, weight_kg).items()}

    # Every frame of BOTH eye phases is analysed in one pass on a pool of worker processes
    # (core/parallel.py). _analyse_frame is the same function as before, the results come back
    # in frame order, so the numbers are identical to the old serial / threaded run.
    eyes = {}
    per_eye = {}
    jobs = []
    for eye in EYES:
        paths = _frame_paths(session_dir, eye)
        times = _recording_times(session_dir, eye, len(paths))
        per_eye[eye] = (paths, times)
        jobs.extend((i, p, times[i] if i < len(times) else i * 0.05, weight_kg, base_areas, valid_ratio, cal,
                     contact_ratio)
                    for i, p in enumerate(paths))
    total = len(jobs)

    def frame_progress(done, _total):
        if done % 10 == 0 or done == total:
            step(done, max(total, 1), "Spot Marching frames")

    if workers == 1:
        records = parallel.map_ordered(_analyse_frame, jobs, progress=frame_progress, mode="serial")
    else:
        records = parallel.map_ordered(_analyse_frame, jobs, progress=frame_progress, min_parallel=8)
    cursor = 0
    for eye in EYES:
        paths, times = per_eye[eye]
        frames = []
        for rec in records[cursor:cursor + len(paths)]:
            rec["image"] = os.path.relpath(rec["image"], session_dir)
            frames.append(rec)
        cursor += len(paths)
        duration = float(times[-1] - times[0]) if len(times) > 1 else 0.0
        eyes[eye] = {"frames": frames, "count": len(frames), "duration_s": duration,
                     "fps": (len(frames) - 1) / duration if duration > 0 else None}

    result = {
        "version": ANALYSIS_VERSION,
        "created": datetime.now().isoformat(timespec="seconds"),
        "valid_ratio": float(valid_ratio),
        "contact_ratio": float(contact_ratio),
        "baseline_source": baseline_source(session_dir),
        "angle_method": {"name": G.ANGLE_METHOD, "fore_zone": G.FORE_ZONE, "hind_zone": G.HIND_ZONE,
                         "contour_level": G.CONTOUR_LEVEL, "min_contour_share": G.MIN_CONTOUR_SHARE},
        "adc_threshold": RND.session_adc_threshold(session_dir),
        "angle_convention": G.ANGLE_SIGN_NOTE,
        "calibration": dict(cal, mat_width_cm=P.MAT_WIDTH_CM, mat_height_cm=P.MAT_HEIGHT_CM),
        "subject": info.get("name"),
        "weight_kg": weight_kg,
        "baseline": baseline,
        "eyes": eyes,
    }
    result["summary"] = summarise(eyes)
    if write_images:
        result["angle_frames"] = write_angle_frames(session_dir, result, progress=step)
    with open(os.path.join(session_dir, S.SPOT_ANALYSIS_JSON), "w", encoding="utf-8") as f:
        json.dump(_clean(result), f, indent=1)
    return load_analysis(session_dir)


def load_analysis(session_dir):
    """The saved analysis (None if missing or written by an older version)."""
    path = os.path.join(session_dir, S.SPOT_ANALYSIS_JSON)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return None
    if int(data.get("version", 0) or 0) != ANALYSIS_VERSION:
        return None
    return data


def load_or_analyze(session_dir, progress=None):
    """Saved analysis, or analyse now (once - a second caller waits and then reads the saved file)."""
    data = load_analysis(session_dir)
    if data is not None:
        return data
    with _session_lock(session_dir):
        data = load_analysis(session_dir)
        if data is not None:
            return data
        return _analyze(session_dir, None, None, progress, True, None)


def prepare_angle_data(session_dir):
    """Backwards-compatible name (v21-v25)."""
    return analyze_session(session_dir)
