"""
core/spot_features.py  -  v38.16 Spot Marching Predictor features

The Predictor's training table (Predictor_Reference_Data/extracted_all_combined_metrics.csv) has one row per
Spot Marching REPORT: its File_Name column is the report's file name ("<subject>_<dd-mm-yyyy>_<hh-mm>_report.pdf",
pdf_report_generator.report_file_name) and its 42 feature columns are numbers printed in that report. So the
exact mapping from a session to a training row is: compute what the Spot Marching report prints
(standing_balance_report.build_story), with the same helper functions, the same Settings and the same decimals.

    Column                                         Spot Marching report (section)                 printed as
    Static Hindfoot/Forefoot Left/Right - Avg / Max   2B Pressure Distribution, "Static (baseline)"
                                                      Q3 / Q1 = left hind / fore, Q4 / Q2 = right   g/cm², 2 dec
    Fore-to-Hindfoot Pressure Ratio (L / R)        forefoot avg / hindfoot avg of those cells    3 dec
    Bilateral Weight Distribution Asymmetry (%)    2B parameter table, Eyes Open: |left - right|  2 dec
    Anterior / Posterior Weight Distribution - EO  2B parameter table, Eyes Open, Both            2 dec
    Foot Length / Width (L / R)                    2C Foot Metrics (static baseline)              1 dec
    Contact / Insole Ratio (%)                     2C Foot Metrics, Both column                   1 dec
    Cavanagh-Rodgers Arch Index (L / R)            2C Foot Metrics, "Foot type (arch index)"      2 dec
    Total Force - Both (N)                         2C Foot Metrics                                2 dec
    Force Asymmetry Index, Bilateral Force Asym.   |F left - F right| / (F left + F right) x 100  2 dec
    Average / Maximum Pressure - Both (kPa, g/cm²), Static Average / Maximum Pressure (kPa)
                                                   2C Foot Metrics, Both column                   2 dec
    Sway Ellipse Area - EO / EC                    3C Sway Metrics, 95 % ellipse                  1 dec
    Romberg Ratio (Sway Area EC/EO)                3C Sway Metrics, EC/EO of the 95 % ellipse     2 dec
    Mean Sway Velocity - EO / EC, Romberg (Velocity EC/EO)   3C Sway Metrics                      2 dec
    Total Sway Path Length - Eyes Closed           3C Sway Metrics, path length                   1 dec
    Foot Progression Angle - L / R                 4A average angle (size; see below)             2 dec
    Foot Progression Angle Asymmetry               |left - right|                                 2 dec
    Inter-Foot Distance - Forefoot / Hindfoot      4B the distance table (the printed frame)      2 dec
    Stance Phase Duration Asymmetry (%)            4C |left stance % - right stance %|            1 dec

How these were confirmed: every derived column of the 273 training rows is reproduced by the rule above (fore /
hind ratios, |L - R| asymmetries, the duplicated kPa columns, Romberg ratios = EC / EO, anterior + posterior =
100 %), and tests/test_v38_16_predictor.py prints a real report of a session and checks that each feature is
the number printed in that PDF. The training table holds the SIZE of the foot progression angle (no value
below zero among its 504 angles although several are under 1°), so the angles are used without their sign
here too - the sign (toe-out + / toe-in -) stays in the report and the Spot Marching views.

Processed data: the numbers come from the processed session (frames, CG / Static Info of the Postural test,
spot_marching_analysis.json) exactly like the report. extract(..., process=True) processes a session that
has only its raw recording first (core/processing.process_session, the same run as Data Processing).
"""

import math
import os

import numpy as np

from core import sessions as S

# ---- the 42 features, in the training table's column order
FEATURES = (
    "Static Hindfoot Left - Avg Pressure (g/cm²)",
    "Static Hindfoot Left - Max Pressure (g/cm²)",
    "Static Hindfoot Right - Avg Pressure (g/cm²)",
    "Static Hindfoot Right - Max Pressure (g/cm²)",
    "Static Forefoot Left - Avg Pressure (g/cm²)",
    "Static Forefoot Left - Max Pressure (g/cm²)",
    "Static Forefoot Right - Avg Pressure (g/cm²)",
    "Static Forefoot Right - Max Pressure (g/cm²)",
    "Fore-to-Hindfoot Pressure Ratio (Left)",
    "Fore-to-Hindfoot Pressure Ratio (Right)",
    "Bilateral Weight Distribution Asymmetry (%)",
    "Anterior Weight Distribution - Eyes Open (%)",
    "Posterior Weight Distribution - Eyes Open (%)",
    "Foot Length - Left (cm)",
    "Foot Length - Right (cm)",
    "Foot Width - Left (cm)",
    "Foot Width - Right (cm)",
    "Contact / Insole Ratio (%)",
    "Cavanagh-Rodgers Arch Index (Left)",
    "Cavanagh-Rodgers Arch Index (Right)",
    "Total Force - Both (N)",
    "Force Asymmetry Index (%)",
    "Bilateral Force Asymmetry Index (%)",
    "Average Pressure - Both (kPa)",
    "Static Average Pressure (kPa)",
    "Maximum Pressure - Both (kPa)",
    "Static Maximum Pressure (kPa)",
    "Average Pressure - Both (g/cm²)",
    "Maximum Pressure - Both (g/cm²)",
    "Sway Ellipse Area - Eyes Open (mm²)",
    "Sway Ellipse Area - Eyes Closed (mm²)",
    "Romberg Ratio (Sway Area EC/EO)",
    "Mean Sway Velocity - Eyes Open (mm/s)",
    "Mean Sway Velocity - Eyes Closed (mm/s)",
    "Romberg Ratio (Velocity EC/EO)",
    "Total Sway Path Length - Eyes Closed (mm)",
    "Foot Progression Angle - Left (deg)",
    "Foot Progression Angle - Right (deg)",
    "Foot Progression Angle Asymmetry (deg)",
    "Inter-Foot Distance - Forefoot (cm)",
    "Inter-Foot Distance - Hindfoot (cm)",
    "Stance Phase Duration Asymmetry (%)",
)

# the training table's other columns: identifiers / label, never model inputs
ID_COLUMNS = ("File_Name", "Name", "Foot_Condition", "Group")

# short "where it comes from" texts (documentation, CSV export)
SOURCES = {
    "Static Hindfoot Left - Avg Pressure (g/cm²)": "Report 2B · Static baseline · left hind foot (Q3) average",
    "Static Hindfoot Left - Max Pressure (g/cm²)": "Report 2B · Static baseline · left hind foot (Q3) maximum",
    "Static Hindfoot Right - Avg Pressure (g/cm²)": "Report 2B · Static baseline · right hind foot (Q4) average",
    "Static Hindfoot Right - Max Pressure (g/cm²)": "Report 2B · Static baseline · right hind foot (Q4) maximum",
    "Static Forefoot Left - Avg Pressure (g/cm²)": "Report 2B · Static baseline · left forefoot (Q1) average",
    "Static Forefoot Left - Max Pressure (g/cm²)": "Report 2B · Static baseline · left forefoot (Q1) maximum",
    "Static Forefoot Right - Avg Pressure (g/cm²)": "Report 2B · Static baseline · right forefoot (Q2) average",
    "Static Forefoot Right - Max Pressure (g/cm²)": "Report 2B · Static baseline · right forefoot (Q2) maximum",
    "Fore-to-Hindfoot Pressure Ratio (Left)": "Left forefoot average / left hind foot average",
    "Fore-to-Hindfoot Pressure Ratio (Right)": "Right forefoot average / right hind foot average",
    "Bilateral Weight Distribution Asymmetry (%)": "Report 2B · Eyes Open · |left − right| bilateral weight",
    "Anterior Weight Distribution - Eyes Open (%)": "Report 2B · Eyes Open · anterior weight, both feet",
    "Posterior Weight Distribution - Eyes Open (%)": "Report 2B · Eyes Open · posterior weight, both feet",
    "Foot Length - Left (cm)": "Report 2C Foot Metrics · left length",
    "Foot Length - Right (cm)": "Report 2C Foot Metrics · right length",
    "Foot Width - Left (cm)": "Report 2C Foot Metrics · left width",
    "Foot Width - Right (cm)": "Report 2C Foot Metrics · right width",
    "Contact / Insole Ratio (%)": "Report 2C Foot Metrics · contact / insole, both feet",
    "Cavanagh-Rodgers Arch Index (Left)": "Report 2C Foot Metrics · left arch index",
    "Cavanagh-Rodgers Arch Index (Right)": "Report 2C Foot Metrics · right arch index",
    "Total Force - Both (N)": "Report 2C Foot Metrics · total force, both feet",
    "Force Asymmetry Index (%)": "|left − right force| / (left + right) × 100",
    "Bilateral Force Asymmetry Index (%)": "Same as Force Asymmetry Index (the table has both)",
    "Average Pressure - Both (kPa)": "Report 2C Foot Metrics · average pressure, both (kPa)",
    "Static Average Pressure (kPa)": "Same as Average Pressure - Both (kPa)",
    "Maximum Pressure - Both (kPa)": "Report 2C Foot Metrics · maximum pressure, both (kPa)",
    "Static Maximum Pressure (kPa)": "Same as Maximum Pressure - Both (kPa)",
    "Average Pressure - Both (g/cm²)": "Report 2C Foot Metrics · average pressure, both (g/cm²)",
    "Maximum Pressure - Both (g/cm²)": "Report 2C Foot Metrics · maximum pressure, both (g/cm²)",
    "Sway Ellipse Area - Eyes Open (mm²)": "Report 3C Sway Metrics · 95 % ellipse, eyes open",
    "Sway Ellipse Area - Eyes Closed (mm²)": "Report 3C Sway Metrics · 95 % ellipse, eyes closed",
    "Romberg Ratio (Sway Area EC/EO)": "Report 3C Sway Metrics · ellipse EC/EO",
    "Mean Sway Velocity - Eyes Open (mm/s)": "Report 3C Sway Metrics · mean velocity, eyes open",
    "Mean Sway Velocity - Eyes Closed (mm/s)": "Report 3C Sway Metrics · mean velocity, eyes closed",
    "Romberg Ratio (Velocity EC/EO)": "Report 3C Sway Metrics · velocity EC/EO",
    "Total Sway Path Length - Eyes Closed (mm)": "Report 3C Sway Metrics · path length, eyes closed",
    "Foot Progression Angle - Left (deg)": "Report 4A · left average angle (size)",
    "Foot Progression Angle - Right (deg)": "Report 4A · right average angle (size)",
    "Foot Progression Angle Asymmetry (deg)": "|left − right| progression angle",
    "Inter-Foot Distance - Forefoot (cm)": "Report 4B · forefoot distance of the printed frame",
    "Inter-Foot Distance - Hindfoot (cm)": "Report 4B · hind foot distance of the printed frame",
    "Stance Phase Duration Asymmetry (%)": "Report 4C · |left − right| stance %",
}

# feature groups that need the Postural test of the Spot Marching session
POSTURAL_FEATURES = (
    "Bilateral Weight Distribution Asymmetry (%)", "Anterior Weight Distribution - Eyes Open (%)",
    "Posterior Weight Distribution - Eyes Open (%)", "Sway Ellipse Area - Eyes Open (mm²)",
    "Sway Ellipse Area - Eyes Closed (mm²)", "Romberg Ratio (Sway Area EC/EO)",
    "Mean Sway Velocity - Eyes Open (mm/s)", "Mean Sway Velocity - Eyes Closed (mm/s)",
    "Romberg Ratio (Velocity EC/EO)", "Total Sway Path Length - Eyes Closed (mm)",
)


class NotProcessed(Exception):
    """The session has no (complete) processed data and processing was not allowed."""


# ============================================================
# SMALL HELPERS
# ============================================================

def _num(v):
    """float, or None for missing / not finite."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _r(v, d):
    """The value as the report prints it (f"{v:.{d}f}") - the training table was read from that text."""
    f = _num(v)
    return None if f is None else float(f"{f:.{d}f}")


def _ratio(a, b, d):
    a, b = _num(a), _num(b)
    if a is None or b is None or b == 0:
        return None
    return _r(a / b, d)


def _absdiff(a, b, d):
    a, b = _num(a), _num(b)
    return None if a is None or b is None else _r(abs(a - b), d)


def _setting(key, default):
    try:
        import app_settings
        value = app_settings.get(key)
    except Exception:
        value = None
    return default if value is None else value


def area_threshold():
    """Foot Metrics Area threshold (ADC) = Settings -> Report, as a report printed with the dialog's default."""
    try:
        return float(max(1, min(1023, int(_setting("report_contact_threshold", 100)))))
    except (TypeError, ValueError):
        return 100.0


# ============================================================
# PROCESSED DATA
# ============================================================

def processed_state(path):
    """("processed" | "partial" | "none" | "missing", text) for a Spot Marching session folder."""
    from core import processing as PR
    if not path or not os.path.isdir(str(path)):
        return "missing", "The session folder was not found."
    try:
        status = PR.session_status(path, "spot_marching")
    except Exception as exc:
        return "none", f"The session could not be checked ({exc})."
    if status.state == "processed":
        return "processed", "Processed data is complete."
    if status.state == "partial":
        return "partial", "Processing of this session did not finish."
    if not status.can_process and status.reason:
        return "none", status.reason
    return "none", "The session has not been processed yet."


def needs_processing(path):
    return processed_state(path)[0] != "processed"


def process(path, progress=None, cancel=None, temporary=False):
    """Make the processed data with the app's own pipeline (= Data Processing -> Process)."""
    from core import processing as PR
    return PR.process_session(path, "spot_marching", temporary=temporary, progress=progress, cancel=cancel)


# ============================================================
# THE REPORT'S NUMBERS
# ============================================================

def _mid_open_matrix(postural_path):
    """The middle eyes-open matrix of the Postural test (standing_balance_report._mid_matrix, without its cache)."""
    from core import processing as PR
    if not postural_path:
        return None
    try:
        csv_path = S.find_continuous_csv(postural_path, "open")
        mats = PR.read_continuous_recording(csv_path)[1] if csv_path else []
    except Exception:
        mats = []
    return np.asarray(mats[len(mats) // 2], float) if mats else None


def report_values(path, spot=None):
    """Everything the Spot Marching report prints that a feature uses, unrounded, plus notes about the sources.

    `spot` = the session's analysis when the caller has it already (spot_marching_module.load_or_analyze)."""
    import spot_marching_module as SM
    import standing_balance_report as SBR
    from core import sway as SW

    path = os.path.abspath(str(path))
    spot = spot or SM.load_or_analyze(path)
    info = S.read_session_info(path)
    b = spot["baseline"]
    sub = S.spot_postural_path(path)
    post = SBR.collect_postural(sub, "g/cm2", None)
    notes = []

    # 2B quadrants of the static baseline (g/cm²): Q1 left fore, Q2 right fore, Q3 left hind, Q4 right hind
    four = b.get("four_quadrant") or {}

    def q(name, key):
        return _num((four.get(name) or {}).get(key))

    quadrants = {(region, side, stat): q(name, f"{'average' if stat == 'avg' else 'maximum'}_pressure(g/cm2)")
                 for name, region, side in (("Q3", "hind", "left"), ("Q4", "hind", "right"),
                                            ("Q1", "fore", "left"), ("Q2", "fore", "right"))
                 for stat in ("avg", "max")}

    # 2B parameter table, Eyes Open group
    eo = (post or {}).get("params", {}).get("open") or {}
    if post is None:
        notes.append("No Postural test in this session: weight distribution and sway features are missing.")

    # 2C Foot Metrics - static baseline; contact area & foot type from one raw frame, as the report
    base_feet = {f: dict(b["feet"][f]) for f in ("left", "right")}
    if any(base_feet[f].get("arch_index") is None for f in base_feet):
        try:                                           # analyses made before v38.4 stored no foot type
            base_img, base_cmap, _legacy = SM._baseline_image(path)
            fa_base = SBR.foot_analysis(base_img, spot.get("weight_kg") or info.get("weight_kg"),
                                        colormap=base_cmap) or {}
            for f in base_feet:
                base_feet[f].update({k: (fa_base.get("feet") or {}).get(f, {}).get(k) for k in SBR.FOOT_TYPE_KEYS})
        except Exception:
            pass
    contact_matrix, contact_dir, contact_from = _mid_open_matrix(sub), sub, "the middle frame of the Postural test (eyes open)"
    if contact_matrix is None:
        contact_matrix = SBR._adc_file(S.find_spot_baseline(path).get("adc"))
        contact_dir, contact_from = None, "the baseline frame"
    threshold = area_threshold()
    try:
        contact = SBR.contact_areas(contact_matrix, threshold=threshold, session_dir=contact_dir or path)
    except Exception as exc:
        contact = None
        notes.append(f"Contact area could not be measured ({exc}).")
    shoe = info.get("shoe_size")
    insole = SBR.insole_area(shoe)
    if not insole:
        notes.append("No usable shoe size in the session details: Contact / Insole Ratio is missing.")
    area, _ins, pct = SBR._area_row_values(contact, base_feet, b.get("combined") or {}, insole)
    arch = {f: _num(SBR._foot_type_of(contact, base_feet, f).get("arch_index")) for f in ("left", "right")}
    comb = b.get("combined") or {}
    force = {f: _num((base_feet[f].get("stats") or {}).get("total_force_N")) for f in ("left", "right")}

    # 3C Sway Metrics
    so = (post or {}).get("sway", {}).get("open") or {}
    sc = (post or {}).get("sway", {}).get("close") or {}

    # 4 Spot Marching
    sm = spot["summary"]
    angle = {f: _num(sm["angle"][f]["all"].get("avg")) for f in ("left", "right")}
    d = sm["distance"]
    pick = SBR.pick_distance_frame(spot)
    dval = pick[1]["distance"] if pick else None
    fore = dval["forefoot_cm"] if dval else d["forefoot"]["all"]["mean"]
    hind = dval["hindfoot_cm"] if dval else d["hindfoot"]["all"]["mean"]
    stance = {f: _num(sm["stance_swing"][f]["all"].get("stance_pct")) for f in ("left", "right")}

    return {
        "path": path, "info": info, "spot": spot, "post": post, "quadrants": quadrants,
        "eyes_open_params": eo, "base_feet": base_feet, "combined": comb, "force": force,
        "contact": contact, "contact_from": contact_from, "area_threshold": threshold, "shoe_size": shoe,
        "insole_cm2": insole, "contact_area_cm2": area, "contact_insole_pct": pct, "arch_index": arch,
        "sway_open": so, "sway_closed": sc, "romberg_area": SW.romberg(so.get("ellipse95_area_mm2"),
                                                                     sc.get("ellipse95_area_mm2")),
        "romberg_velocity": SW.romberg(so.get("mean_velocity_mm_s"), sc.get("mean_velocity_mm_s")),
        "angle": angle, "angle_n": {f: sm["angle"][f]["all"].get("n") for f in ("left", "right")},
        "distance": {"forefoot": _num(fore), "hindfoot": _num(hind)},
        "distance_frame": ({"eye": pick[0], "frame": pick[1].get("frame")} if pick else None),
        "stance_pct": stance, "notes": notes,
    }


def features_from_values(v):
    """The 42 features from report_values(), rounded the way the report prints them (None = missing)."""
    qd = v["quadrants"]
    f = {}
    for region, title in (("hind", "Hindfoot"), ("fore", "Forefoot")):
        for side in ("left", "right"):
            for stat, word in (("avg", "Avg"), ("max", "Max")):
                f[f"Static {title} {side.title()} - {word} Pressure (g/cm²)"] = _r(qd[(region, side, stat)], 2)
    for side in ("Left", "Right"):
        f[f"Fore-to-Hindfoot Pressure Ratio ({side})"] = _ratio(f[f"Static Forefoot {side} - Avg Pressure (g/cm²)"],
                                                               f[f"Static Hindfoot {side} - Avg Pressure (g/cm²)"], 3)
    eo = v["eyes_open_params"]
    bil = eo.get("bilateral") or {}
    f["Bilateral Weight Distribution Asymmetry (%)"] = _absdiff(_r(bil.get("left"), 2), _r(bil.get("right"), 2), 2)
    f["Anterior Weight Distribution - Eyes Open (%)"] = _r((eo.get("anterior") or {}).get("both"), 2)
    f["Posterior Weight Distribution - Eyes Open (%)"] = _r((eo.get("posterior") or {}).get("both"), 2)
    feet = v["base_feet"]
    for side in ("left", "right"):
        f[f"Foot Length - {side.title()} (cm)"] = _r(feet[side].get("length_cm"), 1)
    for side in ("left", "right"):
        f[f"Foot Width - {side.title()} (cm)"] = _r(feet[side].get("width_cm"), 1)
    f["Contact / Insole Ratio (%)"] = _r(v["contact_insole_pct"][2], 1)
    for side in ("left", "right"):
        f[f"Cavanagh-Rodgers Arch Index ({side.title()})"] = _r(v["arch_index"][side], 2)
    comb = v["combined"]
    f["Total Force - Both (N)"] = _r(comb.get("total_force_N"), 2)
    fl, fr = _r(v["force"]["left"], 2), _r(v["force"]["right"], 2)
    asym = _r(abs(fl - fr) / (fl + fr) * 100.0, 2) if fl is not None and fr is not None and fl + fr > 0 else None
    f["Force Asymmetry Index (%)"] = asym
    f["Bilateral Force Asymmetry Index (%)"] = asym
    f["Average Pressure - Both (kPa)"] = _r(comb.get("average_pressure(kpa)"), 2)
    f["Static Average Pressure (kPa)"] = f["Average Pressure - Both (kPa)"]
    f["Maximum Pressure - Both (kPa)"] = _r(comb.get("maximum_pressure(kpa)"), 2)
    f["Static Maximum Pressure (kPa)"] = f["Maximum Pressure - Both (kPa)"]
    f["Average Pressure - Both (g/cm²)"] = _r(comb.get("average_pressure(g/cm2)"), 2)
    f["Maximum Pressure - Both (g/cm²)"] = _r(comb.get("maximum_pressure(g/cm2)"), 2)
    so, sc = v["sway_open"], v["sway_closed"]
    f["Sway Ellipse Area - Eyes Open (mm²)"] = _r(so.get("ellipse95_area_mm2"), 1)
    f["Sway Ellipse Area - Eyes Closed (mm²)"] = _r(sc.get("ellipse95_area_mm2"), 1)
    f["Romberg Ratio (Sway Area EC/EO)"] = _r(v["romberg_area"], 2)
    f["Mean Sway Velocity - Eyes Open (mm/s)"] = _r(so.get("mean_velocity_mm_s"), 2)
    f["Mean Sway Velocity - Eyes Closed (mm/s)"] = _r(sc.get("mean_velocity_mm_s"), 2)
    f["Romberg Ratio (Velocity EC/EO)"] = _r(v["romberg_velocity"], 2)
    f["Total Sway Path Length - Eyes Closed (mm)"] = _r(sc.get("path_length_mm"), 1)
    al = _r(abs(v["angle"]["left"]), 2) if v["angle"]["left"] is not None else None
    ar = _r(abs(v["angle"]["right"]), 2) if v["angle"]["right"] is not None else None
    f["Foot Progression Angle - Left (deg)"] = al
    f["Foot Progression Angle - Right (deg)"] = ar
    f["Foot Progression Angle Asymmetry (deg)"] = _absdiff(al, ar, 2)
    f["Inter-Foot Distance - Forefoot (cm)"] = _r(v["distance"]["forefoot"], 2)
    f["Inter-Foot Distance - Hindfoot (cm)"] = _r(v["distance"]["hindfoot"], 2)
    f["Stance Phase Duration Asymmetry (%)"] = _absdiff(_r(v["stance_pct"]["left"], 1),
                                                        _r(v["stance_pct"]["right"], 1), 1)
    return {name: f.get(name) for name in FEATURES}


def extract(path, spot=None, process_if_needed=False, progress=None, cancel=None):
    """The 42 Predictor features of one Spot Marching session folder.

    Returns {"features": {name: value or None}, "missing": [names], "notes": [...], "processed_now": bool,
             "subject", "session", "weight_kg", "shoe_size", "insole_cm2", "area_threshold", "contact_from"}.
    Raises NotProcessed when the session has no complete processed data and process_if_needed is False.
    """
    path = os.path.abspath(str(path))
    processed_now = False
    if spot is None:
        state, text = processed_state(path)
        if state == "missing":
            raise FileNotFoundError(text)
        if state != "processed":
            if not process_if_needed:
                raise NotProcessed(text)
            process(path, progress=progress, cancel=cancel)
            processed_now = True
    v = report_values(path, spot=spot)
    feats = features_from_values(v)
    missing = [k for k, val in feats.items() if val is None]
    info = v["info"]
    from core import arthritis_features as AF        # 1.3: the 38 inputs of the built-in arthritis model
    return {
        "features": feats, "missing": missing, "notes": list(v["notes"]), "processed_now": processed_now,
        "report_features": AF.features_from_values(v),
        "subject": info.get("name") or v["spot"].get("subject"), "session": os.path.basename(path),
        "path": path, "weight_kg": v["spot"].get("weight_kg") or info.get("weight_kg"),
        "shoe_size": v["shoe_size"], "insole_cm2": v["insole_cm2"], "area_threshold": v["area_threshold"],
        "contact_from": v["contact_from"], "distance_frame": v["distance_frame"], "angle_n": v["angle_n"],
        "baseline_source": (v["spot"].get("baseline_source") or {}).get("source", "static"),
        "analysis_version": v["spot"].get("version"),
    }
