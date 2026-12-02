"""
core/arthritis_features.py  -  Plantar Pose Analysis 1.3: the 38 inputs of the built-in arthritis model

The model (core/arthritis_model.py) was trained on numbers read off printed Spot Marching reports by the
colleague's pipelineparameterextraction.py, plus Age and Calculated_BMI from the session details. A session's
inputs are therefore what its report prints, computed with the report's own code (core/spot_features.
report_values) and rounded the way the report prints them - the same approach as the 42 Spot Marching features.

    Input                                   Spot Marching report                                 printed as
    Static_{Hind|Fore}foot_{Left|Right}_{Avg|Max}_Pr_gcm2
                                            2B Pressure Distribution, "Static (baseline)" row     g/cm², 2 dec
    Bilateral_Weight_Dist_{EO|EC}_{Left|Right}_%   2B parameter table, Eyes Open / Eyes Closed   2 dec
    Bilateral_Weight_Asymmetry_EO_%         |EO left - EO right| of the printed values           2 dec
    {Anterior|Posterior}_Weight_Dist_{EO|EC}_{Left|Right|Both}_%   2B parameter table            2 dec
    Total_Force_{Left|Right|Both}_N         2C Foot Metrics, Total force                         2 dec
    Avg_Pressure_{Left|Right}_kPa, Static_Avg_Pressure_Both_kPa   2C Foot Metrics (kPa)         2 dec
    Max_Pressure_{Left|Right}_kPa, Static_Max_Pressure_Both_kPa   2C Foot Metrics (kPa)         2 dec
    Sway_Ellipse_Area_{EO|EC}_mm2           3C Sway Metrics, Area, 95 % ellipse                  1 dec
    Age                                     session details (Data Collection): the number typed
    Calculated_BMI                          weight / height² from the session details, 2 dec; a height
                                            under 10 is in feet (x 30.48), as in the colleague's script

The units are the model's own (g/cm², kPa) whatever unit the app shows: the report and the views may print
N/m² (Settings -> pressure unit) but the model was trained on these units.

The colleague's regular expressions read each table row as a whole: when one cell of a row is "–" the whole row
is missing (e.g. Total force left, right and both together). That is kept here, so a session gives exactly the
inputs its report would have given in the training data. A missing input is replaced by the training median
inside the model and listed with the result.
"""

import math
import re

FT_TO_CM = 30.48


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _r(v, d):
    f = _num(v)
    return None if f is None else float(f"{f:.{d}f}")


def _row(values, d=2):
    """A printed table row read as a whole: every value rounded, or all None when one is missing."""
    out = [_r(v, d) for v in values]
    return out if all(v is not None for v in out) else [None] * len(out)


def first_number(text):
    """The first number in a text ("34", "34 years", "34.5") or None."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return _num(text)
    m = re.search(r"\d+(?:\.\d+)?", str(text))
    return float(m.group(0)) if m else None


def calculated_bmi(weight_kg, height):
    """BMI as rearrangefilesandextractsessioninfo.calculate_and_classify_bmi makes it (None when unusable)."""
    w, h = _num(weight_kg), _num(height)
    if w is None or h is None or w <= 0 or h <= 0:
        return None
    height_cm = h * FT_TO_CM if h < 10.0 else h
    height_m = height_cm / 100.0
    if height_m < 0.5 or height_m > 2.5:
        return None
    return round(w / height_m ** 2, 2)


def features_from_values(v):
    """The 38 model inputs from core/spot_features.report_values() (None = missing)."""
    f = {}
    info = v.get("info") or {}
    f["Calculated_BMI"] = calculated_bmi(info.get("weight_kg"), info.get("height_cm"))
    f["Age"] = first_number(info.get("age"))

    # 2B quadrants of the static baseline (g/cm²): hind foot L avg, L max, R avg, R max, then forefoot
    q = v.get("quadrants") or {}
    order = [(region, side, stat) for region in ("hind", "fore") for side in ("left", "right") for stat in ("avg", "max")]
    vals = _row([q.get(key) for key in order])
    for (region, side, stat), val in zip(order, vals):
        name = f"Static_{'Hindfoot' if region == 'hind' else 'Forefoot'}_{side.title()}_{stat.title()}_Pr_gcm2"
        f[name] = val

    # 2B parameter table (Postural test): Eyes Open and Eyes Closed groups
    params = ((v.get("post") or {}).get("params") or {})
    eo, ec = params.get("open") or {}, params.get("close") or {}
    bil = _row([(eo.get("bilateral") or {}).get("left"), (eo.get("bilateral") or {}).get("right"),
                (ec.get("bilateral") or {}).get("left"), (ec.get("bilateral") or {}).get("right")])
    f["Bilateral_Weight_Dist_EO_Left_%"], f["Bilateral_Weight_Dist_EO_Right_%"] = bil[0], bil[1]
    f["Bilateral_Weight_Dist_EC_Left_%"], f["Bilateral_Weight_Dist_EC_Right_%"] = bil[2], bil[3]
    f["Bilateral_Weight_Asymmetry_EO_%"] = (round(abs(bil[0] - bil[1]), 2) if bil[0] is not None else None)
    for row, title in (("anterior", "Anterior"), ("posterior", "Posterior")):
        cells = _row([(g.get(row) or {}).get(side) for g in (eo, ec) for side in ("left", "right", "both")])
        for (eye, side), val in zip([(e, s) for e in ("EO", "EC") for s in ("Left", "Right", "Both")], cells):
            f[f"{title}_Weight_Dist_{eye}_{side}_%"] = val

    # 2C Foot Metrics (static baseline)
    feet = v.get("base_feet") or {}
    comb = v.get("combined") or {}
    stats = {side: (feet.get(side) or {}).get("stats") or {} for side in ("left", "right")}
    force = _row([(v.get("force") or {}).get("left"), (v.get("force") or {}).get("right"), comb.get("total_force_N")])
    f["Total_Force_Left_N"], f["Total_Force_Right_N"], f["Total_Force_Both_N"] = force
    avg = _row([stats["left"].get("average_pressure(kpa)"), stats["right"].get("average_pressure(kpa)"),
                comb.get("average_pressure(kpa)")])
    f["Avg_Pressure_Left_kPa"], f["Avg_Pressure_Right_kPa"], f["Static_Avg_Pressure_Both_kPa"] = avg
    mx = _row([stats["left"].get("maximum_pressure(kpa)"), stats["right"].get("maximum_pressure(kpa)"),
               comb.get("maximum_pressure(kpa)")])
    f["Max_Pressure_Left_kPa"], f["Max_Pressure_Right_kPa"], f["Static_Max_Pressure_Both_kPa"] = mx

    # 3C Sway Metrics: the 95 % ellipse area, eyes open and closed (read together)
    sway = _row([(v.get("sway_open") or {}).get("ellipse95_area_mm2"),
                 (v.get("sway_closed") or {}).get("ellipse95_area_mm2")], 1)
    f["Sway_Ellipse_Area_EO_mm2"], f["Sway_Ellipse_Area_EC_mm2"] = sway

    from core import arthritis_model as AM
    return {name: f.get(name) for name in AM.FEATURES}
