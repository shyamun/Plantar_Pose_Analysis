"""Demo-mat sessions written exactly like the desktop collection writes them (helper for the v38 tests).

    build(root, mode="v38")   v38 collection: raw CSVs, video, recording_meta.json, static image only
    build(root, mode="v37")   v37 collection: the same, processed right away (frames, COP / MAX, CG, analysis)

Both use the same synthetic matrices (demo_mat.generate_matrix), so a v38 session processed later must give
the files a v37 session got at once.
"""
import csv
import os
from datetime import datetime, timedelta

import numpy as np

NAME, WEIGHT, HEIGHT = "Demo", 62.0, 168.0
TAG = f"{NAME}_{WEIGHT}kg"
T0 = datetime(2026, 10, 31, 10, 0, 0)
SPOT_TS, POSTURAL_TS, STATIC_TS = "31-10-2026_10-00", "31-10-2026_10-30", "31-10-2026_11-00"


def _write_continuous(path, samples):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Timestamp", "Elapsed_Sec", "Row_Index"] + [f"Col_{i}" for i in range(16)])
        for t, m in samples:
            stamp = (T0 + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            for r, row in enumerate(m):
                w.writerow([stamp, f"{t:.6f}", r] + list(row))


def _samples(seconds, phase, mode, rate):
    from demo_mat import generate_matrix
    n = int(round(seconds * rate))
    return [(i / rate, generate_matrix(i / rate, phase, mode=mode)) for i in range(n)]


def _collect(folder, samples, mode, ts, process):
    import posturography_module as PM
    PM.process_recording(folder, TAG, ts, samples, WEIGHT, status=lambda m: None, mode=mode, adc_threshold=50,
                         frames=process, video="always", meta="always")


def build(root, mode="v38", seconds=4.0, rate=20.0, postural_seconds=None):
    """Spot Marching (+ Postural follow-up), Postural and Static sessions under root/Demo. Returns their paths."""
    import spot_marching_module as SM
    from core import render as RND
    from core import sessions as S
    from demo_mat import generate_matrix
    process = mode == "v37"
    postural_seconds = postural_seconds or seconds

    # ---------------- Spot Marching + Postural follow-up
    spot = os.path.join(root, NAME, "Spot_Marching_Analysis", SPOT_TS)
    os.makedirs(spot, exist_ok=True)
    S.write_session_info(os.path.join(spot, f"session_info_{TAG}_{SPOT_TS}.csv"), NAME, WEIGHT, HEIGHT, SPOT_TS,
                         age="23", gender="Male", shoe_size="UK 8", test_type="Spot Marching", adc_threshold=50)
    base = generate_matrix(0.0, "STATIC", mode="spot_marching")
    stamp = "20261031_100000_000"
    RND.write_image(os.path.join(spot, f"snapshot_Heatmap_Static_{TAG}_{stamp}.png"), RND.render_for_saving(base, threshold=50))
    np.savetxt(os.path.join(spot, f"snapshot_ADC_Static_{TAG}_{stamp}.csv"), base, fmt="%d", delimiter=",")
    np.savetxt(os.path.join(spot, f"snapshot_Voltage_Static_{TAG}_{stamp}.csv"), base / 1023.0 * 5.0, fmt="%.3f", delimiter=",")
    SM.render_baseline(spot, base, threshold=50)
    march = {"EYES_OPEN": _samples(seconds, "EYES_OPEN", "spot_marching", rate)}
    _write_continuous(os.path.join(spot, f"continuous_EyesOpen_{TAG}_{SPOT_TS}.csv"), march["EYES_OPEN"])
    _write_continuous(os.path.join(spot, f"continuous_EyesClosed_{TAG}_{SPOT_TS}.csv"), [])
    _collect(spot, march, "spot_marching", SPOT_TS, process)
    sub = os.path.join(spot, "Postural")
    os.makedirs(sub, exist_ok=True)
    follow = {"EYES_OPEN": _samples(postural_seconds, "EYES_OPEN", "postural", rate),
              "EYES_CLOSED": _samples(postural_seconds, "EYES_CLOSED", "postural", rate)}
    _write_continuous(os.path.join(sub, f"continuous_EyesOpen_{TAG}_{SPOT_TS}.csv"), follow["EYES_OPEN"])
    _write_continuous(os.path.join(sub, f"continuous_EyesClosed_{TAG}_{SPOT_TS}.csv"), follow["EYES_CLOSED"])
    _collect(sub, follow, "postural", SPOT_TS, process)
    if process:
        SM.analyze_session(spot, weight_kg=WEIGHT)

    # ---------------- Postural
    post = os.path.join(root, NAME, "Postural_Analysis", POSTURAL_TS)
    os.makedirs(post, exist_ok=True)
    S.write_session_info(os.path.join(post, f"session_info_{TAG}_{POSTURAL_TS}.csv"), NAME, WEIGHT, HEIGHT, POSTURAL_TS,
                         test_type="Postural", adc_threshold=50)
    samples = {"EYES_OPEN": _samples(postural_seconds, "EYES_OPEN", "postural", rate),
               "EYES_CLOSED": _samples(postural_seconds, "EYES_CLOSED", "postural", rate)}
    _write_continuous(os.path.join(post, f"continuous_EyesOpen_{TAG}_{POSTURAL_TS}.csv"), samples["EYES_OPEN"])
    _write_continuous(os.path.join(post, f"continuous_EyesClosed_{TAG}_{POSTURAL_TS}.csv"), samples["EYES_CLOSED"])
    _collect(post, samples, "postural", POSTURAL_TS, process)

    # ---------------- Static
    static = os.path.join(root, NAME, "Static_Analysis", STATIC_TS)
    os.makedirs(static, exist_ok=True)
    S.write_session_info(os.path.join(static, f"session_info_Static_{TAG}_{STATIC_TS}.csv"), NAME, WEIGHT, HEIGHT,
                         STATIC_TS, test_type="Static", adc_threshold=50)
    snap = generate_matrix(0.0, "STATIC", mode="postural")
    stamp = "20261031_110000_000"
    image = os.path.join(static, f"snapshot_Heatmap_Static_{TAG}_{stamp}.png")
    RND.write_image(image, RND.render_for_saving(snap, threshold=50))
    np.savetxt(os.path.join(static, f"snapshot_ADC_Static_{TAG}_{stamp}.csv"), snap, fmt="%d", delimiter=",")
    np.savetxt(os.path.join(static, f"snapshot_Voltage_Static_{TAG}_{stamp}.csv"), snap / 1023.0 * 5.0, fmt="%.3f", delimiter=",")
    if process:
        import snapshot_analysis_module
        import static_result_module
        snapshot_analysis_module.analyze_static_snapshot(image_path=image, base_name=f"Static_{TAG}_{stamp}",
                                                          weight_kg=WEIGHT, output_folder=static, subject_name=NAME)
        static_result_module.process_static_image(file_path=image, output_folder=static)
    return {"spot_marching": spot, "postural": post, "static": static}


def same_files(a, b, ignore=("processing_state.json",)):
    """[differences] between two session trees: missing / extra files and different contents.
    JSON: 'created' / 'gaussian_sigma' ignored; xlsx: compared cell by cell without the 'Saved At' row."""
    import filecmp
    import json
    out = []
    for root, _dirs, files in os.walk(a):
        for f in files:
            if f in ignore:
                continue
            pa = os.path.join(root, f)
            rel = os.path.relpath(pa, a)
            pb = os.path.join(b, rel)
            if not os.path.exists(pb):
                out.append(f"missing {rel}")
            elif f.lower().endswith(".json"):
                ja, jb = json.load(open(pa)), json.load(open(pb))
                for j in (ja, jb):
                    if isinstance(j, dict):
                        j.pop("created", None)
                        j.pop("gaussian_sigma", None)
                if ja != jb:
                    out.append(f"differs {rel}")
            elif f.lower().endswith(".xlsx"):
                import pandas as pd
                xa, xb = pd.read_excel(pa, sheet_name=None), pd.read_excel(pb, sheet_name=None)
                for k in set(xa) | set(xb):
                    da, db = xa.get(k), xb.get(k)
                    if da is None or db is None:
                        out.append(f"differs {rel}:{k}")
                        continue
                    if "Parameter" in da.columns:
                        da = da[da["Parameter"] != "Saved At"].reset_index(drop=True)
                        db = db[db["Parameter"] != "Saved At"].reset_index(drop=True)
                    if not da.equals(db):
                        out.append(f"differs {rel}:{k}")
            elif not filecmp.cmp(pa, pb, shallow=False):
                out.append(f"differs {rel}")
    for root, _dirs, files in os.walk(b):
        for f in files:
            rel = os.path.relpath(os.path.join(root, f), b)
            if f not in ignore and not os.path.exists(os.path.join(a, rel)):
                out.append(f"extra {rel}")
    return out
