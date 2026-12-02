"""v38.16 Spot Marching Predictor: a session's 42 report numbers -> a Spot Marching model -> its result.
(1.3: the Predict default is the built-in arthritis model - tests/test_v13.py; here the Spot Marching model is
chosen by name.)

The training table has one row per Spot Marching REPORT, so a session's features must be the numbers its report
prints. The strongest check here prints a real report of a processed session and compares every feature with
the number in that PDF (needs PyMuPDF: pip install pymupdf - skipped without it).

    python -m pytest tests/test_v38_16_predictor.py          (from the app folder)
"""
import json
import os
import re
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

import v38_demo_sessions as D
from core import predictor as PRD
from core import processing as PR
from core import session_predictor as SP
from core import sessions as S
from core import spot_features as SF
from core import arthritis_model as AM

REF = PRD.reference_dataset()


# ============================================================ the training table
def test_features_are_the_reference_table_columns():
    assert REF and os.path.isfile(REF)
    df = pd.read_csv(REF)
    assert list(df.columns) == list(SF.ID_COLUMNS) + list(SF.FEATURES)
    assert len(SF.FEATURES) == 42 and len(set(SF.FEATURES)) == 42
    assert set(SF.SOURCES) == set(SF.FEATURES)
    assert sorted(df["Group"].unique()) == ["Healthy", "Patient"]


def test_reference_table_follows_the_report_rules():
    """The derived columns of all 273 rows are reproduced by the rules core/spot_features uses."""
    df = pd.read_csv(REF)
    c = df.__getitem__
    for side in ("Left", "Right"):
        r = c(f"Static Forefoot {side} - Avg Pressure (g/cm²)") / c(f"Static Hindfoot {side} - Avg Pressure (g/cm²)")
        ok = r.replace([np.inf, -np.inf], np.nan).notna() & c(f"Fore-to-Hindfoot Pressure Ratio ({side})").notna()
        assert ok.sum() >= 270
        assert (abs(r[ok].round(3) - c(f"Fore-to-Hindfoot Pressure Ratio ({side})")[ok]) <= 0.0015).all()
    fl, fr, fa = (c("Foot Progression Angle - Left (deg)"), c("Foot Progression Angle - Right (deg)"),
                  c("Foot Progression Angle Asymmetry (deg)"))
    ok = fl.notna() & fr.notna()
    assert (abs((fl - fr).abs()[ok] - fa[ok]) <= 0.011).all()
    assert (fl.dropna() >= 0).all() and (fr.dropna() >= 0).all()          # sizes of the angle, no sign
    assert (c("Force Asymmetry Index (%)") == c("Bilateral Force Asymmetry Index (%)")).all()
    assert (c("Average Pressure - Both (kPa)") == c("Static Average Pressure (kPa)")).all()
    assert (c("Maximum Pressure - Both (kPa)") == c("Static Maximum Pressure (kPa)")).all()
    s = c("Anterior Weight Distribution - Eyes Open (%)") + c("Posterior Weight Distribution - Eyes Open (%)")
    assert (abs(s - 100) < 0.011).all()
    qmax = df[[f"Static {r} {s} - Max Pressure (g/cm²)" for r in ("Hindfoot", "Forefoot") for s in ("Left", "Right")]]
    assert (abs(qmax.max(axis=1) - c("Maximum Pressure - Both (g/cm²)")) < 0.011).all()
    vo, vc = c("Mean Sway Velocity - Eyes Open (mm/s)"), c("Mean Sway Velocity - Eyes Closed (mm/s)")
    assert (abs(vc / vo - c("Romberg Ratio (Velocity EC/EO)")) <= 0.021).all()


def test_reference_ranges_cover_every_feature():
    ranges = PRD.reference_ranges()
    assert set(SF.FEATURES) <= set(ranges)
    assert ranges["Foot Length - Left (cm)"]["Healthy"] == (18.85, 25.75)


# ============================================================ models
def test_spot_model_training_registry_and_compatibility(tmp_path):
    base = str(tmp_path)
    trained = PRD.train_spot_model()
    m = trained["metrics"]
    assert trained["kind"] == PRD.SPOT_KIND and trained["feature_columns"] == list(SF.FEATURES)
    assert m["rows"] == 273 and m["class_counts"] == {"Patient": 142, "Healthy": 131}
    assert "patient-group" in m["validation"] and 0.5 < m["roc_auc"] < 1.0
    item = PRD.save_model(base, trained, "Spot RF")
    assert item["kind"] == PRD.SPOT_KIND and item["features"] == 42

    # a model saved by v38.13-v38.15 (no kind in the registry) is recognised the first time the list is read
    old = PRD.train_model(REF, "Group", "Gradient Boosting", patient_id_column="Name", positive_class="Patient")
    import joblib
    folder = PRD.model_dir(base)
    joblib.dump({k: v for k, v in old.items() if k != "kind"}, os.path.join(folder, "legacy.joblib"))
    extra = pd.read_csv(REF)
    extra["Shoe size (UK)"] = np.arange(len(extra)) % 7 + 4                  # an input a session doesn't supply
    extra.to_csv(tmp_path / "extra.csv", index=False)
    custom = PRD.train_model(str(tmp_path / "extra.csv"), "Group", "Random Forest", patient_id_column="Name",
                             positive_class="Patient")
    assert custom["kind"] == PRD.CUSTOM_KIND and len(custom["feature_columns"]) == 43
    joblib.dump(custom, os.path.join(folder, "custom.joblib"))
    reg = json.load(open(os.path.join(folder, "registry.json")))
    reg["models"] += [{"name": "Old GB", "file": "legacy.joblib", "algorithm": "Gradient Boosting", "roc_auc": 0.6},
                      {"name": "Other", "file": "custom.joblib", "algorithm": "Random Forest", "roc_auc": 0.6}]
    json.dump(reg, open(os.path.join(folder, "registry.json"), "w"))
    kinds = {i["name"]: i["kind"] for i in PRD.list_models(base)["models"]}
    assert kinds == {"Spot RF": PRD.SPOT_KIND, "Old GB": PRD.SPOT_KIND, "Other": PRD.CUSTOM_KIND}
    assert "kind" in json.load(open(os.path.join(folder, "registry.json")))["models"][1]      # remembered
    names = [i["name"] for i in PRD.spot_models(base)["models"]]
    assert names == [AM.NAME, PRD.BUILTIN_NAME, "Spot RF", "Old GB"]          # 1.3: the arthritis model first
    assert PRD.list_models(base)["default"] == "Spot RF"                       # the registry default ...
    assert PRD.spot_models(base)["default"] == AM.NAME                         # ... is not the Predict default
    PRD.set_session_default(base, "Spot RF")                                   # unless chosen for Predict
    assert PRD.spot_models(base)["default"] == "Spot RF"
    with pytest.raises(ValueError, match="can't predict"):
        PRD.load_spot_model(base, "Other")
    with pytest.raises(ValueError, match="reserved"):
        PRD.save_model(base, trained, PRD.BUILTIN_NAME)
    with pytest.raises(ValueError, match="reserved"):
        PRD.save_model(base, trained, AM.NAME)

    # predicting with missing inputs: they go to the fitted imputer and are listed
    row = pd.read_csv(REF).iloc[0][list(SF.FEATURES)].to_dict()
    row["Sway Ellipse Area - Eyes Open (mm²)"] = None
    row["Romberg Ratio (Sway Area EC/EO)"] = float("nan")
    pred = PRD.predict_feature_row(trained, row)
    assert pred["missing_features"] == ["Sway Ellipse Area - Eyes Open (mm²)", "Romberg Ratio (Sway Area EC/EO)"]
    assert abs(sum(pred["probabilities"].values()) - 1) < 1e-9 and pred["positive_class"] == "Patient"


def _spot_item(base):
    """The built-in Spot Marching model's entry of spot_models() (1.3: second, after the arthritis model)."""
    return next(i for i in PRD.spot_models(base)["models"] if i["name"] == PRD.BUILTIN_NAME)


def test_builtin_model_is_trained_once_and_kept(tmp_path):
    base = str(tmp_path)
    assert not PRD.builtin_status(base)["ready"]
    assert _spot_item(base)["ready"] is False
    t0 = time.time()
    first = PRD.ensure_builtin_model(base)
    assert first["builtin"] and PRD.builtin_status(base)["ready"]
    assert os.path.isfile(PRD.builtin_path(base))
    t1 = time.time()
    again = PRD.ensure_builtin_model(base)
    assert time.time() - t1 < max(2.0, (t1 - t0) / 2)                        # loaded, not trained again
    assert again["metrics"]["trained_at"] == first["metrics"]["trained_at"]
    status = _spot_item(base)
    assert status["ready"] and status["algorithm"] == PRD.DEFAULT_SPOT_ALGORITHM


# ============================================================ a processed session
@pytest.fixture(scope="module")
def spot_session(tmp_path_factory):
    """A demo-mat Spot Marching session with its Postural test, processed like Data Processing does it."""
    import app_settings
    root = tmp_path_factory.mktemp("data")
    sessions = D.build(str(root), mode="v38", seconds=3.0, rate=20.0)
    spot = sessions["spot_marching"]
    PR.process_session(spot, "spot_marching")
    assert PR.session_status(spot, "spot_marching").state == "processed"
    saved = dict(app_settings._current)
    app_settings._current["base_directory"] = str(root)
    yield str(root), spot
    app_settings._current.clear()
    app_settings._current.update(saved)


def _value(line):
    """The number of a printed table cell ("50.15 %", "3.70°", "AI 0.30"), None for "–" / "-", else False."""
    if line in ("–", "-"):
        return None
    m = re.fullmatch(r"(?:AI )?([+-]?\d+(?:\.\d+)?)\s*(?:%|°|mm|mm/s|cm|N)?", line)
    return float(m.group(1)) if m else False


def _after(lines, label, n):
    """The first n cell values after the line `label` (words such as "Flat foot" or "(mm²)" are passed over)."""
    i = lines.index(label)
    out = []
    for line in lines[i + 1:]:
        v = _value(line)
        if v is not False:
            out.append(v)
            if len(out) == n:
                return out
    raise AssertionError(f"fewer than {n} values after {label!r}")


def _r(v, d):
    return None if v is None else float(f"{v:.{d}f}")


def features_from_pdf(pdf):
    """The 42 features as they can be read off a printed Spot Marching report (the way the training table was
    made): table cells, plus the ratios / asymmetries of those printed cells."""
    import pymupdf
    with pymupdf.open(pdf) as doc:
        lines = [ln.strip() for page in doc for ln in page.get_text("text").splitlines() if ln.strip()]
    f = {}
    q = _after(lines, "Static (baseline)", 8)                     # hind L avg, L max, R avg, R max, fore ...
    for i, (region, side) in enumerate((("Hindfoot", "Left"), ("Hindfoot", "Right"), ("Forefoot", "Left"),
                                        ("Forefoot", "Right"))):
        f[f"Static {region} {side} - Avg Pressure (g/cm²)"] = q[2 * i]
        f[f"Static {region} {side} - Max Pressure (g/cm²)"] = q[2 * i + 1]
    for side in ("Left", "Right"):
        fore, hind = f[f"Static Forefoot {side} - Avg Pressure (g/cm²)"], f[f"Static Hindfoot {side} - Avg Pressure (g/cm²)"]
        f[f"Fore-to-Hindfoot Pressure Ratio ({side})"] = _r(fore / hind, 3) if fore is not None and hind else None
    bl = _after(lines, "Bilateral Weight Distribution", 2)
    f["Bilateral Weight Distribution Asymmetry (%)"] = _r(abs(bl[0] - bl[1]), 2) if None not in bl else None
    f["Anterior Weight Distribution - Eyes Open (%)"] = _after(lines, "Anterior Weight Distribution", 3)[2]
    f["Posterior Weight Distribution - Eyes Open (%)"] = _after(lines, "Posterior Weight Distribution", 3)[2]
    ln, wd = _after(lines, "Length of the foot (cm)", 2), _after(lines, "Width of the foot (cm)", 2)
    f["Foot Length - Left (cm)"], f["Foot Length - Right (cm)"] = ln
    f["Foot Width - Left (cm)"], f["Foot Width - Right (cm)"] = wd
    f["Contact / Insole Ratio (%)"] = _after(lines, "Contact / insole (%)", 3)[2]
    ai = _after(lines, "Foot type (arch index)", 2)
    f["Cavanagh-Rodgers Arch Index (Left)"], f["Cavanagh-Rodgers Arch Index (Right)"] = ai
    force = _after(lines, "Total force (N)", 3)
    f["Total Force - Both (N)"] = force[2]
    asym = (_r(abs(force[0] - force[1]) / (force[0] + force[1]) * 100, 2)
            if None not in force[:2] and force[0] + force[1] > 0 else None)
    f["Force Asymmetry Index (%)"] = f["Bilateral Force Asymmetry Index (%)"] = asym
    f["Average Pressure - Both (kPa)"] = f["Static Average Pressure (kPa)"] = _after(lines, "Average pressure (kPa)", 3)[2]
    f["Maximum Pressure - Both (kPa)"] = f["Static Maximum Pressure (kPa)"] = _after(lines, "Maximum pressure (kPa)", 3)[2]
    f["Average Pressure - Both (g/cm²)"] = _after(lines, "Average pressure (g/cm²)", 3)[2]
    f["Maximum Pressure - Both (g/cm²)"] = _after(lines, "Maximum pressure (g/cm²)", 3)[2]
    el = _after(lines, "Area, 95 % ellipse", 3)
    f["Sway Ellipse Area - Eyes Open (mm²)"], f["Sway Ellipse Area - Eyes Closed (mm²)"] = el[0], el[1]
    f["Romberg Ratio (Sway Area EC/EO)"] = el[2]
    ve = _after(lines, "Mean velocity", 3)
    f["Mean Sway Velocity - Eyes Open (mm/s)"], f["Mean Sway Velocity - Eyes Closed (mm/s)"] = ve[0], ve[1]
    f["Romberg Ratio (Velocity EC/EO)"] = ve[2]
    f["Total Sway Path Length - Eyes Closed (mm)"] = _after(lines, "Path length (mm)", 2)[1]
    ang = _after(lines, "Foot Progression Angle", 8)                # left avg/max/min/sd, right avg/...
    al, ar = (None if ang[0] is None else abs(ang[0])), (None if ang[4] is None else abs(ang[4]))
    f["Foot Progression Angle - Left (deg)"], f["Foot Progression Angle - Right (deg)"] = al, ar
    f["Foot Progression Angle Asymmetry (deg)"] = _r(abs(al - ar), 2) if None not in (al, ar) else None
    f["Inter-Foot Distance - Forefoot (cm)"] = _after(lines, "Left Forefoot", 1)[0]
    f["Inter-Foot Distance - Hindfoot (cm)"] = _after(lines, "Left Hind foot", 1)[0]
    st = _after(lines, "Swing Time (Sec)", 8)                        # left stance/swing/times, right ...
    f["Stance Phase Duration Asymmetry (%)"] = _r(abs(st[0] - st[4]), 1) if None not in (st[0], st[4]) else None
    return f


def print_report(spot, out_dir):
    import pdf_report_generator as R
    import spot_marching_module as SM
    info = S.read_session_info(spot)
    payload = {"kind": "spot_marching", "path": spot, "subject": info.get("name"), "timestamp": os.path.basename(spot),
               "spot": SM.load_or_analyze(spot), "info": info, "weight_kg": info.get("weight_kg"), "postural": None}
    return R.build_report(payload, options=None, output_dir=str(out_dir), unit="g/cm2")


def assert_same_features(extracted, printed):
    for name in SF.FEATURES:
        a, b = extracted[name], printed[name]
        assert (a is None) == (b is None), f"{name}: extracted {a}, report {b}"
        if a is not None:
            assert abs(a - b) <= 1e-6 + 1e-9 * abs(b), f"{name}: extracted {a}, report prints {b}"


def test_session_features_are_the_numbers_its_report_prints(spot_session, tmp_path):
    pytest.importorskip("pymupdf")
    pytest.importorskip("reportlab")
    _base, spot = spot_session
    res = SF.extract(spot)
    assert list(res["features"]) == list(SF.FEATURES)
    assert len(res["missing"]) < 15                                    # the demo mat gives most of them
    pdf = print_report(spot, tmp_path)
    assert os.path.basename(pdf).endswith("_report.pdf")              # the training table's File_Name pattern
    assert_same_features(res["features"], features_from_pdf(pdf))


def test_extract_refuses_or_processes_a_raw_session(tmp_path):
    sessions = D.build(str(tmp_path), mode="v38", seconds=2.0)
    spot = sessions["spot_marching"]
    assert SF.needs_processing(spot)
    with pytest.raises(SF.NotProcessed):
        SF.extract(spot)
    res = SF.extract(spot, process_if_needed=True)
    assert res["processed_now"] and not SF.needs_processing(spot)
    assert res["features"]["Total Force - Both (N)"] == pytest.approx(D.WEIGHT * 9.81, abs=0.05)


def test_predict_session_saves_the_result_and_the_log(spot_session):
    base, spot = spot_session
    seen = []
    result = SP.predict_session(spot, base, model_name=PRD.BUILTIN_NAME,     # 1.3: not the default any more
                                progress=lambda d, t, x: seen.append((d, t, x)))
    p, m = result["prediction"], result["model"]
    assert p["predicted_class"] in ("Healthy", "Patient") and p["positive_class"] == "Patient"
    assert abs(sum(p["probabilities"].values()) - 1) < 1e-9
    assert m["name"] == PRD.BUILTIN_NAME and m["builtin"] and m["rows"] == 273 and m["inputs"] == 42
    assert result["model_inputs"] == list(SF.FEATURES)
    assert seen[-1][0] == seen[-1][1] == 1000 and all(a[0] <= b[0] for a, b in zip(seen, seen[1:]))
    saved = SP.load_result(spot)
    assert saved == json.loads(json.dumps(result)) and os.path.isfile(SP.result_path(spot))
    log = pd.read_csv(os.path.join(SP.predictions_dir(base), SP.LOG_FILE), encoding="utf-8-sig")
    assert len(log) >= 1 and log.iloc[-1]["Predicted_Class"] == p["predicted_class"]
    assert list(log.columns[-42:]) == list(SF.FEATURES)
    # "Delete processed data" keeps the prediction (it is not processed data)
    assert not PR.is_processed_name(SP.RESULT_FILE, False)
    # same session, same model -> same answer
    again = SP.predict_session(spot, base, model_name=PRD.BUILTIN_NAME, save=False)
    assert again["prediction"]["probabilities"] == p["probabilities"]


def test_predict_all_sessions(spot_session, tmp_path):
    base, spot = spot_session
    refs = SP.spot_sessions(base)
    assert [r.path for r in refs] == [spot]
    res = SP.predict_sessions(base, csv_path=str(tmp_path / "all.csv"))
    assert res["done"] == 1 and not res["failed"] and not res["skipped"] and not res["cancelled"]
    df = pd.read_csv(res["csv"], encoding="utf-8-sig")
    assert len(df) == 1 and df.iloc[0]["Session_Path"] == spot


def test_predictor_folder_is_not_a_patient(spot_session):
    base, _spot = spot_session
    os.makedirs(os.path.join(base, "Predictor", "Models"), exist_ok=True)
    assert "Predictor" not in [p.name for p in S.scan_data_folder(base)]


# ============================================================ the Predict button (v38.17)
def _wait(app, pred, timeout=180.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    app.processEvents()
    return pred()


def test_predict_button_beside_open_folder(spot_session, tmp_path, monkeypatch):
    """Data Retrieval: a Spot Marching session has Predict beside Open folder; it gives only the group
    (Healthy / Patient) and its confidence; there is no Predictor tab; other kinds have no Predict button."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from ui import workers
    workers.init()
    import app_settings
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(app_settings, "REPORT_SETTINGS_PATH", str(tmp_path / "report_settings.json"))
    base, spot = spot_session
    SP.delete_result(spot)
    PRD.set_session_default(base, PRD.BUILTIN_NAME)        # 1.3: this test is about the Spot Marching model
    settings = app_settings.load()
    settings.update(base_directory=base, window_geometry="", report_window_enabled=False)
    from ui import theme
    theme.manager().apply(settings.get("theme"), settings.get("accent"), settings.get("plots_white"), notify=False)
    from ui.main_window import MainWindow
    win = MainWindow(settings)
    win.show()
    try:
        retr = win.retrieval
        win.show_session(spot)
        assert _wait(app, lambda: retr.current is not None and retr.spot_view.data is not None, 120)
        ctl, header = retr.header.predict_ctl, retr.header
        # beside Open folder, before Print report
        lay = header.layout()
        order = [lay.itemAt(i).widget() for i in range(lay.count()) if lay.itemAt(i).widget() is not None]
        assert order.index(ctl) + 1 == order.index(header.open_folder) < order.index(header.print_btn)
        assert ctl.isVisibleTo(header) and ctl.button.isEnabled() and not ctl.result.isVisibleTo(header)
        assert [retr.spot_view.main.tabText(i) for i in range(retr.spot_view.main.count())] == \
            ["Spot Marching", "Postural"]                                   # no Predictor tab
        ctl.button.click()
        assert not ctl.button.isEnabled()
        assert _wait(app, lambda: ctl._running is None)
        assert ctl.result.isVisibleTo(header) and ctl.button.isEnabled()
        text = ctl.result.text()
        assert re.fullmatch(r"(Healthy|Patient) · \d{1,3}\.\d % confidence", text), text
        saved = SP.load_result(spot)
        group, conf, _kind = __import__("ui.predict_control", fromlist=["summary"]).summary(saved)
        assert text == f"{group} · {conf * 100:.1f} % confidence" and conf >= 0.5
        assert "Model: " + PRD.BUILTIN_NAME in ctl.result.toolTip()
        # a session of another kind: no Predict button
        other = next(r for p in S.scan_data_folder(base) for refs in p.analyses.values() for r in refs
                     if r.kind == "postural")
        win.show_session(other.path)
        assert _wait(app, lambda: retr.current is not None and retr.current.path == other.path, 60)
        assert not ctl.isVisibleTo(header)
        # back to the Spot Marching session: the saved result is shown at once
        win.show_session(spot)
        assert _wait(app, lambda: retr.current is not None and retr.current.path == spot, 60)
        assert ctl.isVisibleTo(header) and ctl.result.text() == text
    finally:
        win.processing.cancel_all()
        win.close()
        chosen = os.path.join(PRD.model_dir(base), PRD.SESSION_DEFAULT_FILE)
        if os.path.isfile(chosen):
            os.remove(chosen)                                                    # back to the 1.3 default
