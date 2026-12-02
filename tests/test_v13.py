"""1.3: the colleague's arthritis model (hard-coded, the Predict default) and pressures in N/m².

  * core/arthritis_model.py must give exactly what the colleague's arthritis_predictor_cleaned.joblib gives
    (tests/data holds that file; it is opened with an unpickler that may build only the classes such a model is
    made of - a pickle can otherwise run any code);
  * the 36 report inputs the app computes for a session are the numbers its Spot Marching report prints, read
    with the colleague's extraction rules (tools/report_parameter_extraction.py), in g/cm² and in N/m² reports;
  * Predict uses that model without any saved or trained model;
  * average / maximum pressures are shown and printed in N/m² (= kPa x 1000), N/m² is the default and older
    settings are moved to it once.

    python -m pytest tests/test_v13.py          (from the app folder)
"""
import hashlib
import json
import os
import re
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pandas as pd
import pytest

import v38_demo_sessions as D
from core import arthritis_features as AF
from core import arthritis_model as AM
from core import predictor as PRD
from core import pressure as P
from core import processing as PR
from core import session_predictor as SP
from core import sessions as S
from core import spot_features as SF

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.dirname(HERE)
JOBLIB = os.path.join(HERE, "data", "arthritis_predictor_cleaned.joblib")
FEATURES = list(AM.FEATURES)
sys.path.insert(0, os.path.join(APP, "tools"))


# ============================================================ the colleague's model file
ALLOWED = {
    ("sklearn.pipeline", "Pipeline"),
    ("sklearn.impute._base", "SimpleImputer"),
    ("sklearn.preprocessing._data", "StandardScaler"),
    ("sklearn.linear_model._logistic", "LogisticRegression"),
    ("joblib.numpy_pickle", "NumpyArrayWrapper"),
    ("numpy", "ndarray"), ("numpy", "dtype"),
    ("numpy._core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "scalar"),
    ("numpy.core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "scalar"),
}


def load_colleague_model():
    """The joblib's {"pipeline", "features", "threshold"}, unpickled with a whitelist of classes."""
    pytest.importorskip("sklearn")
    from joblib import numpy_pickle

    class Restricted(numpy_pickle.NumpyUnpickler):
        def find_class(self, module, name):
            if (module, name) not in ALLOWED:
                raise RuntimeError(f"not allowed in the model file: {module}.{name}")
            return super().find_class(module, name)

    try:
        with open(JOBLIB, "rb") as fh:
            return Restricted(JOBLIB, fh, ensure_native_byte_order=True).load()
    except (ImportError, ModuleNotFoundError) as exc:     # written with numpy 2 / scikit-learn 1.9
        pytest.skip(f"the model file can't be opened with this numpy / scikit-learn: {exc}")


def random_rows(n=3000, missing=0.15, seed=0):
    rng = np.random.default_rng(seed)
    mean = np.array([p[2] for p in AM.PARAMETERS])
    scale = np.array([p[3] for p in AM.PARAMETERS])
    X = mean + rng.normal(size=(n, len(mean))) * scale * 1.5
    X[rng.random(X.shape) < missing] = np.nan
    return pd.DataFrame(X, columns=FEATURES)


def test_hardcoded_model_is_the_colleagues_file():
    with open(JOBLIB, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == AM.SOURCE_SHA256
    obj = load_colleague_model()
    pipe = obj["pipeline"]
    assert list(obj["features"]) == FEATURES == list(pipe.feature_names_in_)
    assert obj["threshold"] == AM.THRESHOLD
    imp, sc, lr = pipe.named_steps["imputer"], pipe.named_steps["scaler"], pipe.named_steps["model"]
    assert imp.strategy == "median" and list(lr.classes_) == [0, 1]
    assert [p[1] for p in AM.PARAMETERS] == list(imp.statistics_)          # the very same numbers
    assert [p[2] for p in AM.PARAMETERS] == list(sc.mean_)
    assert [p[3] for p in AM.PARAMETERS] == list(sc.scale_)
    assert [p[4] for p in AM.PARAMETERS] == list(lr.coef_[0]) and AM.INTERCEPT == lr.intercept_[0]

    X = random_rows()
    ref = pipe.predict_proba(X)[:, 1]
    mine = np.array([AM.probability(dict(zip(FEATURES, row))) for row in X.to_numpy()])
    assert np.max(np.abs(ref - mine)) < 1e-12
    assert np.array_equal(ref >= AM.THRESHOLD, mine >= AM.THRESHOLD)          # the same decisions
    both = AM.Model().predict_proba(X)
    assert np.max(np.abs(both[:, 1] - ref)) < 1e-12 and np.allclose(both.sum(axis=1), 1.0)
    # a session with no value at all: every input is the training median, as the joblib's imputer does it
    empty = pd.DataFrame([[np.nan] * len(FEATURES)], columns=FEATURES)
    assert abs(AM.probability({}) - pipe.predict_proba(empty)[0, 1]) < 1e-12


def test_score_parts_and_decision():
    values = dict(zip(FEATURES, random_rows(1, 0.3, seed=4).to_numpy()[0]))
    parts = AM.contributions(values)
    assert len(parts) == len(FEATURES)
    assert abs(AM.INTERCEPT + sum(v for _n, v in parts) - AM.logit(values)) < 1e-12
    assert [abs(v) for _n, v in parts] == sorted((abs(v) for _n, v in parts), reverse=True)
    p = AM.probability(values)
    assert AM.predicted_class(values) == ("Arthritis" if p >= AM.THRESHOLD else "Healthy")
    assert list(AM.CLASSES) == ["Healthy", "Arthritis"] and AM.POSITIVE_CLASS == "Arthritis"


def test_what_the_model_weighs():
    """Not a quality check - what the hard-coded numbers mean: with every plantar input at the training median,
    age and BMI alone decide (see CHANGES_PlantarPoseAnalysis_v1.3.md)."""
    def p(age, bmi):
        return AM.probability({"Age": age, "Calculated_BMI": bmi})
    assert p(25, 22) < AM.THRESHOLD and p(30, 22) < AM.THRESHOLD
    assert p(40, 22) >= AM.THRESHOLD and p(25, 28) >= AM.THRESHOLD
    weights = {name: abs(coef) for name, _md, _mu, _sd, coef in AM.PARAMETERS}
    assert sorted(weights, key=weights.get, reverse=True)[:2] == ["Age", "Calculated_BMI"]


def test_age_and_bmi_like_the_colleagues_session_table():
    assert AF.calculated_bmi(70, 175) == 22.86
    assert AF.calculated_bmi(70, 5.75) == round(70 / (5.75 * 30.48 / 100) ** 2, 2)     # < 10: feet
    assert AF.calculated_bmi("62", "170") == round(62 / 1.7 ** 2, 2)
    for w, h in ((70, 300), (70, 40), (70, 1.5), (None, 170), (0, 170), (70, None), (70, -2)):
        assert AF.calculated_bmi(w, h) is None, (w, h)        # height outside 0.5-2.5 m, or nothing to use
    assert AF.first_number("23 years") == 23.0 and AF.first_number(41) == 41.0 and AF.first_number("") is None


# ============================================================ a processed demo session
@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    """Spot Marching (+ Postural follow-up), Postural and Static demo-mat sessions, processed."""
    import app_settings
    root = tmp_path_factory.mktemp("data13")
    sessions = D.build(str(root), mode="v38", seconds=3.0, rate=20.0)
    for kind, path in sessions.items():
        PR.process_session(path, kind)
        assert PR.session_status(path, kind).state == "processed"
    saved = dict(app_settings._current)
    app_settings._current["base_directory"] = str(root)
    app_settings._current["pressure_unit"] = "N/m2"
    yield str(root), sessions
    app_settings._current.clear()
    app_settings._current.update(saved)


def pdf_text(path):
    pypdf = pytest.importorskip("pypdf")
    return "\n".join(page.extract_text() or "" for page in pypdf.PdfReader(path).pages)


def spot_report(spot, out_dir, unit):
    import pdf_report_generator as R
    import spot_marching_module as SM
    info = S.read_session_info(spot)
    payload = {"kind": "spot_marching", "path": spot, "subject": info.get("name"), "timestamp": os.path.basename(spot),
               "spot": SM.load_or_analyze(spot), "info": info, "weight_kg": info.get("weight_kg"), "postural": None}
    return R.build_report(payload, options=None, output_dir=str(out_dir), unit=unit)


@pytest.mark.parametrize("unit", ["g/cm2", "N/m2"])
def test_model_inputs_are_the_numbers_the_report_prints(demo, tmp_path, unit):
    pytest.importorskip("pypdf")
    pytest.importorskip("reportlab")
    import report_parameter_extraction as T
    _base, sessions = demo
    spot = sessions["spot_marching"]
    mine = SF.extract(spot)["report_features"]
    assert list(mine) == FEATURES and not [k for k, v in mine.items() if v is None]
    out = tmp_path / unit.replace("/", "")
    out.mkdir()
    printed = T.extract_cleaned_parameters_from_pdf(spot_report(spot, out, unit))
    assert printed["Report_Pressure_Unit"] == unit
    # g/cm² report: the printed numbers themselves; N/m² report: whole N/m² converted back (rounding 0.01)
    tol = 1e-9 if unit == "g/cm2" else 0.0101
    for name in FEATURES:
        if name in ("Age", "Calculated_BMI"):
            continue                    # from the session details (the colleague's session table), not the PDF
        assert abs(mine[name] - printed[name]) <= tol, (name, mine[name], printed[name])
    assert mine["Age"] == float(printed["Report_Age"])
    info = S.read_session_info(spot)
    assert mine["Calculated_BMI"] == AF.calculated_bmi(info["weight_kg"], info["height_cm"])


# ============================================================ the default model
def test_default_model_needs_nothing_saved(tmp_path):
    base = str(tmp_path)
    listing = PRD.spot_models(base)
    first = listing["models"][0]
    assert listing["default"] == AM.NAME and first["name"] == AM.NAME and first["ready"] and first["builtin"]
    assert first["kind"] == AM.KIND and first["inputs"] == 38 and first["threshold"] == AM.THRESHOLD
    payload, name = PRD.load_spot_model(base)
    assert name == AM.NAME and payload["builtin"] and payload["kind"] == AM.KIND
    assert payload["feature_columns"] == FEATURES and payload["threshold"] == AM.THRESHOLD
    assert os.listdir(base) == []                                  # no model trained, saved or downloaded
    PRD.set_session_default(base, PRD.BUILTIN_NAME)
    assert PRD.spot_models(base)["default"] == PRD.BUILTIN_NAME
    PRD.set_session_default(base, AM.NAME)
    assert PRD.spot_models(base)["default"] == AM.NAME
    with pytest.raises(ValueError):
        PRD.set_session_default(base, "No such model")
    with pytest.raises(ValueError, match="reserved"):
        PRD.save_model(base, payload, AM.NAME)
    # a cut-off of its own: the class is the positive one from the threshold up, not from 50 %
    row = {"Age": 36.0, "Calculated_BMI": 23.0}
    pred = PRD.predict_feature_row(payload, row)
    pp = pred["positive_class_probability"]
    assert pred["threshold"] == AM.THRESHOLD and abs(pp - AM.probability(row)) < 1e-12
    assert pred["predicted_class"] == ("Arthritis" if pp >= AM.THRESHOLD else "Healthy")
    assert len(pred["missing_features"]) == 36


def test_predict_session_uses_the_arthritis_model(demo):
    base, sessions = demo
    spot = sessions["spot_marching"]
    result = SP.predict_session(spot, base)
    m, p = result["model"], result["prediction"]
    assert m["name"] == AM.NAME and m["kind"] == AM.KIND and m["builtin"] and m["rows"] == 220 and m["inputs"] == 38
    assert set(p["probabilities"]) == {"Healthy", "Arthritis"} and abs(sum(p["probabilities"].values()) - 1) < 1e-9
    assert p["positive_class"] == "Arthritis" and p["threshold"] == AM.THRESHOLD
    pp = p["positive_class_probability"]
    assert p["predicted_class"] == ("Arthritis" if pp >= AM.THRESHOLD else "Healthy")
    assert result["model_features"] == SF.extract(spot)["report_features"]
    assert abs(pp - AM.probability(result["model_features"])) < 1e-12
    assert result["model_inputs"] == FEATURES and not result["missing_features"]
    assert [n for n, _v in result["top_features"]] == [n for n, _v in AM.contributions(result["model_features"])[:8]]
    assert SP.load_result(spot) == json.loads(json.dumps(result))
    log = pd.read_csv(os.path.join(SP.predictions_dir(base), SP.ARTHRITIS_LOG_FILE), encoding="utf-8-sig")
    assert list(log.columns) == SP.log_head(arthritis=True) and log.iloc[-1]["Predicted_Class"] == p["predicted_class"]
    assert log.iloc[-1]["Model"] == AM.NAME
    pytest.importorskip("PySide6")
    from ui.predict_control import badge_text
    assert badge_text(result) == f"{p['predicted_class']} · P(arthritis) {pp * 100:.1f} %"


def test_predict_all_sessions_with_the_arthritis_model(demo, tmp_path):
    base, sessions = demo
    res = SP.predict_sessions(base, csv_path=str(tmp_path / "all.csv"))
    assert res["done"] == 1 and not res["failed"] and not res["skipped"]
    df = pd.read_csv(res["csv"], encoding="utf-8-sig")
    assert list(df.columns) == SP.log_head(arthritis=True)
    assert df.iloc[0]["Session_Path"] == sessions["spot_marching"] and df.iloc[0]["Model"] == AM.NAME


# ============================================================ N/m²
def test_pressure_units():
    import app_settings
    assert P.PRESSURE_UNITS[0] == "N/m2" and app_settings.DEFAULTS["pressure_unit"] == "N/m2"
    assert app_settings.pressure_unit_label("N/m2") == P.unit_label("N/m2") == "N/m²"
    assert P.convert(12.345, "N/m2") == pytest.approx(12345.0)
    assert P.convert(10.0, "g/cm2") == pytest.approx(101.9716)
    assert P.convert(101.9716, "kPa", from_unit="g/cm2") == pytest.approx(10.0)
    assert P.convert(101.9716, "N/m2", from_unit="g/cm2") == pytest.approx(10000.0)
    assert P.convert(None, "N/m2") is None and P.convert(float("nan"), "N/m2") is None
    stats = {"average_pressure(kpa)": 14.75, "maximum_pressure(kpa)": "39.31",
             "average_pressure(g/cm2)": 150.4, "maximum_pressure(g/cm2)": 400.9}
    assert P.pressure_in(stats, "avg", "N/m2") == pytest.approx(14750.0)
    assert P.pressure_in(stats, "max", "N/m2") == pytest.approx(39310.0)      # a value read from a CSV
    assert P.pressure_in(stats, "max", "kPa") == pytest.approx(39.31) and P.pressure_in(stats, "avg", "g/cm2") == 150.4
    assert P.pressure_in({}, "avg", "N/m2") is None
    assert P.info_value(stats, "average_pressure(n/m2)") == pytest.approx(14750.0)
    assert P.info_value({"average_pressure(n/m2)": 5.0}, "average_pressure(n/m2)") == 5.0
    assert P.format_pressure(14750.4, "N/m2") == "14750" and P.format_pressure(14.754, "kPa") == "14.75"
    shown = [label for label, _key in P.visible_info_fields("N/m2") if "ressure" in label]
    assert shown == ["Average Pressure (N/m²)", "Maximum Pressure (N/m²)"]
    assert [label for label, _key in P.visible_info_fields("kPa") if "ressure" in label] == \
        ["Average Pressure (kPa)", "Maximum Pressure (kPa)"]
    maps = {"kPa": np.array([[1.2345]]), "g/cm2": np.array([[12.6]])}
    assert P.map_value(maps, "N/m2", 0, 0) == pytest.approx(1234.5) and P.map_value(maps, "g/cm2", 0, 0) == 12.6


def test_settings_move_to_n_m2_once(tmp_path, monkeypatch):
    import app_settings
    saved = dict(app_settings._current)
    path = tmp_path / "settings.json"
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", str(path))
    monkeypatch.setattr(app_settings, "REPORT_SETTINGS_PATH", str(tmp_path / "report_settings.json"))
    try:
        path.write_text(json.dumps({"settings_revision": 1, "pressure_unit": "kPa", "base_directory": str(tmp_path)}))
        assert app_settings.load()["pressure_unit"] == "N/m2"                 # 1.2 settings -> N/m², once
        assert json.loads(path.read_text())["settings_revision"] == app_settings.SETTINGS_REVISION == 2
        app_settings.update(pressure_unit="kPa")
        assert app_settings.load()["pressure_unit"] == "kPa"                  # chosen afterwards: kept
        path.write_text(json.dumps({"settings_revision": 2, "pressure_unit": "Pa?"}))
        assert app_settings.load()["pressure_unit"] == "N/m2"                 # unknown unit -> the default
    finally:
        app_settings._current.clear()
        app_settings._current.update(saved)


def test_reports_print_pressures_in_n_m2(demo, tmp_path):
    pytest.importorskip("reportlab")
    import standing_balance_report as SBR
    _base, sessions = demo
    for kind in ("static", "postural", "spot_marching"):
        out = str(tmp_path / f"{kind}.pdf")
        SBR.build_pdf(out, {"path": sessions[kind], "kind": kind, "subject": "Demo", "weight_kg": D.WEIGHT}, {}, "N/m2")
        text = pdf_text(out)
        assert "Average pressure (N/m²)" in text and "Maximum pressure (N/m²)" in text, kind
        assert "(kPa)" not in text and "(g/cm²)" not in text, kind
        if kind != "postural":
            row = re.search(r"Average pressure \(N/m²\)\s+(\S+)\s+(\S+)\s+(\S+)", text).groups()
            assert all(re.fullmatch(r"\d+", v) for v in row), (kind, row)          # whole N/m²
            assert "Avg Pr\n(N/m²)" in text                                          # the 4-quadrant table
    # the Spot Marching report's numbers are the session's kPa values x 1000
    f = SF.extract(sessions["spot_marching"])["report_features"]
    text = pdf_text(str(tmp_path / "spot_marching.pdf"))
    avg = [float(v) for v in re.search(r"Average pressure \(N/m²\)\s+(\S+)\s+(\S+)\s+(\S+)", text).groups()]
    for printed, kpa in zip(avg, (f["Avg_Pressure_Left_kPa"], f["Avg_Pressure_Right_kPa"],
                                  f["Static_Avg_Pressure_Both_kPa"])):
        assert abs(printed - kpa * 1000.0) <= 5.0 + 1e-6
    # kPa / g/cm² (1.2 behaviour): both rows, as the training reports had them
    old = str(tmp_path / "old.pdf")
    SBR.build_pdf(old, {"path": sessions["static"], "kind": "static", "subject": "Demo", "weight_kg": D.WEIGHT}, {},
                  "g/cm2")
    text = pdf_text(old)
    assert "Average pressure (kPa)" in text and "Average pressure (g/cm²)" in text and "(N/m²)" not in text


def test_dynamic_values_and_picture_in_n_m2(monkeypatch):
    pytest.importorskip("PySide6")
    import app_settings
    import dynamic_frames as F
    from ui import dynamic_view as DV
    monkeypatch.setitem(app_settings._current, "pressure_unit", "N/m2")
    assert DV._unit() == "N/m2" and DV._pressure(12.5) == pytest.approx(12500.0) and DV._pdec() == 0
    assert DV._pressure(10.0, "g/cm2") == pytest.approx(101.9716) and DV._pdec("kPa") == 1
    written = []
    monkeypatch.setattr(F, "_text", lambda img, text, *a, **k: written.append(text))

    class Pic:
        img = np.zeros((60, 60, 3), np.uint8)
        s = 1.0

        def px(self, x, y):
            return int(x), int(y)

    rec = {"frame": 0, "left": {"track": 1, "peak": (20.0, 20.0), "max_kpa": 51.111}}
    F.draw_max(Pic(), rec, [rec], "N/m2")
    F.draw_max(Pic(), rec, [rec], "kPa")
    assert written == ["51111 N/m2", "51 kPa"]


def test_static_capture_message_in_n_m2(monkeypatch):
    pytest.importorskip("serial")
    import app_settings
    import static_module
    result = {"average_pressure_kPa": 14.75, "maximum_pressure_kPa": 39.31,
              "average_pressure_g_cm2": 150.41, "maximum_pressure_g_cm2": 400.86}
    monkeypatch.setitem(app_settings._current, "pressure_unit", "N/m2")
    assert static_module._shown_pressures(result) == ("14750 N/m²", "39310 N/m²")
    monkeypatch.setitem(app_settings._current, "pressure_unit", "g/cm2")
    assert static_module._shown_pressures(result) == ("150.41 g/cm²", "400.86 g/cm²")


# ============================================================ the window
def _wait(app, pred, timeout=180.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    app.processEvents()
    return pred()


def test_window_shows_n_m2_and_predicts_with_the_arthritis_model(demo, tmp_path, monkeypatch):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QPoint
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from ui import workers
    workers.init()
    import app_settings
    from ui import static_view as SV
    from ui import widgets
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(app_settings, "REPORT_SETTINGS_PATH", str(tmp_path / "report_settings.json"))
    base, sessions = demo
    spot = sessions["spot_marching"]
    SP.delete_result(spot)
    rows = []
    keep = widgets.KeyValueTable.set_rows
    monkeypatch.setattr(widgets.KeyValueTable, "set_rows", lambda self, r: (rows.extend(r), keep(self, r))[1])
    settings = app_settings.load()
    assert settings["pressure_unit"] == "N/m2"                       # a new settings.json: the default
    settings.update(base_directory=base, window_geometry="", report_window_enabled=False)
    from ui import theme
    theme.manager().apply(settings.get("theme"), settings.get("accent"), settings.get("plots_white"), notify=False)
    from ui.main_window import MainWindow
    win = MainWindow(settings)
    win.show()
    try:
        retr = win.retrieval
        def numbers():
            return [v for _k, t, v in rows if "ressure" in str(t) and re.fullmatch(r"\d+", str(v))]

        for kind in ("static", "postural", "spot_marching"):
            rows.clear()
            path = sessions[kind]
            win.show_session(path)
            assert _wait(app, lambda: retr.current is not None and retr.current.path == path, 60)
            assert _wait(app, lambda: len(numbers()) >= 2, 60), (kind, rows)
            shown = [(t, v) for _k, t, v in rows if "ressure" in str(t)]
            assert all(t.endswith("(N/m²)") for t, _v in shown), shown
            assert all(re.fullmatch(r"\d+", v) or v in ("–", "...") for _t, v in shown), shown   # whole N/m²
        # Static: tiles and the picture's hover reading
        win.show_session(sessions["static"])
        sv = retr.static_view
        assert _wait(app, lambda: retr.current is not None and retr.current.path == sessions["static"] and sv.data, 60)
        assert _wait(app, lambda: sv.data.get("maps") is not None and re.fullmatch(r"\d+", sv.tile_avg.value.text()), 60)
        assert sv.tile_avg.unit.text() == sv.tile_max.unit.text() == "N/m²"
        assert re.fullmatch(r"\d+", sv.tile_max.value.text())
        tips = []
        tip = type("Tip", (), {"show_text": lambda self, gpos, html: tips.append(html), "hide": lambda self: None})
        monkeypatch.setattr(SV, "hover_tip", lambda view: tip())
        maps = sv.data["maps"]
        py, px = [int(v[0]) for v in np.nonzero(maps["valid"])]
        sv._hover(None, "Heatmap", (px + 0.5) / maps["width"], (py + 0.5) / maps["height"], QPoint(0, 0))
        want = f"{float(maps['kPa'][py, px]) * 1000.0:.0f} N/m²"
        assert tips and want in tips[-1], (want, tips[-1:])
        # Predict: the built-in arthritis model, without any model saved or trained
        win.show_session(spot)
        assert _wait(app, lambda: retr.current is not None and retr.current.path == spot
                     and retr.spot_view.data is not None and retr.header.predict_ctl.isVisible(), 120)
        ctl = retr.header.predict_ctl
        ctl.button.click()
        assert _wait(app, lambda: ctl._running is None)
        text = ctl.result.text()
        assert re.fullmatch(r"(Arthritis|Healthy) · P\(arthritis\) \d{1,3}\.\d %", text), text
        tip = ctl.result.toolTip()
        assert "Model: " + AM.NAME in tip and "cut-off" in tip and "not been checked" in tip
        saved = SP.load_result(spot)
        assert saved["model"]["name"] == AM.NAME
        assert not os.path.isfile(PRD.builtin_path(base))            # the Spot Marching model was not trained
        # Settings -> Predictor -> Spot Marching session predictions: the default is marked and can be changed
        from ui.settings_dialog import SettingsDialog
        dlg = SettingsDialog(win)
        choice = dlg._session_model_choice
        texts = [choice.itemText(i) for i in range(choice.count())]
        assert choice.itemData(0) == AM.NAME and texts[0].endswith("[DEFAULT for Predict]")
        assert sum("[DEFAULT for Predict]" in t for t in texts) == 1
        choice.setCurrentIndex(choice.findData(PRD.BUILTIN_NAME))
        dlg._session_default_btn.click()
        assert PRD.spot_models(base)["default"] == PRD.BUILTIN_NAME
        assert choice.itemText(choice.findData(PRD.BUILTIN_NAME)).endswith("[DEFAULT for Predict]")
        assert PRD.BUILTIN_NAME in dlg._session_status.text()
        choice.setCurrentIndex(choice.findData(AM.NAME))
        dlg._session_default_btn.click()
        assert PRD.spot_models(base)["default"] == AM.NAME
        dlg.reject()
    finally:
        win.processing.cancel_all()
        win.close()
