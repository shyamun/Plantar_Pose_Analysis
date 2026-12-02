"""v38.3: live Postural preview / buffer, Spot Marching baseline choice and stance threshold, patients CSV, height in
feet + inches, the report's first page, the cleaner Dynamic demo mat, the settings migration."""
import csv
import json
import os
import time
import types

import numpy as np
import pytest

import v38_demo_sessions as D
from core import processing as PR
from core import render as RND
from core import sessions as S


@pytest.fixture(autouse=True)
def _settings():
    import app_settings
    saved = dict(app_settings._current)
    RND.set_adc_threshold(50)
    yield app_settings
    app_settings._current.clear()
    app_settings._current.update(saved)


def test_settings_migration(tmp_path, monkeypatch, _settings):
    app_settings = _settings
    path = tmp_path / "settings.json"
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", str(path))
    path.write_text(json.dumps({"postural_start_buffer": 5, "base_directory": str(tmp_path)}))
    assert app_settings.load()["postural_start_buffer"] == 10                 # the old default -> 10 s, once
    assert json.loads(path.read_text())["settings_revision"] == app_settings.SETTINGS_REVISION
    app_settings.update(postural_start_buffer=5)
    assert app_settings.load()["postural_start_buffer"] == 5                  # chosen afterwards: kept
    assert app_settings.DEFAULTS["spot_stance_ratio"] == 0.05 and app_settings.DEFAULTS["height_unit"] == "cm"


def test_height_in_feet_and_inches():
    assert S.ft_in_to_cm(5, 7) == 170.2 and S.ft_in_to_cm(6, 0) == 182.9 and S.ft_in_to_cm(None, None) is None
    assert S.cm_to_ft_in(170.2) == (5, 7.0) and S.cm_to_ft_in(182.88) == (6, 0.0)
    assert S.parse_number("5,5") == 5.5 and S.parse_number("") is None and S.parse_number("-2") is None


def test_preview_and_buffer_show_the_live_mat_but_record_nothing(tmp_path, monkeypatch):
    pytest.importorskip("serial")
    import posturography_module as PM
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    def subplots(figsize=None, **_k):
        fig = Figure(figsize=figsize)
        FigureCanvasAgg(fig)
        return fig, fig.add_subplot()

    steps = []
    monkeypatch.setattr(PM.plt, "subplots", subplots)
    monkeypatch.setattr(PM, "FuncAnimation", lambda fig, func, **kw: steps.append(func) or types.SimpleNamespace())
    host = types.SimpleNamespace(embed_figure=lambda fig: fig.canvas)
    ctl = PM.run_posturography("Pat", 60, 170, host, serial_port=PM.DEMO_MAT_PORT, SAVE_DIR=str(tmp_path),
                               phase_durations=(5.0, 0.0, 5.0), start_buffer_seconds=0.8, wait_for_start=True,
                               defer_processing=True, on_recorded=lambda h: None)
    step, im = steps[0], ctl["figure"].axes[0].images[0]

    def rows():
        p = S.find_continuous_csv(ctl["files_folder"], "open")
        return sum(1 for _ in open(p)) - 1 if p else 0
    try:
        time.sleep(0.3); step(0); a = np.array(im.get_array())
        time.sleep(0.3); step(1); b = np.array(im.get_array())
        assert ctl["phase"]() == "PREVIEW" and not np.array_equal(a, b) and rows() == 0
        assert ctl["begin"]() and ctl["phase"]() == "BUFFER" and not ctl["begin"]()
        time.sleep(0.3); step(2); c = np.array(im.get_array())
        assert not np.array_equal(b, c) and rows() == 0                     # live during the buffer, not recorded
        time.sleep(0.6); step(3)
        assert ctl["phase"]() == "EYES_OPEN"
        time.sleep(0.6)
        assert rows() >= 16 * 5
    finally:
        ctl["stop_capture_now"]()
        ctl["stop_and_discard"]()


def test_spot_baseline_choice_and_stance_threshold(tmp_path, _settings):
    import spot_marching_module as SM
    spot = D.build(str(tmp_path), mode="v38", seconds=3.0)["spot_marching"]
    static_png = open(os.path.join(spot, S.SPOT_BASELINE_IMAGE), "rb").read()
    _settings._current.update(spot_baseline_source="postural_mid", spot_stance_ratio=0.05)
    used = SM.choose_baseline(spot, threshold=50)
    _t, mats = PR.read_continuous_recording(S.find_continuous_csv(S.spot_postural_path(spot), "open"))
    b = S.find_spot_baseline(spot)
    assert used["source"] == "postural_mid" and used["frame"] == len(mats) // 2
    assert np.array_equal(RND.read_adc_csv(b["adc"]), mats[len(mats) // 2])
    assert open(b["render"], "rb").read() != static_png
    assert SM.choose_baseline(spot, source="static", threshold=50)["source"] == "static"
    assert open(b["render"], "rb").read() == static_png and not os.path.exists(os.path.join(spot, SM.BASELINE_MID_CSV))
    SM.choose_baseline(spot, threshold=50)
    PR.process_session(spot, "spot_marching")
    a = SM.load_analysis(spot)
    assert a["contact_ratio"] == 0.05 and a["baseline_source"]["source"] == "postural_mid"
    base = a["baseline"]["area_cm2"]
    for eye in a["eyes"].values():
        for r in eye["frames"]:
            for foot in ("left", "right"):
                assert r[foot]["stance"] == bool(base[foot] and r[foot]["area_cm2"] >= 0.05 * base[foot])


def test_report_first_page(tmp_path, monkeypatch):
    import standing_balance_report as R
    sessions = D.build(str(tmp_path), mode="v38", seconds=3.0)
    spot = sessions["spot_marching"]
    S.update_session_info(spot, foot_joint_condition="Knee pain")
    PR.process_session(spot, "spot_marching")
    flow, _demo, *_ = R._demographics({"path": spot}, {}, S.read_session_info(spot), R.styles())
    table = next(f for f in flow if hasattr(f, "_cellvalues"))
    cells = [" ".join(getattr(c, "text", str(c)).split()) for row in table._cellvalues for c in row]
    assert any("Foot / Joint Condition: Knee pain" in c for c in cells)
    assert any("Doctor's Diagnosis" in c for c in cells) and len(table._cellvalues) == 5
    pages = []
    draw = R.FitToPage.draw
    monkeypatch.setattr(R.FitToPage, "draw", lambda self: (pages.append(self.canv.getPageNumber()), draw(self)))
    R.build_pdf(str(tmp_path / "spot.pdf"), {"path": spot, "kind": "spot_marching", "subject": "Demo",
                                             "weight_kg": 62.0}, {}, "kPa")
    assert pages == [1]                                                  # the baseline picture stays on page 1


def test_patients_csv(tmp_path):
    from core import outputs
    sessions = D.build(str(tmp_path), mode="v38", seconds=2.0)
    S.update_session_info(sessions["postural"], foot_joint_condition="Flat feet")
    path, n = outputs.write_patients_csv(str(tmp_path))
    rows = list(csv.reader(open(path, encoding="utf-8-sig")))
    assert path.endswith(outputs.PATIENTS_CSV) and n == 3 and rows[0] == list(outputs.COLUMNS)
    post = next(r for r in rows if r[9] == "Postural")
    assert post[:2] == ["Demo", "Demo"] and post[4:7] == ["168", "62", "22"] and post[8] == "Flat feet"
    assert [p.name for p in S.scan_data_folder(str(tmp_path))] == ["Demo"]


def test_dynamic_demo_is_clean():
    import dynamic_demo as DD
    import dynamic_gait as G
    from scipy.ndimage import binary_dilation
    mat = DD.VirtualWalkMat(seed=3)
    for k in range(0, 300, 9):
        if mat.is_finished(k):
            break
        raw, clean = mat.frame(k), mat.clean_frame(k)
        assert float(raw[clean <= 0.5].max()) < 20                       # no stray spikes
        far = ~binary_dilation(clean > 0.5, iterations=4)
        if far.any():
            assert float(G.display_clean(raw, 50, 1.0)[far].max()) < 1e-3     # blank background, like Postural
