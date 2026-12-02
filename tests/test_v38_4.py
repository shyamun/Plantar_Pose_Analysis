"""v38.4: foot type (Cavanagh & Rodgers arch index) for every test with a standing footprint, in the reports."""
import json
import os

import numpy as np
import pytest

import v38_demo_sessions as D
from core import processing as PR
from core import render as RND
from core import spot_geometry as G

LABELS = ("Flat foot", "Mid arch", "High arch")
PTS = {"p1": [50.0, 60.0], "p2": [50.0, 170.0]}      # forefoot / heel centres: the axis runs heel -> toe (up)


def _foot(mid_width):
    m = np.zeros((200, 100), bool)
    m[0:36, 25:76] = True                     # toes
    m[36:91, 20:81] = True                    # forefoot
    if mid_width:
        m[91:140, 80 - mid_width:81] = True   # lateral midfoot band: wide = flat, none = high arch
    m[140:200, 30:71] = True                  # heel
    return m


def test_arch_index_classes():
    px = 28.0 / 480
    flat, mid, high = (G.arch_indices(_foot(w), PTS, np.ones((200, 100)), px, px) for w in (60, 30, 0))
    assert flat["foot_type"] == "Flat foot" and flat["arch_index"] == pytest.approx(0.364, abs=0.005)
    assert mid["foot_type"] == "Mid arch" and not mid["borderline"] and mid["arch_index"] == pytest.approx(0.240, abs=0.005)
    assert high["foot_type"] == "High arch" and high["arch_index"] < 0.1
    assert flat["arch_index_pressure"] == flat["arch_index"]           # uniform pressure: both indices agree
    assert G.arch_class(0.255) == ("Mid arch", True) and G.arch_class(0.30) == ("Flat foot", False)
    assert G.arch_indices(_foot(30), None, None, px, px) is None        # no foot axis -> no foot type


def test_foot_type_in_every_test_and_report(tmp_path, monkeypatch):
    import spot_marching_module as SM
    import standing_balance_report as R
    RND.set_adc_threshold(50)
    sessions = D.build(str(tmp_path), mode="v38", seconds=3.0)
    for kind, path in sessions.items():
        PR.process_session(path, kind)
    seen = {"one": [], "two": []}
    block, two = R._foot_metrics_block, R._foot_metrics_two_eyes
    monkeypatch.setattr(R, "_foot_metrics_block", lambda feet, *a, **k: (seen["one"].append(feet), block(feet, *a, **k))[1])
    monkeypatch.setattr(R, "_foot_metrics_two_eyes",
                        lambda fas, idx, st, unit, types=None, **k: (seen["two"].append(types),
                                                                     two(fas, idx, st, unit, types, **k))[1])

    def report(kind):
        R.build_pdf(str(tmp_path / f"{kind}.pdf"), {"path": sessions[kind], "kind": kind, "subject": "Demo",
                                                    "weight_kg": 62.0}, {}, "kPa")
    for kind in sessions:
        report(kind)
    assert len(seen["one"]) == 2 and len(seen["two"]) == 1           # Static + Spot Marching, Postural (two eyes)
    for feet in seen["one"]:
        for f in ("left", "right"):
            assert feet[f]["foot_type"] in LABELS and 0.0 < feet[f]["arch_index"] < 1.0
            assert R.foot_type_cell(feet[f]).startswith("<b>")
    for eye in ("open", "closed"):
        for f in ("left", "right"):
            t = seen["two"][0][eye][f]                                     # v38.8: on the Contact-area footprint
            assert t["foot_type"] in LABELS and 0.0 < t["arch_index"] < 1.0
    a = SM.load_analysis(sessions["spot_marching"])                      # stored with the Spot Marching baseline
    assert all(a["baseline"]["feet"][f]["foot_type"] in LABELS for f in ("left", "right"))
    # an analysis made before v38.4 (no foot type stored): the report computes it from the baseline picture
    jp = next(os.path.join(sessions["spot_marching"], n) for n in os.listdir(sessions["spot_marching"])
              if n.endswith("spot_marching_analysis.json"))
    data = json.load(open(jp))
    for f in ("left", "right"):
        for k in R.FOOT_TYPE_KEYS:
            data["baseline"]["feet"][f].pop(k, None)
    json.dump(data, open(jp, "w"))
    seen["one"].clear()
    report("spot_marching")
    assert all(seen["one"][0][f]["foot_type"] in LABELS for f in ("left", "right"))
