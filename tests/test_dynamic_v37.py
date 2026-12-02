"""v37 Dynamic: demo walker lists, static stance, frame-by-frame records, saved session read back."""
import json
import math

import numpy as np
import pytest

import dynamic_demo as D
import dynamic_frames as F
import dynamic_gait as G


def walk(seed, choices=None):
    mat = D.VirtualWalkMat(seed=seed, choices=choices)
    frames = np.stack([mat.frame(k) for k in range(mat.n_frames)]).astype(np.float32)
    return mat, frames, np.arange(mat.n_frames) / mat.fps


def test_demo_picks_one_value_of_every_list():
    choices = D.demo_choices({"foot_angles_deg": [-12, 12], "strides_cm": [58], "step_widths_cm": [9, 11],
                              "speeds_m_s": [0.5], "foot_lengths_cm": [24], "arches": ["High arch"]})
    for seed in range(8):
        p = D.VirtualWalkMat(seed=seed, choices=choices).plan["picked"]
        assert p["fpa_left_deg"] in (-12, 12) and p["fpa_right_deg"] in (-12, 12)
        assert p["stride_left_cm"] == 58 and p["stride_right_cm"] == 58
        assert p["step_width_cm"] in (9, 11) and p["speed_m_s"] == 0.5
        assert p["foot_length_cm"] == 24 and p["foot_type"] == "High arch"


def test_bad_list_values_fall_back_to_the_defaults():
    c = D.demo_choices({"foot_angles_deg": ["x", 99], "arches": ["nope"]})
    assert tuple(c["foot_angles_deg"]) == tuple(D.FOOT_ANGLE_CHOICES_DEG)
    assert tuple(c["arches"]) == tuple(D.ARCH_CHOICES)


@pytest.mark.parametrize("seed", [0, 3, 4, 11])
def test_static_stance_two_feet_body_weight_and_angles(seed):
    mat = D.VirtualWalkMat(seed=seed)
    st = F.analyse_static(mat.static_frame(0), 70.0, 45, 135, 50)
    assert st["ok"] and set(st["feet"]) == {"left", "right"}
    assert st["feet"]["left"]["heel"][0] < st["feet"]["right"]["heel"][0]
    assert abs(st["both"]["force_N"] - 70.0 * F.G_ACC) < 1e-6 * 70.0 * F.G_ACC + 1e-6
    assert abs(st["feet"]["left"]["share_pct"] + st["feet"]["right"]["share_pct"] - 100.0) < 1e-6
    picked = mat.plan["picked"]
    for side in ("left", "right"):
        f = st["feet"][side]
        assert abs(f["fpa_deg"] - picked[f"fpa_{side}_deg"]) < 1.5, (side, f["fpa_deg"])
        assert f["arch_class"] == picked["foot_type"]
        assert set(f["quadrants"]) == {k for k, _ in F.QUADRANTS}
        assert abs(sum(q["share_pct"] for q in f["quadrants"].values()) - 100.0) < 1e-6


@pytest.mark.parametrize("seed", [1, 2, 7])
def test_frame_records_angles_distances_and_calibration(seed):
    mat, frames, times = walk(seed)
    res = G.analyse_walk(frames, times, 45, 135, 50, demo=True)
    st = F.analyse_static(mat.static_frame(0), 70.0, 45, 135, 50)
    recs = F.frame_records(frames, times, res["_labels"], res, st["calibration"])
    assert len(recs) == len(frames)
    truth = mat.truth()
    angles = {"left": [], "right": []}
    for r in recs:
        for side in ("left", "right"):
            m = r[side]
            if m and m.get("angle") is not None:
                assert m["valid"] and m["area_pct"] >= 100 * F.VALID_RATIO - 1e-9
                angles[side].append(m["angle"])
        if r["distance"]:
            assert r["left"] and r["right"]
            assert abs(r["distance"]["across_cm"] - truth["step_width_cm"]) < 1.0
    for side in ("left", "right"):
        assert angles[side], f"no flat frame of the {side} foot"
        assert max(abs(a - truth[f"fpa_{side}_deg"]) for a in angles[side]) < 3.5
    # single support: one foot carries about the body weight on average (static calibration)
    single = [r["total"]["force_N"] for r in recs if r["total"] and (r["left"] is None) != (r["right"] is None)
              and r[("left" if r["left"] else "right")]["valid"]]
    assert single and 0.8 < np.mean(single) / (70 * F.G_ACC) < 1.5
    s = F.summarise_frames(recs)
    assert s["angle"]["left"]["n"] == len(angles["left"]) and s["distance"]["across_cm"]["n"] > 0


def test_walk_calibration_without_static_stance():
    mat, frames, times = walk(5)
    res = G.analyse_walk(frames, times, 45, 135, 50, demo=True)
    cal = F.calibration_from_walk(frames, res["_labels"], 70.0)
    assert cal["source"].startswith("single-support") and cal["n_per_adc"] > 0
    assert F.calibration_from_walk(frames, res["_labels"], None)["n_per_adc"] == 0.0


def test_info_table_shows_measured_and_picked():
    mat, frames, times = walk(9)
    res = G.analyse_walk(frames, times, 45, 135, 50, demo=True)
    rows = {r[0]: r for r in F.info_table(res, None, mat.plan)}
    for key in ("speed", "width", "fpa_left", "fpa_right", "stride_left", "stride_right", "arch_left"):
        assert rows[key][2] != "–" and rows[key][3] is not None, key
    assert rows["fpa_left"][2].startswith(("+", "-"))


def test_picture_maps_back_to_the_mat():
    mat, frames, times = walk(2)
    res = G.analyse_walk(frames, times, 45, 135, 50, demo=True)
    k = int(np.argmax([f.sum() for f in frames]))
    pic = F.Picture(frames[k], 900, res["mat"], (20, 79), (0, 44), px_per_cm=10)
    assert pic.img.shape[:2] == (600, 450)
    r, c, adc = pic.cell_at(0.5, 0.5)
    x, y = pic.cm(0.5, 0.5)
    assert (r, c) == (int(y // 1.0), int(x // 1.0)) and adc == float(frames[k][r, c])
    white = F.Picture(frames[k], 900, res["mat"], white_level=60)
    assert (white.img == 255).all(axis=2).mean() > 0.5


def test_saved_session_is_read_back(tmp_path):
    from ui.dynamic_collection import save_dynamic_session
    mat, frames, times = walk(6)
    payload = {"folder": str(tmp_path / "s"), "frames": frames, "times": times,
               "iso": [f"2026-01-01 10:00:{k / 25:06.3f}" for k in range(len(times))], "stamp": "2026-01-01_10-00-00",
               "settings": {"mat_width_cm": 45.0, "mat_length_cm": 135.0, "adc_threshold": 50.0, "gaussian_sigma": 0.6},
               "demo": True, "name": "T", "weight": 70, "height": 170, "demographics": {}, "serial_port": None,
               "demo_seed": 6, "demo_plan": mat.plan, "end_reason": "test", "static_frame": mat.static_frame(0),
               "static_iso": "2026-01-01 09:59:58", "start_iso": "2026-01-01 10:00:00.000",
               "end_iso": "2026-01-01 10:00:03.000"}
    res = save_dynamic_session(payload)
    folder = tmp_path / "s"
    for rel in ("raw/static_stance_adc.csv", "analysis/dynamic_static.json", "analysis/dynamic_frames.json",
                "analysis/static_heatmap.png", "analysis/static_cop.png", "analysis/static_cop4q.png",
                "analysis/static_max.png", "analysis/static_angle.png"):
        assert (folder / rel).is_file(), rel
    fd = json.loads((folder / "analysis" / "dynamic_frames.json").read_text())
    assert fd["version"] == F.FRAMES_VERSION and fd["valid_ratio"] == F.VALID_RATIO
    assert fd["calibration"]["source"] == "static stance"
    assert math.isclose(fd["calibration"]["n_per_adc"], res["static"]["calibration"]["n_per_adc"], rel_tol=1e-5)
    d = F.load_session(str(folder))
    assert not d["reanalysed"] and d["static"]["ok"] and d["frames_data"]["version"] == F.FRAMES_VERSION
    assert len(d["frames_data"]["frames"]) == len(frames) and d["plan"]["truth"]
    assert all(t["union_cells"] for t in d["result"]["tracks"])
    pic, images = F.static_pictures(d["static_frame"], d["static"])
    assert set(images) == {k for k, _ in F.STATIC_IMAGES} and pic is not None
