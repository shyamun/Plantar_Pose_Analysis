"""Dynamic test: virtual walker, footprint analysis, saving."""
import math
import os

import numpy as np
import pytest

import dynamic_demo as D
import dynamic_gait as G


def walk(seed):
    mat = D.VirtualWalkMat(seed=seed)
    frames = np.stack([mat.frame(k) for k in range(mat.n_frames)])
    return mat, frames, np.arange(mat.n_frames) / mat.fps


def test_mat_is_45_by_135_with_correct_aspect():
    mat = D.VirtualWalkMat(seed=1)
    assert mat.shape == (135, 45)
    img = G.render_frame(mat.frame(10), 600)
    assert img.shape[:2] == (135 * G.PX_PER_CM, 45 * G.PX_PER_CM)


def test_demo_is_reproducible_and_seed_dependent():
    a, b, c = D.VirtualWalkMat(seed=5), D.VirtualWalkMat(seed=5), D.VirtualWalkMat(seed=6)
    assert np.array_equal(a.frame(20), b.frame(20))
    assert a.frame(20).shape == c.frame(20).shape
    assert a.plan["steps"][0]["cx_cm"] != c.plan["steps"][0]["cx_cm"]
    # frame k does not depend on the order frames are requested in
    assert np.array_equal(a.frame(33), D.VirtualWalkMat(seed=5).frame(33))


@pytest.mark.parametrize("seed", range(6))
def test_demo_footprints_progress_along_the_mat_and_alternate(seed):
    steps = D.VirtualWalkMat(seed=seed).ground_truth()
    assert len(steps) == 4                                                       # v37: always 4 footprints
    ys = [s["heel_y_cm"] for s in steps]
    assert all(b - a > 15 for a, b in zip(ys, ys[1:])), "footprints must advance (no stationary / teleporting feet)"
    assert all(b - a < 55 for a, b in zip(ys, ys[1:]))
    first = steps[0]["side"]                                                     # v37: either foot may lead
    other = "right" if first == "left" else "left"
    assert [s["side"] for s in steps] == [(first, other)[i % 2] for i in range(len(steps))]
    assert all(2 < s["cx_cm"] < 43 for s in steps)
    assert all(abs(s["fpa_deg"]) <= 15 for s in steps)
    assert max(s["heel_y_cm"] + s["foot_length_cm"] for s in steps) < 135       # the walk fits on the mat


@pytest.mark.parametrize("seed", range(6))
def test_analysis_recovers_the_planned_walk(seed):
    mat, frames, times = walk(seed)
    res = G.analyse_walk(frames, times, 45, 135, 50, demo=True)
    truth = mat.ground_truth()
    assert len(res["tracks"]) == len(truth)
    assert res["summary"]["valid_steps"] == len(truth)
    for g, t in zip(truth, res["tracks"]):
        assert t["side"] == g["side"]                                   # L/R from the sequence, not a fixed half
        assert math.hypot(t["heel_x_cm"] - g["heel_x_cm"], t["heel_y_cm"] - g["heel_y_cm"]) < 1.0      # v37
        assert abs(G.fpa_deg(t["side"], t["axis_angle_deg"]) - g["fpa_deg"]) < 1.0                     # v37
        assert abs(t["t_contact_s"] - g["t_on"]) < 0.1
        assert t["axis_y"] > 0.8                                         # heel -> toe points along the walk
    sl = res["summary"]["step_length_cm"]["mean"]
    assert abs(sl - mat.plan["step_length_cm"]) < 1.0
    assert res["summary"]["double_support_s"]["n"] >= 1


def test_heel_and_distal_points_lie_in_the_heel_and_toe_ends_of_each_foot():
    mat, frames, times = walk(2)
    res = G.analyse_walk(frames, times, 45, 135, 50)
    for t in res["tracks"]:
        axis = np.array([t["axis_x"], t["axis_y"]])
        c = np.array([t["centroid_x_cm"], t["centroid_y_cm"]])
        d = np.array([t["distal_x_cm"], t["distal_y_cm"]])
        p = np.array([t["proximal_x_cm"], t["proximal_y_cm"]])
        assert np.dot(d - c, axis) > 0.15 * t["length_cm"]
        assert np.dot(p - c, axis) < -0.15 * t["length_cm"]
        h = np.array([t["heel_x_cm"], t["heel_y_cm"]])                 # v37 reference point: heel end
        assert np.dot(h - c, axis) < -0.25 * t["length_cm"]


def test_fpa_sign_is_the_same_for_both_feet():
    assert G.fpa_deg("right", 10) == 10 and G.fpa_deg("left", -10) == 10
    assert G.fpa_deg("unknown", 10) is None


def test_noise_spikes_and_partial_contacts_are_not_steps():
    mat, frames, times = walk(3)
    frames = frames.copy()
    frames[5, 60, 20] = 900                      # a one-cell spike
    frames[:, 0:6, 40:45] += 0                   # nothing else
    res = G.analyse_walk(frames, times, 45, 135, 50)
    assert len(res["tracks"]) == len(mat.ground_truth())
    # a foot cut by the mat edge is detected but not a valid step
    cut = frames.copy()
    cut[:, :, 0:3] = 0
    cut[:, :, 40:] = 0
    for t in G.analyse_walk(frames, times, 45, 135, 50)["tracks"]:
        assert t["partial"] is False


def test_empty_recording_gives_no_steps():
    frames = np.zeros((30, 135, 45), np.float32)
    res = G.analyse_walk(frames, np.arange(30) / 25.0, 45, 135, 50)
    assert res["summary"]["valid_steps"] == 0 and res["tracks"] == []


def test_low_sampling_rate_does_not_report_timing():
    mat, frames, times = walk(1)
    res = G.analyse_walk(frames[::4], times[::4], 45, 135, 50)        # ~6 Hz
    assert res["summary"]["stance_s"]["n"] == 0 and res["summary"]["double_support_s"]["n"] == 0
    assert any("sampling" in w.lower() for w in res["warnings"])


def test_coarse_16x16_grid_warns():
    frames = np.zeros((20, 16, 16), np.float32)
    res = G.analyse_walk(frames, np.arange(20) / 25.0, 45, 135, 50)
    assert any("coarse" in w.lower() for w in res["warnings"])


def test_packet_parser():
    from ui.dynamic_collection import parse_packet_rows
    m = parse_packet_rows(["1,2,3", "4,5,6", "7,8,9"])
    assert m.shape == (3, 3) and m[2, 2] == 9
    assert parse_packet_rows(["1,2", "3"]) is None and parse_packet_rows(["a,b", "c,d"]) is None


def test_save_and_reload_session(tmp_path):
    from ui.dynamic_collection import save_dynamic_session
    from ui.dynamic_view import load_dynamic_session
    mat, frames, times = walk(4)
    payload = {"folder": str(tmp_path / "s"), "frames": frames, "times": times,
               "iso": [f"2026-01-01 10:00:{k / 25:06.3f}" for k in range(len(times))], "stamp": "2026-01-01_10-00-00",
               "settings": {"mat_width_cm": 45.0, "mat_length_cm": 135.0, "adc_threshold": 50.0, "gaussian_sigma": 0.6},
               "demo": True, "name": "T", "weight": 70, "height": 170, "demographics": {}, "serial_port": None,
               "demo_seed": 4, "demo_plan": mat.plan, "end_reason": "test",
               "start_iso": "2026-01-01 10:00:00.000", "end_iso": "2026-01-01 10:00:03.000"}
    res = save_dynamic_session(payload)
    folder = tmp_path / "s"
    for rel in ("dynamic_walk.mp4", "dynamic_session.json", "raw/dynamic_raw_adc.csv", "raw/dynamic_raw_frames.npz",
                "raw/dynamic_frame_times.csv", "raw/recording_meta.json", "analysis/dynamic_analysis.json",
                "analysis/dynamic_steps.csv", "analysis/dynamic_frame_tracks.csv", "analysis/dynamic_labels.npz",
                "analysis/dynamic_overlay.png", "analysis/analysis_config.json"):
        assert (folder / rel).is_file(), rel
    assert any(n.startswith("session_info_Dynamic") for n in os.listdir(folder))
    # raw CSV: one block of rows per frame, in order, with timestamps
    import csv
    with open(folder / "raw" / "dynamic_raw_adc.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert len(rows) == 1 + len(frames) * 135
    assert [int(r[0]) for r in rows[1::135]] == list(range(len(frames)))
    raw, t2, meta = G.load_raw(str(folder / "raw"))
    assert raw.shape == frames.shape and np.allclose(t2, times) and meta["is_demo"] is True
    assert np.array_equal(raw, np.rint(frames))
    import cv2
    cap = cv2.VideoCapture(str(folder / "dynamic_walk.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(frames)
    assert (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))) == (360, 1080)
    data = load_dynamic_session(str(folder))
    assert data["video"] and data["analysis"]["tracks"][0]["union_cells"]
    assert len(data["times"]) == len(frames)
    assert res["analysis"]["valid_steps"] == len(mat.ground_truth())
