"""Plantar Pose Analysis 1.2 - the pose parameters, their CSV files, the front_ / side_ files of one camera.

    pose/analysis.py   every parameter with its sign (synthetic skeletons with a known posture: pose_synth.py)
    core/camera.py     one camera for both views -> front_<test> and side_<test> files
    pose/clips.py      twins share the keypoints, skeleton video names, older tables written again
    ui/pose_manager    front before side, the skeleton video right after the analysis
"""
import csv
import json
import os
import shutil

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

import pose_synth as SY
from pose import analysis as A
from pose import clips as C
from pose import media as M
from pose.engine import MODELS

B25 = MODELS["BODY_25"]


def med(series, key):
    return float(np.nanmedian(series[key + "_smooth"]))


# =====================================================================================================
# parameters and signs
# =====================================================================================================
@pytest.mark.parametrize("facing", [True, False])
def test_front_view_signs(facing):
    kp = SY.front(toe_out=(12, -8), knee_out=(6, -5), pelvis=3, shoulder=-2, head=4, lean=5, facing=facing)
    s = A.compute_series(kp, 30, B25, view="front", height_cm=170)
    assert s["context"]["lat"] == (-1.0 if facing else 1.0)        # where the person's right side is
    assert med(s, "right_ankle_turn") == pytest.approx(12, abs=0.3)     # toe outward: +
    assert med(s, "left_ankle_turn") == pytest.approx(-8, abs=0.3)      # toe inward: -
    assert med(s, "right_knee_align") == pytest.approx(6, abs=0.3)      # bow-leg: +
    assert med(s, "left_knee_align") == pytest.approx(-5, abs=0.3)      # knock-knee: -
    assert med(s, "pelvic_tilt") == pytest.approx(3, abs=0.2)           # right hip higher: +
    assert med(s, "shoulder_tilt") == pytest.approx(-2, abs=0.2)
    assert med(s, "head_tilt") == pytest.approx(4, abs=0.3)
    assert med(s, "trunk_side") == pytest.approx(5, abs=0.3)            # toward the person's right: +
    assert "right_ankle_flex" not in s and "plumb_ear_cm" not in s     # side-view parameters are not computed


@pytest.mark.parametrize("face", [1.0, -1.0])
def test_side_view_signs(face):
    kp = SY.side(face=face, dorsi=(10, -15), thigh=(20, -5), lean=6, head_fwd=12)
    s = A.compute_series(kp, 30, B25, view="side", height_cm=170)
    assert s["context"]["fwd"] == face
    assert med(s, "right_ankle_flex") == pytest.approx(10, abs=0.3)     # toes up: +
    assert med(s, "left_ankle_flex") == pytest.approx(-15, abs=0.3)     # toes down: -
    assert med(s, "right_thigh") == pytest.approx(20, abs=0.3)          # knee forward: +
    assert med(s, "left_thigh") == pytest.approx(-5, abs=0.3)
    assert med(s, "trunk_forward") == pytest.approx(6, abs=0.3)
    assert med(s, "head_forward") == pytest.approx(12, abs=1.0)
    assert med(s, "head_forward_cm") > 0 and med(s, "plumb_hip_cm") < 0 < med(s, "plumb_ear_cm")
    assert "right_ankle_turn" not in s and "pelvic_tilt" not in s


def test_cm_values_need_the_height():
    kp = SY.front()
    with_h = A.compute_series(kp, 30, B25, view="front", height_cm=170)
    without = A.compute_series(kp, 30, B25, view="front", height_cm=None)
    assert np.isfinite(with_h["context"]["px_per_cm"]) and not np.isfinite(without["context"]["px_per_cm"])
    assert np.isfinite(with_h["sway_hip_cm"]).any() and not np.isfinite(without["sway_hip_cm"]).any()
    assert med(without, "pelvic_tilt") == pytest.approx(med(with_h, "pelvic_tilt"))      # angles need no height


@pytest.mark.parametrize("fps", [30.0, 10.0])
def test_marching_steps_and_cadence(fps):
    n = int(10 * fps)
    s = A.compute_series(SY.side(n=n, fps=fps, march=True), fps, B25, view="side", height_cm=170)
    m = s["stats"]["marching"]
    assert (m["steps_right"], m["steps_left"]) == (10, 10) and m["cadence_steps_min"] == pytest.approx(120, abs=3)
    assert 15 < m["knee_lift_right_cm"] < 25 and abs(m["knee_lift_symmetry_pct"]) < 5
    assert m["thigh_peak_right_deg"] > 45
    assert s["right_foot_up"].sum() > 0 and set(np.unique(s["right_foot_up"])) <= {0.0, 1.0}
    still = A.compute_series(SY.side(n=n, fps=fps), fps, B25, view="side", height_cm=170)
    assert still["stats"]["marching"]["steps_total"] == 0


@pytest.mark.parametrize("fps,face", [(30.0, 1.0), (30.0, -1.0), (10.0, 1.0)])
def test_walking_heel_strikes(fps, face):
    n = int(6 * fps)
    s = A.compute_series(SY.side(n=n, fps=fps, face=face, walk_speed=110.0, swing=25.0), fps, B25, view="side",
                         height_cm=170)
    g = s["stats"]["gait"]
    assert g["walking"] == face
    for side in ("right", "left"):
        assert g[f"heel_strikes_{side}"] >= 5
        assert g[f"stride_time_{side}_s"] == pytest.approx(1.0, abs=0.04)
        assert g[f"stance_time_{side}_s"] == pytest.approx(0.5, abs=0.06)
        assert g[f"swing_time_{side}_s"] == pytest.approx(0.5, abs=0.06)
    assert g["step_time_s"] == pytest.approx(0.5, abs=0.04) and g["cadence_steps_min"] == pytest.approx(120, abs=4)
    assert s["right_heel_strike"].sum() == g["heel_strikes_right"]
    standing = A.compute_series(SY.side(n=n, fps=fps), fps, B25, view="side", height_cm=170)
    assert standing["stats"]["gait"]["walking"] == 0 and standing["stats"]["gait"]["heel_strikes_right"] == 0


def test_sway_and_eyes_closed_open_ratio(tmp_path):
    t = np.arange(300) / 30.0
    rows = {}
    for phase, amp in (("EyesOpen", 0.5), ("EyesClosed", 1.0)):
        s = A.compute_series(SY.front(n=300, sway=amp * np.sin(2 * np.pi * 0.3 * t)), 30, B25, view="front",
                             height_cm=170)
        sway = s["stats"]["sway"]
        scale = 4.0 / s["context"]["px_per_cm"]                    # pose_synth draws 4 px per cm
        assert sway["hip_rms_cm"] == pytest.approx(amp / np.sqrt(2) * scale, rel=0.08)
        assert sway["hip_path_cm"] == pytest.approx(4 * amp * 0.3 * 10 * scale, rel=0.12)   # 4 x amplitude per cycle
        path = tmp_path / f"front_{phase}_summary.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(A.SUMMARY_HEAD)
            w.writerows(A.summary_table(s, {"detection_pct": 100, "mean_confidence": 0.9}, {"file": phase}))
        rows[phase] = str(path)
    out = A.write_folder_summary(str(tmp_path), [("EyesOpen", "front", "front_EyesOpen.mp4", rows["EyesOpen"]),
                                                 ("EyesClosed", "front", "front_EyesClosed.mp4", rows["EyesClosed"])])
    table = A.read_summary(out)
    ratio = {r["parameter"]: float(r["value"]) for r in table if r["section"] == "romberg"}
    assert ratio["hip_rms_cm"] == pytest.approx(2.0, rel=0.05) and ratio["hip_path_cm"] == pytest.approx(2.0, rel=0.08)


def test_csv_has_every_parameter_of_its_view():
    for view in ("front", "side", "both"):
        s = A.compute_series(SY.side(n=60) if view == "side" else SY.front(n=60), 30, B25, view=view, height_cm=170)
        head, rows = A.frame_table(s)
        assert len(rows) == 60 and len(rows[0]) == len(head)
        for key in A.keys_for(view):
            assert A.BY_KEY[key].column in head, (view, key)
        assert ("right_ankle_turn_deg" in head) == (view != "side")
        assert ("right_ankle_flex_deg" in head) == (view != "front")
        assert "right_ankle_raw_deg" in head and "right_knee_flexion" in head     # the 1.1 values are kept
    # every group has a show / hide switch with a default in the settings
    import app_settings
    assert all(("pose_show_" + g) in app_settings.DEFAULTS for g in A.GROUP_KEYS)
    assert app_settings.DEFAULTS["pose_show_knee_align"] is False and app_settings.DEFAULTS["pose_auto_skeleton"]


def test_skeleton_video_text_is_ascii_and_beside_the_skeleton():
    assert M._ascii("Sway · hip: +1.0 cm · 2°") == "Sway - hip: +1.0 cm - 2 deg"
    kp = np.zeros((25, 3))
    kp[:, 0], kp[:, 1], kp[:, 2] = np.linspace(40, 90, 25), np.linspace(50, 300, 25), 0.9   # skeleton on the left
    frame = np.full((360, 640, 3), 90, np.uint8)
    img = M.compose(frame, kp, B25, target_h=360, lines=["Right knee: 176.3 deg", "Pelvic tilt: -9.8 deg L up"])
    right = img[:, 640:]
    text_cols = np.nonzero((right[:60] > 200).all(axis=2).any(axis=0))[0]
    assert text_cols.size and text_cols.min() > 320                    # moved to the free (right) side


# =====================================================================================================
# one camera, two files
# =====================================================================================================
from test_pose_merge import picture_engine, write_session_clip          # noqa: E402  (the dot-reading network)


def _one_camera_session(tmp_path, test="Dynamic"):
    """A session whose one camera recorded front_side_Walk.avi, saved by 1.2: front_Walk.avi + side_Walk.avi."""
    from core import camera as CAM
    session = str(tmp_path / "Asha" / "Dynamic_Analysis" / "20-11-2026_10-00")
    write_session_clip(session, n=40)
    cam = os.path.join(session, "Camera")
    meta = json.load(open(os.path.join(cam, CAM.META_NAME), encoding="utf-8"))
    fact = dict(meta["clips"][0], stream="front_side")
    facts = CAM.split_shared([fact], cam)
    meta["clips"], meta["test"] = facts, test
    with open(os.path.join(cam, CAM.META_NAME), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return session, facts


def test_one_camera_is_saved_as_front_and_side(tmp_path):
    from core import camera as CAM
    session, facts = _one_camera_session(tmp_path)
    cam = os.path.join(session, "Camera")
    assert [(f["file"], f["views"], f["same_as"]) for f in facts] == [
        ("front_Walk.avi", ["front"], "side_Walk.avi"), ("side_Walk.avi", ["side"], "front_Walk.avi")]
    assert not os.path.exists(os.path.join(cam, "front_side_Walk.avi"))
    with open(os.path.join(cam, "front_Walk.avi"), "rb") as a, open(os.path.join(cam, "side_Walk.avi"), "rb") as b:
        assert a.read() == b.read()
    one = {"file": "front_X.avi", "views": ["front"], "stream": "front"}
    assert CAM.split_shared([one], cam) == [one]                       # a camera of one view: unchanged


def test_twins_share_the_keypoints_and_get_their_own_view(tmp_path):
    session, _facts = _one_camera_session(tmp_path)
    front, side = C.session_clips(session)
    assert (front.view, side.view) == ("front", "side") and C.twin_of(side).key == front.key
    eng = picture_engine()
    r_front = C.analyse(front, eng, speed="fast")
    calls = eng.net.calls
    r_side = C.analyse(side, eng, speed="fast")
    assert eng.net.calls == calls                                      # OpenPose did not run again
    assert C.read_info(side)["keypoints_from"] == "front_Walk.avi" and C.status(side) == "done"
    assert np.array_equal(r_front["kps"], r_side["kps"], equal_nan=True)
    assert "right_ankle_turn" in r_front["series"] and "right_ankle_flex" in r_side["series"]
    # another speed is not taken over: the side clip is analysed itself
    C.delete_result(side)
    C.analyse(side, eng, speed="accurate")
    assert eng.net.calls > calls and "keypoints_from" not in (C.read_info(side) or {})
    # the folder table lists both views
    table = A.read_summary(os.path.join(session, "Camera", "pose", A.FOLDER_SUMMARY))
    assert {r["view"] for r in table} == {"front", "side"}


def test_skeleton_video_names_and_delete(tmp_path):
    session, _facts = _one_camera_session(tmp_path)
    front, side = C.session_clips(session)
    eng = picture_engine()
    for clip in (front, side):
        C.analyse(clip, eng, speed="fast")
    cam = os.path.join(session, "Camera")
    old = os.path.join(cam, "pose", "front_Walk_skeleton.mp4")         # a 1.1 export
    open(old, "wb").write(b"x")
    paths = [C.export_skeleton_video(C.load_result(c), groups=["knee", "ankle"]) for c in (front, side)]
    assert [os.path.basename(p) for p in paths] == ["front_skeleton_Walk.mp4", "side_skeleton_Walk.mp4"]
    assert all(os.path.dirname(p) == cam for p in paths) and not os.path.exists(old)
    cap = cv2.VideoCapture(paths[0])
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40
    cap.release()
    assert not [n for n in os.listdir(cam) if "writing" in n]           # written elsewhere, moved in whole
    assert set(paths) <= set(C.output_paths(front) + C.output_paths(side))
    C.delete_result(front)
    assert not os.path.exists(paths[0]) and os.path.exists(paths[1]) and os.path.isfile(front.path)
    # a clip of view "both" (one camera, before 1.2) keeps its own name
    legacy = str(tmp_path / "old")
    write_session_clip(legacy, n=20)
    clip = C.session_clips(legacy)[0]
    C.analyse(clip, eng, speed="fast")
    p = C.export_skeleton_video(C.load_result(clip))
    assert os.path.basename(p) == "front_side_skeleton_Walk.mp4"


def test_older_tables_are_written_again_from_the_keypoints(tmp_path):
    session, _facts = _one_camera_session(tmp_path)
    front = C.session_clips(session)[0]
    C.analyse(front, picture_engine(), speed="fast")
    f = front.files()
    info = json.load(open(f["json"], encoding="utf-8"))
    info.pop("export_version")
    json.dump(info, open(f["json"], "w", encoding="utf-8"))
    os.remove(f["summary"])
    r = C.load_result(front)
    assert r["upgraded"] and os.path.isfile(f["summary"])
    assert json.load(open(f["json"], encoding="utf-8"))["export_version"] == C.EXPORT_VERSION
    assert C.load_result(front)["upgraded"] is False


def test_takes_group_front_and_side(tmp_path):
    session, _facts = _one_camera_session(tmp_path)
    clips = C.session_clips(session)
    (take,) = C.takes(clips)
    assert [v for v, _c in take.panels()] == ["front", "side"] and take.view_text == "Front + side camera"
    legacy = str(tmp_path / "old")
    write_session_clip(legacy, n=10)
    (old,) = C.takes(C.session_clips(legacy))
    assert [v for v, _c in old.panels()] == ["both"] and old.front is old.side


# =====================================================================================================
# the queue
# =====================================================================================================
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from ui import workers
    workers.init()
    return app


@pytest.mark.parametrize("auto", [True, False])
def test_queue_front_first_and_skeleton_after_analysis(qapp, tmp_path, monkeypatch, auto):
    import time
    import app_settings
    monkeypatch.setitem(app_settings._current, "pose_auto_skeleton", auto)
    from ui.pose_manager import PoseManager
    session, _facts = _one_camera_session(tmp_path)
    front, side = C.session_clips(session)
    mgr = PoseManager(engine_factory=picture_engine)
    order = []
    mgr.finished.connect(lambda key, _s, state: order.append((key, state)))
    assert mgr.queue([front, side], first=True, again=True) == 2
    end = time.monotonic() + 120
    while (mgr.busy() or len(order) < 2) and time.monotonic() < end:
        qapp.processEvents()
        time.sleep(0.02)
    qapp.processEvents()
    assert order == [(front.key, "done"), (side.key, "done")]          # front first: the side reuses its keypoints
    assert C.read_info(side)["keypoints_from"] == os.path.basename(front.path)
    for clip in (front, side):
        assert (clip.skeleton_file() is not None) == auto
    mgr.shutdown()
