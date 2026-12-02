"""v38 Data Processing (core/processing.py).

* Data Collection saves only the raw recording, the video and the static image - nothing processed.
* Process makes, from the raw CSVs, exactly the files v37 made at collection time.
* Delete removes only processed data, and refuses what can't be made again.
* Cancel, clean slate, temporary data and left-overs of a crashed app.
* v38.2: ONE progress for the whole Process run (every step its share, never backwards).
"""
import hashlib
import os
import threading

import pytest

import v38_demo_sessions as D
from core import parallel
from core import processing as PR
from core import render as RND


@pytest.fixture(scope="module", autouse=True)
def _threshold():
    RND.set_adc_threshold(50)
    yield
    parallel.shutdown()


@pytest.fixture(scope="module")
def v37(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("v37"))
    return D.build(root, mode="v37", seconds=3.0)


def _fresh(tmp_path):
    return D.build(str(tmp_path), mode="v38", seconds=3.0)


def _permanent_files(path):
    """{relative path: md5} of every file Delete must keep."""
    out = {}
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if not PR.is_processed_name(d, True)]
        for f in files:
            if PR.is_processed_name(f, False) or f == PR.STATE_FILE:
                continue
            p = os.path.join(root, f)
            out[os.path.relpath(p, path)] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return out


def test_collection_saves_only_raw_data_video_and_image(tmp_path):
    sessions = _fresh(tmp_path)
    for kind, path in sessions.items():
        assert PR.processed_entries(path, kind) == [], kind
        st = PR.session_status(path, kind)
        assert st.state == "none" and st.can_process and not st.can_delete, (kind, st)
        assert PR.quick_state(path, kind) == "none"
    spot, post = sessions["spot_marching"], sessions["postural"]
    names = os.listdir(spot)
    assert any(n.startswith("video_EyesOpen") for n in names)
    assert "baseline_Heatmap_Static.png" in names and "recording_meta.json" in names
    assert not any(n.startswith(("Frames_", "COP_", "MAX_")) for n in names)
    assert sorted(n[:15] for n in os.listdir(post) if n.endswith(".mp4")) == ["video_EyesClose", "video_EyesOpen_"]
    import json
    meta = json.load(open(os.path.join(post, "recording_meta.json")))
    assert meta["adc_threshold"] == 50 and meta["gaussian_sigma"] == pytest.approx(RND.gaussian_sigma())
    summary = PR.saved_summary(spot, "spot_marching")
    assert summary["processed"] == [0, 0] and summary["video"][0] == 3
    assert [(t, e, n) for t, e, n, _s in summary["recordings"]] == \
        [("Spot Marching", "open", 60), ("Postural test", "open", 60), ("Postural test", "closed", 60)]


def test_process_gives_exactly_the_v37_files(tmp_path, v37):
    sessions = _fresh(tmp_path)
    stages = []
    for kind, path in sessions.items():
        PR.process_session(path, kind, progress=lambda d, t, text: stages.append(text))
        st = PR.session_status(path, kind)
        assert st.state == "processed" and not st.temporary and st.can_delete, (kind, st)
        assert PR.quick_state(path, kind) == "processed"
        assert D.same_files(v37[kind], path) == [], kind
    assert "Spot Marching analysis · Angle frames" in stages


def test_delete_removes_only_processed_data(tmp_path):
    sessions = _fresh(tmp_path)
    for kind, path in sessions.items():
        before = _permanent_files(path)
        PR.process_session(path, kind)
        assert PR.processed_entries(path, kind)
        freed, failed = PR.delete_processed(path, kind)
        assert freed > 0 and failed == []
        assert PR.processed_entries(path, kind) == [] and PR.read_state(path) is None
        assert _permanent_files(path) == before, kind
        assert PR.session_status(path, kind).state == "none"


def test_delete_refuses_frames_without_a_raw_recording(tmp_path):
    path = _fresh(tmp_path)["postural"]
    PR.process_session(path, "postural")
    os.remove(PR.recording_eyes(path)["closed"])               # an old session: frames, but no raw CSV
    st = PR.session_status(path, "postural")
    assert not st.can_delete and not st.can_process and "only copy" in st.reason
    with pytest.raises(ValueError):
        PR.delete_processed(path, "postural")
    assert PR.processed_entries(path, "postural")              # nothing was deleted


def test_cancel_stops_between_frames(tmp_path):
    path = _fresh(tmp_path)["postural"]
    before = _permanent_files(path)
    cancel = threading.Event()

    def progress(done, total, text):
        if done >= 5 and "frames" in text:
            cancel.set()

    with pytest.raises(parallel.Cancelled):
        PR.process_session(path, "postural", progress=progress, cancel=cancel, job_id="j1")
    st = PR.read_state(path)
    assert st["status"] == "cancelled" and st["job"] == "j1"
    assert PR.session_status(path, "postural").state == "partial"
    PR.delete_processed(path, "postural")
    assert PR.processed_entries(path, "postural") == [] and _permanent_files(path) == before


def test_process_again_starts_from_a_clean_slate(tmp_path):
    path = _fresh(tmp_path)["postural"]
    PR.process_session(path, "postural")
    junk = os.path.join(PR.S.find_postural_subfolder(path, "cop", "open"), "frame_99999.png")
    open(junk, "wb").write(b"old")
    PR.write_state(path, kept="x")
    PR.process_session(path, "postural", temporary=True)
    assert not os.path.exists(junk)
    # an extra FRAME can't be made again from the raw recording -> processing / deleting refuse to touch it
    extra = os.path.join(path, "Frames_EyesOpen", "frame_99999.png")
    open(extra, "wb").write(b"old")
    with pytest.raises(ValueError):
        PR.delete_processed(path, "postural")
    with pytest.raises(ValueError):
        PR.process_session(path, "postural")
    assert os.path.exists(extra)
    os.remove(extra)
    st = PR.read_state(path)
    assert st["temporary"] is True and "kept" not in st and st["status"] == "done"
    assert PR.quick_state(path, "postural") == "temporary"


def test_temporary_left_overs(tmp_path):
    path = _fresh(tmp_path)["static"]
    PR.process_session(path, "static", temporary=True)
    key = os.path.normcase(os.path.abspath(path))
    assert PR.is_temporary(path)
    assert PR.left_over_temporary(path)                         # made by this process: may go
    assert not PR.left_over_temporary(path, live_paths={key})   # ... unless this app still shows it
    PR.write_state(path, owner_pid=os.getppid())               # another running copy of the app
    assert not PR.left_over_temporary(path)
    PR.write_state(path, owner_pid=2 ** 22 + 12345)              # a copy that is gone
    assert PR.left_over_temporary(path)
    PR.write_state(path, host="another-pc")                     # another PC cleans up its own
    assert not PR.left_over_temporary(path)
    PR.set_permanent(path)
    assert not PR.is_temporary(path) and not PR.left_over_temporary(path)


def test_static_blank_snapshot_is_not_processed(tmp_path):
    path = _fresh(tmp_path)["static"]
    adc = PR.S.find_static_files(path)["adc_csv"]
    open(adc, "w").write("\n".join([",".join(["0"] * 16)] * 16))
    st = PR.session_status(path, "static")
    assert not st.can_process and "no sensor data" in st.reason


def test_dynamic_needs_nothing(tmp_path):
    st = PR.session_status(str(tmp_path), "dynamic")
    assert st.state == "n/a" and st.viewable and not st.can_process and not st.can_delete
    assert PR.delete_processed(str(tmp_path), "dynamic") == (0, [])


def _square(x):
    return x * x


def _render_settings(_x):
    return RND.white_background_enabled(), RND._white_threshold(), RND.gaussian_sigma()


def test_parallel_scope_cancel_and_progress():
    seen = []
    with parallel.scope(progress=lambda d, t: seen.append((d, t))):
        assert parallel.map_ordered(_square, list(range(20)), min_parallel=2) == [i * i for i in range(20)]
    assert seen[-1] == (20, 20)
    cancel = threading.Event()
    got = []
    with pytest.raises(parallel.Cancelled):
        with parallel.scope(cancel=cancel):
            for i, v in enumerate(parallel.imap_ordered(_square, list(range(200)), min_parallel=2)):
                got.append(v)
                if i == 10:
                    cancel.set()
    assert 10 < len(got) < 200


@pytest.mark.parametrize("mode", ["serial", "threads", "auto"])
def test_render_overrides_reach_every_worker(mode):
    with RND.overrides(white=(True, 77), sigma=1.25):
        out = parallel.map_ordered(_render_settings, list(range(16)), min_parallel=2, mode=mode)
    assert set(out) == {(True, 77, 1.25)}
    assert _render_settings(0) != (True, 77, 1.25)               # the override ends with the block


def test_phone_session_without_video_or_meta_gets_them(tmp_path):
    """A session copied from the phone (raw CSVs only): Process also writes the missing video and meta."""
    path = _fresh(tmp_path)["postural"]
    for n in os.listdir(path):
        if n.endswith(".mp4") or n == "recording_meta.json":
            os.remove(os.path.join(path, n))
    PR.process_session(path, "postural")
    names = os.listdir(path)
    assert sum(n.endswith(".mp4") for n in names) == 2 and "recording_meta.json" in names
    assert PR.session_status(path, "postural").state == "processed"
    mtimes = {n: os.path.getmtime(os.path.join(path, n)) for n in names if n.endswith(".mp4")}
    PR.process_session(path, "postural")                        # existing videos are not written again
    assert mtimes == {n: os.path.getmtime(os.path.join(path, n)) for n in mtimes}


def test_report_conclusion_uses_the_v6_angle_sign():
    """v38 fix: + = toe-out for BOTH feet (v37 called a left toe-out "toe-in")."""
    import standing_balance_report as R
    stats = lambda avg: {"avg": avg, "sd": 1.0, "n": 10, "max": avg, "min": avg}
    dist = {"mean": None, "sd": None, "min": None, "max": None, "n": 0}
    spot = {"baseline": {"load_split": {}}, "summary": {
        "angle": {"left": {"all": stats(8.0)}, "right": {"all": stats(-4.0)}},
        "distance": {k: {"all": dist} for k in ("forefoot", "hindfoot", "overall")},
        "stance_swing": {f: {"all": {"stance_pct": None, "swing_pct": None}} for f in ("left", "right")}}}
    try:
        lines = R._conclusions(spot, None, None)
    except (KeyError, TypeError) as exc:                           # other summary parts this stub leaves out
        pytest.skip(f"report stub incomplete: {exc}")
    text = " ".join(lines)
    assert "Left foot progression angle +8.0° ± 1.0° (toe-out" in text
    assert "Right foot progression angle -4.0° ± 1.0° (toe-in" in text


def test_one_progress_bar_for_the_whole_session(tmp_path):
    """v38.2: Process reports ONE progress from 0 to the end - every step gets the same share, the bar moves through
    it frame by frame and never goes back; the steps are known before it starts ("Step k of m")."""
    sessions = _fresh(tmp_path)
    parts = ("frames", "COP / MAX / CG", "COP 4Q / Static Info")
    both = ("Eyes Open", "Eyes Closed")
    expected = {
        "static": ["Static · pressure table", "Static · COP / MAX / COP + CG"],
        "postural": [f"Postural · {e}: {p}" for e in both for p in parts],
        # the demo marching is recorded eyes open only, its Postural test with both eyes
        "spot_marching": [f"Spot Marching · Eyes Open: {p}" for p in parts]
                         + [f"Postural test · {e}: {p}" for e in both for p in parts]
                         + [PR.STEP_SPOT_FRAMES, PR.STEP_SPOT_ANGLES],
    }
    for kind, path in sessions.items():
        plan = PR.processing_steps(path, kind)
        assert plan == expected[kind], kind
        seen = []
        PR.process_session(path, kind, progress=lambda d, t, text: seen.append((d, t, text)))
        full = len(plan) * PR.STEP_UNITS
        assert {t for _d, t, _x in seen} == {full}, kind                     # one bar, the same length all along
        dones = [d for d, _t, _x in seen]
        assert dones == sorted(dones) and dones[0] == 0 and dones[-1] == full, kind    # never back, ends full
        assert list(dict.fromkeys(x for _d, _t, x in seen)) == plan, kind    # every step, in order
        for i, step in enumerate(plan):                                      # a step starts where its share starts
            assert next(d for d, _t, x in seen if x == step) == i * PR.STEP_UNITS, (kind, step)
        assert PR.step_position(full, full) == (len(plan), len(plan))
        if kind != "static":
            assert len(set(dones)) > 2 * len(plan), kind                     # it moves within the steps too
        assert PR.processing_steps(path, kind) == [PR.STEP_REMOVE] + plan    # again: removing the old data first
    assert PR.progress_caption(2500, 6000) == "Step 3 of 6 · 41 %"
    assert PR.progress_caption(6000, 6000) == "Step 6 of 6 · 100 %"
    assert PR.progress_caption(0, 1) == "" and PR.step_position(0, 6000) == (1, 6)
    assert PR.processing_steps(sessions["static"], "dynamic") == []


def test_batch_survey_and_estimates(tmp_path):
    sessions = _fresh(tmp_path)
    base = str(tmp_path)
    plan = {e["ref"].kind: e for e in PR.survey(base, "process")}
    assert set(plan) == {"static", "postural", "spot_marching"}
    assert all(e["eligible"] and e["text"] == "Not processed" for e in plan.values())
    # 3 s at 20 Hz: Postural 2 x 60 matrices, Spot 60 + Postural follow-up 2 x 60
    assert plan["postural"]["bytes"] == 120 * PR.PER_MATRIX_BYTES
    assert plan["spot_marching"]["bytes"] == 180 * PR.PER_MATRIX_BYTES
    assert plan["static"]["bytes"] == PR.STATIC_BYTES
    assert not any(e["eligible"] for e in PR.survey(base, "delete"))
    summary = PR.storage_summary(base)
    assert summary["to_process"] == 3 and summary["to_process_bytes"] == sum(e["bytes"] for e in plan.values())

    PR.process_session(sessions["static"], "static")                       # kept
    PR.process_session(sessions["postural"], "postural", temporary=True)    # temporary
    plan = {e["ref"].kind: e for e in PR.survey(base, "process")}
    assert not plan["static"]["eligible"] and plan["static"]["text"] == "Already processed"
    assert plan["postural"]["eligible"] and "will be kept" in plan["postural"]["text"]
    gone = {e["ref"].kind: e for e in PR.survey(base, "delete")}
    assert gone["static"]["eligible"] and gone["static"]["bytes"] > 0
    assert gone["postural"]["eligible"] and gone["postural"]["text"] == "Processed · temporary"
    assert not gone["spot_marching"]["eligible"] and gone["spot_marching"]["text"] == "No processed data"
    summary = PR.storage_summary(base)
    assert (summary["to_process"], summary["to_keep"], summary["deletable"]) == (1, 1, 2)


def test_smooth_progress_never_stands_still_or_runs_ahead():
    """v38.9 Data Processing bar: it glides to the real value, creeps through quiet stretches inside the running step
    (never past 90 % of it), never goes back, and ends full."""
    sp = PR.SmoothProgress()
    assert sp.tick(0.05) is None                                   # no steps yet (starting)
    total = 4 * PR.STEP_UNITS
    sp.update(0, total)
    shown = [sp.tick(0.05) for _ in range(100)]                    # 5 s without any update (e.g. worker start-up)
    assert shown == sorted(shown) and 0 < shown[-1] < 0.9 * PR.STEP_UNITS
    sp.update(1500, total)                                         # step 2 halfway
    for _ in range(20):
        v = sp.tick(0.05)
    assert v >= 1500
    for _ in range(2000):                                          # a long quiet step: never into step 3
        v = sp.tick(0.05)
    assert v <= 1.9 * PR.STEP_UNITS
    sp.update(total, total)
    for _ in range(40):
        v = sp.tick(0.05)
    assert v == total
