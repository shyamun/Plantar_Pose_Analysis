"""v38.10 Settings -> Data Processing -> "Delete 1st 5 seconds" (core/eyes_open_cut.py).

Only the eyes-open video of a Postural test is cut (Postural sessions and the Postural test of Spot Marching sessions),
only in sessions without processed data, only once (the mark CSV), and nothing changes when it fails or is cancelled.
"""
import hashlib
import json
import os
import shutil
import threading

import pytest

import v38_demo_sessions as D
from core import eyes_open_cut as CUT
from core import processing as PR

pytestmark = pytest.mark.skipif(CUT.ffmpeg_exe() is None, reason="needs ffmpeg (python -m pip install imageio-ffmpeg)")

SECONDS = 8.0          # Postural phases of the demo sessions: 8 s at 20 Hz -> 160 frames, 100 of them are cut


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def tree(root):
    return {os.path.relpath(os.path.join(r, n), root): md5(os.path.join(r, n))
            for r, _dirs, names in os.walk(root) for n in names}


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    root = tmp_path_factory.mktemp("cut_demo")
    D.build(str(root / "data"), mode="v38", seconds=2.0, postural_seconds=SECONDS)
    return root / "data"


@pytest.fixture
def data(demo, tmp_path):
    """A fresh copy of the demo sessions: {"base", "postural", "spot_marching", "spot_postural"}."""
    base = tmp_path / "data"
    shutil.copytree(demo, base)
    post = base / "Demo" / "Postural_Analysis" / D.POSTURAL_TS
    spot = base / "Demo" / "Spot_Marching_Analysis" / D.SPOT_TS
    return {"base": str(base), "postural": str(post), "spot_marching": str(spot), "spot_postural": str(spot / "Postural")}


def eyes_open(folder):
    names = CUT.eyes_open_videos(folder)
    assert len(names) == 1
    return os.path.join(folder, names[0])


def test_cuts_only_the_eyes_open_postural_videos_once(data):
    before = tree(data["base"])
    plans = CUT.survey(data["base"])
    assert sorted((p.ref.kind, p.state) for p in plans) == [("postural", "todo"), ("spot_marching", "todo")]
    counts = CUT.plan_counts(plans)
    assert counts["todo"] == 2 and counts["postural"] == counts["spot_marching"] == 1
    assert counts["seconds"] == pytest.approx(2 * SECONDS)

    steps = []
    summary = CUT.cut_many(plans, progress=lambda h, t, part, label: steps.append((h, t, part)))
    assert len(summary["cut"]) == 2 and not summary["failed"] and not summary["skipped"]
    assert summary["seconds_removed"] == pytest.approx(10.0)
    assert summary["bytes_after"] < summary["bytes_before"]
    assert steps[0] == (0, 2, 0.0) and steps[-1][0] == 2
    assert all(b >= a for a, b in zip([s[0] + s[2] for s in steps[:-1]], [s[0] + s[2] for s in steps[1:-1]]))

    # only the two eyes-open Postural videos changed, and each got its mark; nothing else (raw CSV, meta, eyes-closed
    # video, the Spot Marching recording's own video) did
    after = tree(data["base"])
    changed = sorted(k for k in after if before.get(k) != after[k])
    rel = lambda folder, name: os.path.relpath(os.path.join(folder, name), data["base"])
    expected = sorted([rel(data["postural"], CUT.MARK), rel(data["spot_postural"], CUT.MARK),
                       os.path.relpath(eyes_open(data["postural"]), data["base"]),
                       os.path.relpath(eyes_open(data["spot_postural"]), data["base"])])
    assert changed == expected
    assert set(before) <= set(after)

    for folder in (data["postural"], data["spot_postural"]):
        frames, fps = CUT.video_info(eyes_open(folder))
        assert (frames, fps) == (int(SECONDS * 20) - 100, 20.0)
        mark = CUT.read_mark(folder)
        assert mark["mark"] == CUT.MARK
        assert mark["Video"] == os.path.basename(eyes_open(folder))
        assert (int(mark["Frames_Before"]), int(mark["Removed_Frames"]), int(mark["Frames_After"])) == (160, 100, 60)
        assert float(mark["Removed_Seconds"]) == 5.0 and mark["Cut_On"]
        assert not os.path.exists(os.path.join(folder, CUT.TEMP))

    # the second time: everything is skipped, nothing changes, and a direct cut is refused
    plans = CUT.survey(data["base"])
    assert [p.state for p in plans] == ["already", "already"]
    again = CUT.cut_many(plans)
    assert again["cut"] == [] and again["found"]["already"] == 2
    assert tree(data["base"]) == after
    with pytest.raises(RuntimeError, match="never cut twice"):
        CUT.cut_video(eyes_open(data["postural"]))
    head, lines = CUT.summary_lines(again)
    assert head == "No video was cut" and lines == ["Not cut (left as they are): 2 already cut"]


def test_the_cut_frames_are_the_old_frames_from_5_s_on(data):
    import cv2
    import numpy as np
    video = eyes_open(data["postural"])
    old = cv2.VideoCapture(video)
    frames = []
    while True:
        ok, frame = old.read()
        if not ok:
            break
        frames.append(frame)
    old.release()
    CUT.cut_video(video)
    new = cv2.VideoCapture(video)
    diff = lambda a, b: float(np.mean(np.abs(a.astype(np.int16) - b.astype(np.int16))))
    shifted = unshifted = 0.0
    for i in range(60):
        ok, frame = new.read()
        assert ok
        assert diff(frame, frames[100 + i]) < 1.5                # frame i of the cut video = frame 100 + i (5 s on)
        shifted += diff(frame, frames[100 + i])
        unshifted += diff(frame, frames[i])
    assert not new.read()[0]
    new.release()
    assert shifted < unshifted / 3                                   # and not the first frames again


def test_sessions_with_processed_data_are_skipped_until_it_is_deleted(data):
    frames = os.path.join(data["postural"], "Frames_EyesOpen")
    os.makedirs(frames)
    with open(os.path.join(frames, "frame_00000.png"), "wb") as f:
        f.write(b"stand-in")
    assert PR.processed_entries(data["postural"], "postural")
    video = eyes_open(data["postural"])
    h = md5(video)
    plans = {p.ref.kind: p for p in CUT.survey(data["base"])}
    assert plans["postural"].state == "processed" and "delete it first" in plans["postural"].text
    summary = CUT.cut_many(list(plans.values()))
    assert [label for label, _v in summary["cut"]] == [plans["spot_marching"].label]
    assert md5(video) == h and CUT.read_mark(data["postural"]) is None
    assert "1 with processed data" in CUT.summary_lines(summary)[1][0]

    shutil.rmtree(frames)                                   # its processed data is deleted: now it is cut
    plans = CUT.survey(data["base"])
    assert [p.state for p in plans if p.ref.kind == "postural"] == ["todo"]
    assert len(CUT.cut_many(plans)["cut"]) == 1 and md5(video) != h


def test_processed_data_that_appears_after_the_survey_stops_the_cut(data):
    plans = CUT.survey(data["base"])
    os.makedirs(os.path.join(data["spot_marching"], "Frames_EyesOpen"))   # processed meanwhile (Spot folder)
    summary = CUT.cut_many(plans)
    assert len(summary["cut"]) == 1 and summary["skipped"][0][0].startswith("Demo · Spot Marching")
    assert CUT.read_mark(data["spot_postural"]) is None


def test_notes_of_the_stand_alone_scripts_count_as_marks(data, tmp_path):
    with open(os.path.join(data["postural"], CUT.SCRIPT_NOTE), "w") as f:
        json.dump({"video": os.path.basename(eyes_open(data["postural"])), "frames_after": 60}, f)
    with open(os.path.join(data["spot_postural"], CUT.TRIM_NOTE), "w") as f:
        json.dump({"video": {"file": "video_EyesOpen_x.mp4", "cut": 100}}, f)
    assert {p.ref.kind: p.state for p in CUT.survey(data["base"])} == {"postural": "already", "spot_marching": "already"}
    with open(os.path.join(data["spot_postural"], CUT.TRIM_NOTE), "w") as f:
        json.dump({"csv": {"cut": 100}}, f)                                # a trim note without a video part
    assert {p.ref.kind: p.state for p in CUT.survey(data["base"])} == {"postural": "already", "spot_marching": "todo"}
    with open(os.path.join(data["spot_postural"], CUT.MARK), "w") as f:
        f.write("not a real csv\x00")                                       # an unreadable mark still counts
    assert {p.ref.kind: p.state for p in CUT.survey(data["base"])} == {"postural": "already", "spot_marching": "already"}


def test_cancel_and_failures_leave_the_video_unchanged(data, monkeypatch):
    video = eyes_open(data["postural"])
    h = md5(video)
    stop = threading.Event()

    def progress(x):
        if x > 0.3:
            stop.set()

    with pytest.raises(CUT.Cancelled):
        CUT.cut_video(video, progress=progress, cancel=stop)
    assert md5(video) == h and CUT.read_mark(data["postural"]) is None
    assert not os.path.exists(os.path.join(data["postural"], CUT.TEMP))

    monkeypatch.setattr(CUT, "MAX_MEAN_DIFF", -1.0)                        # the check after the encoding fails
    summary = CUT.cut_many(CUT.survey(data["base"]))
    assert len(summary["failed"]) == 2 and all("check failed" in why for _l, why in summary["failed"])
    assert md5(video) == h and CUT.read_mark(data["postural"]) is None
    monkeypatch.undo()

    def locked(src, dst, tries=20):                                         # Windows: the video is open elsewhere
        if dst.endswith(".mp4"):
            raise PermissionError(13, "in use")
        os.replace(src, dst)

    monkeypatch.setattr(CUT, "_replace", locked)
    with pytest.raises(RuntimeError, match="open in another program"):
        CUT.cut_video(video)
    assert md5(video) == h and CUT.read_mark(data["postural"]) is None      # the mark was taken back
    assert not os.path.exists(os.path.join(data["postural"], CUT.TEMP))


def test_claim_and_the_rest_of_a_cancelled_run(data):
    plans = CUT.survey(data["base"])
    released = []
    summary = CUT.cut_many(plans, claim=lambda p: "being processed right now" if p.ref.kind == "postural" else "",
                           release=lambda p: released.append(p.ref.kind))
    assert summary["skipped"] == [(plans[0].label if plans[0].ref.kind == "postural" else plans[1].label,
                                   "being processed right now")]
    assert len(summary["cut"]) == 1 and released == ["spot_marching"]

    stop = threading.Event()
    stop.set()
    summary = CUT.cut_many(CUT.survey(data["base"]), cancel=stop)
    assert summary["cancelled"] == 1 and summary["cut"] == []
    assert "1 cancelled" in CUT.summary_lines(summary)[1][-1]


def test_too_short_and_missing_videos(data):
    os.remove(eyes_open(data["spot_postural"]))
    shutil.rmtree(os.path.join(data["base"], "Demo", "Postural_Analysis"))
    short = os.path.join(data["base"], "Short", "Postural_Analysis", D.POSTURAL_TS)
    D.build(os.path.join(data["base"], "_short"), mode="v38", seconds=2.0, postural_seconds=4.0)
    shutil.copytree(os.path.join(data["base"], "_short", "Demo", "Postural_Analysis", D.POSTURAL_TS), short)
    shutil.rmtree(os.path.join(data["base"], "_short"))
    os.makedirs(os.path.join(data["base"], "NoTest", "Spot_Marching_Analysis", D.SPOT_TS))
    states = {(p.ref.patient, p.ref.kind): (p.state, p.text) for p in CUT.survey(data["base"])}
    assert states[("Short", "postural")] == ("problem", "The video is only 4.0 s long")
    assert states[("Demo", "spot_marching")][0] == "no_video"
    assert states[("NoTest", "spot_marching")] == ("no_video", "No Postural test in this Spot Marching session")
    assert CUT.cut_many(CUT.survey(data["base"]))["cut"] == []


def test_processing_after_the_cut_keeps_the_cut_video(data):
    """Process draws the frames from the raw CSV and never writes a video that is there: the 5 s stay cut."""
    CUT.cut_many(CUT.survey(data["base"]))
    video = eyes_open(data["postural"])
    h = md5(video)
    PR.process_session(data["postural"], "postural")
    assert PR.session_status(data["postural"], "postural").state == "processed"
    assert md5(video) == h and CUT.video_info(video)[0] == 60
    assert len(os.listdir(os.path.join(data["postural"], "Frames_EyesOpen"))) == int(SECONDS * 20)   # raw: whole
    assert CUT.survey(data["base"])[0].state in ("already", "processed")
    PR.delete_processed(data["postural"], "postural")
    assert os.path.isfile(os.path.join(data["postural"], CUT.MARK))         # Delete processed data keeps the mark


# ---------------------------------------------------------------- the button (real window, offscreen Qt)

def test_settings_button_progress_and_stats(tmp_path, monkeypatch):
    """The button in the real Settings dialog: looks, asks (stats), cuts in the background, shows the stats."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    import app_settings
    from PySide6.QtWidgets import QApplication
    from test_v38_gui import fake_box, wait
    from ui import settings_dialog as SD
    from ui import theme, workers
    qapp = QApplication.instance() or QApplication([])
    workers.init()
    saved = dict(app_settings._current)
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(app_settings, "REPORT_SETTINGS_PATH", str(tmp_path / "report_settings.json"))
    base = tmp_path / "data"
    sessions = D.build(str(base), mode="v38", seconds=2.0, postural_seconds=SECONDS)
    settings = app_settings.load()
    settings.update(base_directory=str(base), demo_mat_enabled=True, save_processed_permanently=False,
                    window_geometry="", report_window_enabled=False)
    theme.manager().apply(settings.get("theme"), settings.get("accent"), settings.get("plots_white"), notify=False)
    from ui.main_window import MainWindow
    win = MainWindow(settings)
    win.show()
    qapp.processEvents()
    try:
        mgr = win.processing
        dlg = SD.SettingsDialog(win)
        assert dlg.cut_btn.isEnabled() and dlg.cut_row.isHidden()
        monkeypatch.setattr(SD, "QMessageBox", fake_box(SD.QMessageBox.ButtonRole.DestructiveRole))
        dlg._cut_first_seconds()
        assert wait(qapp, lambda: mgr.cut_status() is not None and not mgr.cut_status()["running"], 180)
        assert wait(qapp, lambda: dlg.cut_label.text().startswith("Last Delete 1st 5 seconds: 2 videos cut"), 30)
        assert dlg.cut_btn.isEnabled() and dlg.cut_bar.isHidden() and not dlg.cut_row.isHidden()
        assert os.path.isfile(os.path.join(sessions["postural"], CUT.MARK))
        assert os.path.isfile(os.path.join(sessions["spot_marching"], "Postural", CUT.MARK))
        assert mgr.activity_text() == "" and not mgr._cutting
        dlg._cut_first_seconds()                       # again: nothing to cut (an information box), nothing changes
        assert wait(qapp, lambda: not dlg._cut_surveying, 60)
        assert len(mgr.cut_status()["summary"]["cut"]) == 2
        dlg.reject()
    finally:
        win.processing.cancel_all()
        win.processing.cancel_cut()
        win.close()
        app_settings._current.clear()
        app_settings._current.update(saved)
