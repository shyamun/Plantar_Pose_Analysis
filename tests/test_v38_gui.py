"""v38 in the real main window (offscreen Qt): Data Collection saves without processing, the Data Processing
page processes / deletes, temporary data goes when you leave a session or close the app, Data Retrieval follows.
"""
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PySide6")

import v38_demo_sessions as D
from core import processing as PR


def norm(p):
    return os.path.normcase(os.path.abspath(p))


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from ui import workers
    workers.init()
    return app


def wait(app, pred, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    app.processEvents()
    return pred()


def fake_box(answer):
    """A QMessageBox stand-in that 'clicks' the first button with role `answer`."""
    from PySide6.QtWidgets import QMessageBox

    class Box:
        Icon, StandardButton, ButtonRole = QMessageBox.Icon, QMessageBox.StandardButton, QMessageBox.ButtonRole

        def __init__(self, *a, **k):
            self._clicked = None

        def addButton(self, *a):
            b = object()
            if len(a) == 2 and a[1] == answer and self._clicked is None:
                self._clicked = b
            return b

        def exec(self):
            return 0

        def clickedButton(self):
            return self._clicked

        def __getattr__(self, name):            # setIcon, setText, setDefaultButton, ...
            return lambda *a, **k: None

    return Box


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    import app_settings
    saved = dict(app_settings._current)
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(app_settings, "REPORT_SETTINGS_PATH", str(tmp_path / "report_settings.json"))
    data = tmp_path / "data"
    sessions = D.build(str(data), mode="v38", seconds=2.0)
    settings = app_settings.load()
    settings.update(base_directory=str(data), demo_mat_enabled=True, save_processed_permanently=False,
                    postural_phase_open=2, postural_phase_pause=0, postural_phase_closed=2, postural_start_buffer=0,
                    spot_duration=2, spot_start_buffer=0, window_geometry="")
    settings["report_window_enabled"] = False
    from ui import theme
    theme.manager().apply(settings.get("theme"), settings.get("accent"), settings.get("plots_white"), notify=False)
    from ui.main_window import MainWindow
    win = MainWindow(settings)
    win.show()
    qapp.processEvents()
    yield win, sessions, qapp
    try:
        # a failed test may leave jobs behind: stop them, so closing never waits for a "close anyway?" answer
        win.processing.cancel_all()
        wait(qapp, lambda: win.processing.running_job() is None and not win.processing.queued_count(), 60)
        win.close()
    finally:
        app_settings._current.clear()
        app_settings._current.update(saved)


def _select(app, page, path, win):
    if page is win.processing_page:
        win.show_processing(path)
    else:
        win.show_session(path)
    assert wait(app, lambda: page.current is not None and norm(page.current.path) == norm(path), 30)


def test_process_release_keep_delete(window, monkeypatch):
    from ui import processing_page as PP
    from ui.retrieval_page import STATUS_ROLE
    win, sessions, app = window
    mgr, page, retr = win.processing, win.processing_page, win.retrieval
    post, static, spot = sessions["postural"], sessions["static"], sessions["spot_marching"]
    assert [b.text().strip() for b in win.topnav.buttons] == ["Data Collection", "Data Retrieval", "Data Processing",
                                                              "Pose Analysis"]       # Plantar Pose Analysis

    # ---- not processed: Data Processing offers Process, Data Retrieval sends you there
    _select(app, page, post, win)
    assert page.stack.currentWidget() is page.unprocessed and page.unprocessed.button.isEnabled()
    assert not page.delete_btn.isVisibleTo(page) and page.process_btn.isVisibleTo(page)
    assert page._items[norm(post)].data(0, STATUS_ROLE) == "none"
    _select(app, retr, post, win)
    assert retr.stack.currentWidget() is retr.notice and not retr.print_btn.isEnabled()

    # ---- Process (temporary by default) -> the Data Retrieval views, in both pages
    win.show_processing(post)
    page._process()
    assert mgr.job_for(post) is not None
    assert wait(app, lambda: mgr.job_for(post) is None and page.stack.currentWidget() is page.postural_view, 180)
    st = PR.session_status(post, "postural")
    assert st.state == "processed" and st.temporary
    assert page.keep_btn.isVisibleTo(page) and page.delete_btn.isVisibleTo(page) and page.print_btn.isEnabled()
    assert page._items[norm(post)].data(0, STATUS_ROLE) == "temporary"
    assert retr.stack.currentWidget() is retr.postural_view            # Data Retrieval re-opened it by itself

    # ---- leaving it deletes the temporary data (never the raw data / videos)
    kept_before = sorted(os.listdir(post))
    _select(app, page, static, win)
    assert wait(app, lambda: not PR.processed_entries(post, "postural") and not mgr.is_deleting(post), 60)
    assert PR.read_state(post) is None
    assert any(n.endswith(".mp4") for n in os.listdir(post)) and PR.recording_eyes(post)
    assert set(os.listdir(post)) <= set(kept_before)
    assert wait(app, lambda: retr.stack.currentWidget() is retr.notice, 10)

    # ---- permanent mode: processed data stays when you leave
    win.apply_settings({"save_processed_permanently": True})
    page._process()                                                   # static, the selected session
    assert wait(app, lambda: mgr.job_for(static) is None and page.stack.currentWidget() is page.static_view, 120)
    assert not PR.session_status(static, "static").temporary
    _select(app, page, post, win)
    app.processEvents()
    assert PR.session_status(static, "static").state == "processed"

    # ---- Delete (confirmed) removes only processed data
    _select(app, page, static, win)
    monkeypatch.setattr(PP, "QMessageBox", fake_box(PP.QMessageBox.ButtonRole.DestructiveRole))
    page._delete()
    assert wait(app, lambda: not PR.processed_entries(static, "static") and not mgr.is_deleting(static), 30)
    assert PR.S.find_static_files(static)["frame"] and page.stack.currentWidget() is page.unprocessed

    # ---- Keep permanently: temporary data that is kept survives leaving
    win.apply_settings({"save_processed_permanently": False})
    page._process()
    assert wait(app, lambda: mgr.job_for(static) is None and page.stack.currentWidget() is page.static_view, 120)
    assert PR.session_status(static, "static").temporary
    page._keep()
    _select(app, page, post, win)
    app.processEvents()
    st = PR.session_status(static, "static")
    assert st.state == "processed" and not st.temporary

    # ---- Cancel stops a running job and removes what it made
    _select(app, page, spot, win)
    page._process()
    assert wait(app, lambda: (mgr.job_for(spot) is not None and mgr.job_for(spot).state == "running"
                              and mgr.job_for(spot).progress[0] > 0), 120)
    page._cancel()
    assert wait(app, lambda: mgr.job_for(spot) is None and not mgr.is_deleting(spot), 60)
    assert not PR.processed_entries(spot, "spot_marching") and PR.read_state(spot) is None
    assert page.stack.currentWidget() is page.unprocessed

    # ---- leaving a session while its temporary job runs cancels it
    page._process()
    assert wait(app, lambda: mgr.job_for(spot) is not None and mgr.job_for(spot).state == "running", 60)
    _select(app, page, post, win)
    assert wait(app, lambda: mgr.job_for(spot) is None and not mgr.is_deleting(spot)
                and not PR.processed_entries(spot, "spot_marching"), 60)

    # ---- closing the app deletes the temporary data it shows
    page._process()                                                   # post, temporary
    assert wait(app, lambda: mgr.job_for(post) is None and page.stack.currentWidget() is page.postural_view, 180)
    assert PR.session_status(post, "postural").temporary
    win.close()
    assert not PR.processed_entries(post, "postural") and PR.read_state(post) is None
    assert PR.session_status(static, "static").state == "processed"   # kept permanently


def test_startup_removes_left_over_temporary_data(qapp, tmp_path, monkeypatch):
    import app_settings
    from ui.main_window import MainWindow
    saved = dict(app_settings._current)
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    sessions = D.build(str(tmp_path / "data"), mode="v38", seconds=2.0)
    static = sessions["static"]
    PR.process_session(static, "static", temporary=True)
    PR.write_state(static, owner_pid=2 ** 22 + 4321)                 # the app that made it is gone (crash)
    settings = app_settings.load()
    settings.update(base_directory=str(tmp_path / "data"), window_geometry="")
    win = MainWindow(settings)
    try:
        assert wait(qapp, lambda: not PR.processed_entries(static, "static"), 30)
        assert PR.S.find_static_files(static)["frame"]
    finally:
        win.close()
        app_settings._current.clear()
        app_settings._current.update(saved)


def test_collection_saves_without_processing(window, monkeypatch):
    from ui import collection_page as CP
    win, _sessions, app = window
    col = win.collection
    col.name_edit.setText("Asha")
    col.weight_edit.setText("55")
    col.height_edit.setText("160")
    root = os.path.join(win.settings["base_directory"], "Asha")

    def finished():
        return col.stack.currentWidget() is col.saved_view and not col.running and not col.busy_paths()

    # ---- Static: snapshot only
    col._set_mode("Static")
    col.on_start()
    assert wait(app, lambda: col._active_static_run is not None, 30)
    time.sleep(0.5)
    app.processEvents()
    col._shortcut_capture()
    assert wait(app, finished, 30)
    folder = col._session_dir
    names = os.listdir(folder)
    assert any(n.startswith("snapshot_Heatmap_Static") for n in names)
    assert not any(PR.is_processed_name(n, os.path.isdir(os.path.join(folder, n))) for n in names), names
    assert PR.session_status(folder, "static").can_process

    # ---- Postural: raw recording, video, meta - no frames
    col._set_mode("Postural")
    col.on_start()
    # v38.3: the live mat comes first (nothing recorded); the test starts with Start Postural
    assert wait(app, lambda: col._phase == "preview" and col._active_postural_run is not None, 30)
    assert col.start_postural_btn.isVisibleTo(col) and col._active_postural_run["phase"]() == "PREVIEW"
    time.sleep(0.5)
    app.processEvents()
    assert not PR.recording_eyes(col._session_dir)
    col._begin_postural()
    assert not col.start_postural_btn.isVisibleTo(col)
    assert wait(app, finished, 90)
    folder = col._session_dir
    names = os.listdir(folder)
    assert sum(n.endswith(".mp4") for n in names) == 2 and "recording_meta.json" in names
    assert PR.processed_entries(folder, "postural") == [] and set(PR.recording_eyes(folder)) == {"open", "closed"}

    # ---- Spot Marching (no Postural follow-up): baseline + recording + video, no analysis
    monkeypatch.setattr(CP, "QMessageBox", fake_box(CP.QMessageBox.ButtonRole.RejectRole))
    col._set_mode("Spot Marching")
    col.on_start()
    assert wait(app, lambda: col._active_static_run is not None, 30)
    time.sleep(0.5)
    app.processEvents()
    col._shortcut_capture()
    assert wait(app, finished, 120)
    folder = col._session_dir
    names = os.listdir(folder)
    assert "baseline_Heatmap_Static.png" in names and any(n.startswith("video_EyesOpen") for n in names)
    assert PR.processed_entries(folder, "spot_marching") == []
    assert PR.session_status(folder, "spot_marching").can_process
    assert os.path.isdir(root)

    # ---- the new session opens in Data Processing and can be processed there
    col._open_last_session()
    page = win.processing_page
    assert wait(app, lambda: page.current is not None and norm(page.current.path) == norm(folder), 30)
    assert page.stack.currentWidget() is page.unprocessed
    page._process()
    assert wait(app, lambda: win.processing.job_for(folder) is None and page.stack.currentWidget() is page.spot_view, 180)
    assert PR.session_status(folder, "spot_marching").state == "processed"


def _idle(mgr):
    return mgr.running_job() is None and not mgr.queued_count()


def test_batches_and_session_picker(window, monkeypatch):
    from ui.session_picker import SessionPicker
    from ui.settings_dialog import SettingsDialog
    from ui import settings_dialog as SD
    win, sessions, app = window
    mgr = win.processing
    base = win.settings["base_directory"]
    post, static, spot = sessions["postural"], sessions["static"], sessions["spot_marching"]

    # ---- Process all from Settings (temporary mode is on - a batch is kept anyway)
    dlg = SettingsDialog(win)
    assert wait(app, lambda: dlg._storage is not None, 30)
    assert dlg.process_all_btn.isEnabled() and dlg.process_multi_btn.isEnabled()
    assert not dlg.delete_all_btn.isEnabled() and not dlg.delete_multi_btn.isEnabled()
    monkeypatch.setattr(SD, "QMessageBox", fake_box(SD.QMessageBox.ButtonRole.AcceptRole))
    dlg._process_all()
    assert wait(app, lambda: mgr.batch_status() is not None, 30)
    assert wait(app, lambda: mgr.batch_status()["finished"] and _idle(mgr), 300)
    b = mgr.batch_status()
    assert (b["total"], b["done"], b["failed"], b["cancelled"]) == (3, 3, [], 0)
    for kind, path in sessions.items():
        st = PR.session_status(path, kind)
        assert st.state == "processed" and not st.temporary, kind
    # (its tab isn't shown) 1.3: wait for it - "finished" is set on the worker thread, the dialog hears of it from
    # the queued batch_changed signal a moment later (asserting at once failed about 1 run in 3)
    assert wait(app, lambda: not dlg.batch_row.isHidden() and "Last batch: 3 of 3" in dlg.batch_label.text(), 10), \
        dlg.batch_label.text()
    assert wait(app, lambda: dlg.delete_all_btn.isEnabled() and not dlg.process_all_btn.isEnabled(), 30)
    dlg.reject()

    # ---- Delete multiple: the picker lists the subjects, Select all, delete
    picker = SessionPicker(None, base, "delete")
    assert wait(app, lambda: picker.stack.currentWidget() is picker.tree, 30)
    assert [picker.tree.topLevelItem(i).text(0) for i in range(picker.tree.topLevelItemCount())] == ["Demo"]
    assert len(picker._session_items) == 3 and not picker.go.isEnabled()
    picker.select_all.click()
    app.processEvents()
    assert len(picker.selected()) == 3 and picker.go.isEnabled()
    assert picker.tree.topLevelItem(0).checkState(0) == picker.select_all.checkState() == SD.Qt.CheckState.Checked
    picker.select_all.click()                                       # click again: none
    app.processEvents()
    assert picker.selected() == []
    picker.tree.topLevelItem(0).setCheckState(0, SD.Qt.CheckState.Checked)     # the subject = all its sessions
    app.processEvents()
    chosen = picker.selected()
    assert len(chosen) == 3
    done = {}
    mgr.delete_sessions(chosen, on_done=lambda n, freed, skipped: done.update(n=n, freed=freed, skipped=skipped))
    assert wait(app, lambda: "n" in done, 60)
    assert done["n"] == 3 and done["freed"] > 0 and done["skipped"] == []
    assert all(not PR.processed_entries(p, k) for k, p in sessions.items())

    # ---- Process multiple: one session picked by searching its date
    picker = SessionPicker(None, base, "process")
    assert wait(app, lambda: picker.stack.currentWidget() is picker.tree, 30)
    picker.search.setText("11:00")                                 # the Static session
    app.processEvents()
    picker.select_all.click()
    app.processEvents()
    chosen = picker.selected()
    assert [e["ref"].kind for e in chosen] == ["static"]
    assert mgr.process_many(chosen)["queued"] == 1
    assert wait(app, lambda: _idle(mgr) and PR.session_status(static, "static").state == "processed", 120)
    picker.close()

    # ---- an interactive request goes before the batch; cancelling the batch keeps what is done
    result = mgr.process_many(PR.survey(base, "process"))
    assert result["queued"] == 2                                    # Spot + Postural (Static is done)
    assert wait(app, lambda: mgr.running_job() is not None, 30)
    first = mgr.running_job()
    other = post if first.kind == "spot_marching" else spot
    PR.delete_processed(static, "static")
    assert mgr.process(static, "static") == ""
    with mgr._lock:
        order = [j.key for j in mgr._queue]
    assert order == [norm(static), norm(other)]
    mgr.cancel_batch()
    assert wait(app, lambda: _idle(mgr), 120)
    b = mgr.batch_status()
    assert b["finished"] and b["cancelled"] >= 1
    assert PR.session_status(static, "static").state == "processed"   # the interactive one still ran
    assert not PR.processed_entries(other, "postural" if other == post else "spot_marching")


def test_batch_stops_before_the_disk_is_full(window, monkeypatch):
    win, sessions, app = window
    mgr = win.processing
    monkeypatch.setattr(PR, "free_space", lambda _p: 100 * 1024 * 1024)       # 100 MB left
    result = mgr.process_many(PR.survey(win.settings["base_directory"], "process"))
    assert result["queued"] == 3
    assert wait(app, lambda: mgr.batch_status()["finished"] and _idle(mgr), 60)
    b = mgr.batch_status()
    assert b["done"] == 0 and b["cancelled"] == 3 and "free" in b["stopped"]
    assert all(PR.session_status(p, k).state == "none" for k, p in sessions.items())


def test_status_bar_menu_cancels_everything(window):
    win, sessions, app = window
    mgr = win.processing
    assert mgr.process_many(PR.survey(win.settings["base_directory"], "process"))["queued"] == 3
    assert wait(app, lambda: mgr.running_job() is not None, 30)
    actions = dict(win.processing_menu_actions())
    assert list(actions)[0] == "Show it in Data Processing"
    assert any(t.startswith("Cancel the rest of the batch (") for t in actions)
    actions["Cancel all processing"]()
    assert wait(app, lambda: mgr.running_job() is None and not mgr.queued_count(), 120)
    assert mgr.batch_status()["finished"] and mgr.batch_status()["done"] < 3
    assert [t for t, _cb in win.processing_menu_actions()] == ["Open Data Processing"]


def test_process_after_test_setting(window):
    """v38.2 Settings -> General -> "Process each test right after it is saved": a Static test is processed straight
    away and opens in Data Processing; its processed data is kept although Settings say temporary. Off: saved only."""
    from ui.settings_dialog import SettingsDialog
    win, sessions, app = window
    col, page, mgr = win.collection, win.processing_page, win.processing
    dlg = SettingsDialog(win)
    assert not dlg.process_after.isChecked()                       # off by default
    dlg.process_after.setChecked(True)
    dlg._save()
    assert win.settings["process_after_test"] is True and win.settings["save_processed_permanently"] is False

    def static_test(name):
        win.show_page(0)
        col.name_edit.setText(name)
        col.weight_edit.setText("70")
        col.height_edit.setText("175")
        col._set_mode("Static")
        col.on_start()
        assert wait(app, lambda: col._active_static_run is not None, 30)
        time.sleep(0.5)
        app.processEvents()
        col._shortcut_capture()
        assert wait(app, lambda: col.stack.currentWidget() is col.saved_view and not col.running, 30)
        return col._session_dir

    folder = static_test("Ravi")
    assert wait(app, lambda: win.stack.currentWidget() is page and page.current is not None
                and norm(page.current.path) == norm(folder), 30)              # it went to Data Processing
    assert wait(app, lambda: mgr.job_for(folder) is None and page.stack.currentWidget() is page.static_view, 120)
    st = PR.session_status(folder, "static")
    assert st.state == "processed" and not st.temporary                          # kept, temporary mode or not
    assert col.saved_view.process_state.text().startswith("Processed")
    _select(app, page, sessions["postural"], win)                                # leaving it keeps it
    app.processEvents()
    assert PR.session_status(folder, "static").state == "processed"

    win.apply_settings({"process_after_test": False})                            # off: saved only, no jump
    folder2 = static_test("Meera")
    assert norm(folder2) != norm(folder) and win.stack.currentWidget() is col
    assert mgr.job_for(folder2) is None and PR.session_status(folder2, "static").state == "none"


def test_progress_lines_for_settings(qapp):
    """v38.2 Settings -> Data Processing: \"Processing session 3 of 12\" / \"Deleting processed data – session 3 of 12\"
    with ONE bar for the whole batch."""
    from ui.processing_manager import batch_line, delete_line
    info = {"total": 4, "done": 1, "failed": [("x", "e")], "cancelled": 0, "finished": False, "stopped": "",
            "current": "Demo · Postural", "progress": (3000, 6000, "Postural · Eyes Closed: frames"), "busy_other": False}
    v = batch_line(info)
    assert v["text"] == "Processing session 3 of 4 · 1 failed" and (v["value"], v["maximum"]) == (2500, 4000)
    assert v["detail"] == "Now: Demo · Postural · Step 4 of 6 · 50 %" and v["running"]
    done = batch_line(dict(info, finished=True, done=3, failed=[], cancelled=1))
    assert done["text"] == "Last batch: 3 of 4 processed · 1 cancelled" and not done["running"]
    assert delete_line(2, 12) == "Deleting processed data – session 3 of 12"
    assert delete_line(12, 12) == "Deleting processed data – 12 of 12 sessions done"


def test_height_in_feet_and_inches(window):
    """v38.3: the height can be typed in feet + inches (Settings -> Defaults -> Height unit); it is saved in cm."""
    win, _sessions, app = window
    col = win.collection
    col.name_edit.setText("Asha")
    col.weight_edit.setText("55")
    col.height_edit.setText("170.2")
    col.set_height_unit("ft")
    assert col.height_stack.currentIndex() == 1 and (col.height_ft.text(), col.height_in.text()) == ("5", "7")
    assert col._validate_inputs() == ("Asha", 55.0, 170.2)
    col.height_in.setText("13")
    assert col._validate_inputs() is None and col.height_error.isVisibleTo(col)
    col.height_in.setText("7")
    col.set_height_unit("cm")
    assert col.height_stack.currentIndex() == 0 and col.height_edit.text() == "170.2"
    win.apply_settings({"height_unit": "ft"})
    assert col.height_unit.value() == "ft" and col.height_ft.text() == "5"
