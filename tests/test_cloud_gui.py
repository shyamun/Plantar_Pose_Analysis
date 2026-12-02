"""Settings -> Cloud Storage and the automatic upload after a test, in the real main window, against the local
stand-in of Google Drive (tests/fake_drive.py). Google's own servers are not contacted."""
import json
import os
import threading
import time
import urllib.parse
import urllib.request

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("google.auth")
pytest.importorskip("google_auth_oauthlib")

from core import cloud_storage as CS                     # noqa: E402
from fake_drive import FakeDrive                          # noqa: E402

CLIENT_ID = "1234567890-abcdefghijklmnop.apps.googleusercontent.com"
EMAIL = "ravi.lab@gmail.com"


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


@pytest.fixture
def setup(qapp, tmp_path, monkeypatch):
    drive = FakeDrive(email=EMAIL, name="Ravi")
    monkeypatch.setenv("PLANTAR_CLOUD_DIR", str(tmp_path / "cloud"))
    monkeypatch.setenv("OAUTHLIB_INSECURE_TRANSPORT", "1")
    monkeypatch.setattr(CS, "DRIVE_API", drive.base + "/drive/v3")
    monkeypatch.setattr(CS, "UPLOAD_API", drive.base + "/upload/drive/v3")
    monkeypatch.setattr(CS, "REVOKE_URI", drive.base + "/revoke")
    monkeypatch.setattr(CS, "STABLE_S", 0.5)
    client = tmp_path / "google_oauth_client.json"
    client.write_text(json.dumps({"installed": {"client_id": CLIENT_ID, "client_secret": "dev-secret",
                                                "auth_uri": drive.base + "/auth", "token_uri": drive.base + "/token"}}))
    monkeypatch.setenv("PLANTAR_GOOGLE_OAUTH_CLIENT", str(client))

    def browser(url):                                   # the user signs in and allows access
        q = {k: v[0] for k, v in urllib.parse.parse_qs(urllib.parse.urlparse(url).query).items()}
        drive.codes["code-1"] = q["code_challenge"]

        def go():
            time.sleep(0.3)
            urllib.request.urlopen(q["redirect_uri"] + "?" + urllib.parse.urlencode(
                {"code": "code-1", "state": q["state"]}), timeout=5).read()

        threading.Thread(target=go, daemon=True).start()
        return True

    import webbrowser
    monkeypatch.setattr(webbrowser, "open", browser)

    import app_settings
    saved = dict(app_settings._current)
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(app_settings, "REPORT_SETTINGS_PATH", str(tmp_path / "report_settings.json"))
    data = tmp_path / "data"
    data.mkdir()
    settings = app_settings.load()
    settings.update(base_directory=str(data), demo_mat_enabled=True, window_geometry="", camera_enabled=False,
                    live_camera_idle=False)
    settings["report_window_enabled"] = False
    from ui import theme
    theme.manager().apply(settings.get("theme"), settings.get("accent"), settings.get("plots_white"), notify=False)
    from ui.main_window import MainWindow
    win = MainWindow(settings)
    win.show()
    qapp.processEvents()
    yield win, qapp, drive, data
    try:
        win.processing.cancel_all()
        win.close()
    finally:
        app_settings._current.clear()
        app_settings._current.update(saved)
        drive.close()


def test_cloud_tab_shows_the_five_steps_in_order(setup):
    win, app, _drive, _data = setup
    from ui.settings_dialog import SettingsDialog
    dlg = SettingsDialog(win)
    dlg.resize(820, 1400)
    dlg.show()
    app.processEvents()
    panel = dlg.cloud_panel
    from PySide6.QtWidgets import QTabWidget
    tabs = dlg.findChild(QTabWidget)
    tabs.setCurrentIndex([tabs.tabText(i) for i in range(tabs.count())].index("Cloud Storage"))
    app.processEvents()
    order = [panel.link, panel.email, panel.connect_btn, panel.retrieve_btn, panel.folders, panel.save_btn]
    ys = [w.mapTo(panel, w.rect().topLeft()).y() for w in order]
    assert ys == sorted(ys) and len(set(ys)) == len(ys), ys
    assert not panel.banner.isVisible()                          # the developer's client is there (stand-in)
    assert panel.conn_status.text() == "Not connected." and not panel.retrieve_btn.isEnabled()
    assert "Predictor" in [tabs.tabText(i) for i in range(tabs.count())]
    dlg.reject()


def test_without_the_developer_client_nothing_pretends_to_work(setup, monkeypatch, tmp_path):
    win, app, _drive, _data = setup
    monkeypatch.setenv("PLANTAR_GOOGLE_OAUTH_CLIENT", str(tmp_path / "missing.json"))
    from ui.settings_dialog import SettingsDialog
    dlg = SettingsDialog(win)
    panel = dlg.cloud_panel
    assert not panel.banner.isHidden() and "not set up" in panel.banner_text.text()
    assert not panel.connect_btn.isEnabled() and not win.cloud.ready()
    dlg.reject()


def test_connect_choose_folder_save_and_automatic_upload(setup):
    win, app, drive, data = setup
    clinic = drive.folder("Clinic Data")
    plantar = drive.folder("Plantar", clinic)
    drive.folder("Gait", clinic)
    drive.folder("2026", plantar)
    from ui.settings_dialog import SettingsDialog
    dlg = SettingsDialog(win)
    panel = dlg.cloud_panel
    # 1, 2
    panel.link.setText(f"https://drive.google.com/drive/folders/{clinic}?usp=sharing")
    panel._link_edited(panel.link.text())
    panel.email.setText(EMAIL)
    # 3: Google's page "opens", the user allows access; then 4 starts by itself (the link is there)
    panel._connect()
    assert wait(app, lambda: panel.conn_status.text().startswith("✓ Connected as ravi.lab@gmail.com"), 20)
    assert wait(app, lambda: panel.folders.count() == 2 and not panel._busy, 20)
    assert [panel.folders.item(i).text() for i in range(2)] == ["Gait", "Plantar"]
    # 4: into Plantar, back up, choose Plantar
    panel.folders.setCurrentRow(1)
    panel._open(panel.folders.currentItem())
    assert wait(app, lambda: len(panel._crumbs) == 2 and not panel._busy, 20)
    assert panel.crumb.text() == "Clinic Data / Plantar" and panel.folders.item(0).text() == "2026"
    panel._up()
    assert wait(app, lambda: len(panel._crumbs) == 1 and not panel._busy and panel.folders.count() == 2, 20)
    panel.folders.setCurrentRow(1)
    panel._use()
    assert panel.dest.text() == "Destination: Clinic Data / Plantar"
    # 5
    assert panel.save(show=False)
    cfg = CS.load_config()
    assert cfg["folder_id"] == plantar and cfg["email"] == EMAIL and cfg["connection_status"] == "connected"
    assert cfg["folder_path"] == ["Clinic Data", "Plantar"] and cfg["auto_upload"] is True
    assert "refresh_token" not in json.dumps(cfg)                # the token lives in its own (encrypted) file
    dlg.reject()
    assert win.cloud.ready()

    # a Static test: saved here, then uploaded by itself into Clinic Data/Plantar/<patient>/Static_Analysis/<session>
    col = win.collection
    col.name_edit.setText("Asha")
    col.weight_edit.setText("55")
    col.height_edit.setText("160")

    def finished():
        return col.stack.currentWidget() is col.saved_view and not col.running and not col.busy_paths()

    col._set_mode("Static")
    col.on_start()
    assert wait(app, lambda: col._active_static_run is not None, 30)
    time.sleep(0.3)
    app.processEvents()
    col._shortcut_capture()
    assert wait(app, finished, 30)
    session = col._session_dir
    stamp = os.path.basename(session)
    local = sorted(os.path.relpath(os.path.join(r, f), session).replace("\\", "/")
                   for r, _d, fs in os.walk(session) for f in fs)

    def uploaded():
        st = win.cloud.state.get(session)
        return st.get("status") == "uploaded" and not win.cloud.counts()["waiting"] and win.cloud._running is None

    assert wait(app, uploaded, 120), win.cloud.state.get(session)
    tree = drive.tree(plantar)
    prefix = f"Asha/Static_Analysis/{stamp}/"
    local = sorted(os.path.relpath(os.path.join(r, f), session).replace("\\", "/")
                   for r, _d, fs in os.walk(session) for f in fs)
    assert sorted(k[len(prefix):] for k in tree if k.startswith(prefix)) == local
    assert all(k.startswith(prefix) for k in tree)               # nothing else, nowhere else

    # the next upload fails (Drive refuses), is listed as failed, and Retry uploads it - without duplicates
    drive.fail_uploads, drive.fail_status = 1000, 403
    col.on_start()
    assert wait(app, lambda: col._active_static_run is not None, 30)
    time.sleep(0.3)
    app.processEvents()
    col._shortcut_capture()
    assert wait(app, finished, 30)
    second = col._session_dir
    assert wait(app, lambda: win.cloud.state.get(second).get("status") == "failed", 120)
    assert win.cloud.counts()["failed"] == 1 and "failed" in win.statusbar.cloud.text()
    assert os.path.isdir(second)                                  # the local test is untouched
    drive.fail_uploads = 0
    assert win.cloud.retry_failed() == 1
    assert wait(app, lambda: win.cloud.state.get(second).get("status") == "uploaded"
                and win.cloud._running is None, 120)
    assert len(drive.children(plantar, "Asha")) == 1
    asha = drive.children(plantar, "Asha")[0]["id"]
    assert len(drive.children(asha, "Static_Analysis")) == 1
    static = drive.children(asha, "Static_Analysis")[0]["id"]
    # (two Static tests in the same minute share one session folder - the pipeline names sessions by the minute)
    assert sorted(f["name"] for f in drive.children(static)) == sorted({stamp, os.path.basename(second)})
    prefix2 = f"Asha/Static_Analysis/{os.path.basename(second)}/"
    local2 = sorted(os.path.relpath(os.path.join(r, f), second).replace("\\", "/")
                    for r, _d, fs in os.walk(second) for f in fs)
    assert sorted(k[len(prefix2):] for k in drive.tree(plantar) if k.startswith(prefix2)) == local2
    assert not win.statusbar.cloud.isVisible() or "failed" not in win.statusbar.cloud.text()
