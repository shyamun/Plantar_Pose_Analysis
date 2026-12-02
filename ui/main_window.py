"""
ui/main_window.py

Window layout
-------------
    Sidebar      brand, Data Collection / Data Retrieval / Data Processing, quick info, Settings
    Pages        1. Data Collection  (ui/collection_page.py)
                 2. Data Retrieval   (ui/retrieval_page.py)
                 3. Data Processing  (ui/processing_page.py, v38) - process / delete processed data
    Status bar   last message + time, data folder, serial port

v38: the window owns the ProcessingManager (self.processing, ui/processing_manager.py) that every page uses
to process sessions and delete processed data; it stops its job and deletes temporary data when the window
closes, and removes temporary data a crash left behind when the app starts.

Keyboard shortcuts
------------------
    Ctrl+1 / 2 / 3    Data Collection / Data Retrieval / Data Processing
    Ctrl+4            Pose Analysis (Plantar Pose Analysis: the camera clips and their OpenPose skeletons)

Plantar Pose Analysis: the window also owns the devices every page shares -
    self.mat_hub    core/mat_hub.MatHub     the one connection to the pressure mat (live from the start)
    self.cameras    core/camera.CameraHub   the front / side cameras
    self.pose       ui/pose_manager.PoseManager   the OpenPose queue (waits while a test records)
Settings that change them are applied at once, or when the running test has ended.
    F5                refresh the session list of the page you are on
    Ctrl+,            Settings
    Ctrl+P            print report for the selected session (of the page you are on)
"""

import threading
from datetime import datetime

from PySide6.QtCore import QByteArray, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QPushButton,
    QStackedWidget, QVBoxLayout, QWidget,
)

import app_settings
from app_info import APP_NAME
from ui import icons, theme, workers
from ui.widgets import IconLabel, ToastHost, badge, label, set_badge

NAV_PAGES = (
    ("Data Collection", "activity", "Ctrl+1"),
    ("Data Retrieval", "sessions", "Ctrl+2"),
    ("Data Processing", "database", "Ctrl+3"),
    ("Pose Analysis", "camera", "Ctrl+4"),
)


class StatusBar(QFrame):
    """Bottom bar. It belongs to the main window, so it stays visible on every page.

        [dot] [LIVE test chip] [BACKGROUND job chip]  last message ...        data folder · port · time

    The LIVE chip always shows what the running test is doing right now ("Spot Matching started · 12 s
    remaining", "Postural started · Eyes open · 8 s remaining", ...). It is updated by the Data Collection
    page's timers, so it keeps counting while Data Retrieval or Settings is open.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("StatusBar")
        self.setFixedHeight(34)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 0, 16, 0)
        lay.setSpacing(10)
        self.dot = QLabel()
        self.dot.setFixedSize(9, 9)
        lay.addWidget(self.dot)
        self.live = badge("", "accent")
        self.live.setVisible(False)
        lay.addWidget(self.live)
        self.background = badge("", "neutral")
        self.background.setVisible(False)
        lay.addWidget(self.background)
        self.processing = badge("", "accent")          # v38: Data Processing job
        self.processing.setVisible(False)
        lay.addWidget(self.processing)
        self.pose = badge("", "accent")                # Plantar Pose Analysis: the clip being analysed
        self.pose.setVisible(False)
        lay.addWidget(self.pose)
        self.cloud = badge("", "accent")               # 1.1: Google Drive uploads
        self.cloud.setVisible(False)
        lay.addWidget(self.cloud)
        self.text = QLabel("Ready.")
        self.text.setObjectName("StatusText")
        self.text.setMinimumWidth(100)
        lay.addWidget(self.text, 1)
        self.folder = QLabel()
        self.folder.setObjectName("StatusMeta")
        self.port = QLabel()
        self.port.setObjectName("StatusMeta")
        self.time = QLabel()
        self.time.setObjectName("StatusMeta")
        for w in (self.folder, self.port, self.time):
            lay.addWidget(w)
        self._state = "idle"
        theme.manager().changed.connect(self._paint_dot)
        self._paint_dot()

    def set_message(self, msg, state="idle"):
        self._state = state
        first_line = str(msg).strip().splitlines()[0] if str(msg).strip() else ""
        fm = self.text.fontMetrics()
        self.text.setText(fm.elidedText(first_line, Qt.TextElideMode.ElideRight, max(200, self.text.width())))
        self.text.setToolTip(str(msg))
        self.time.setText(datetime.now().strftime("%H:%M:%S"))
        self._paint_dot()

    def set_live(self, text, kind="accent"):
        """Current test phase chip ("" hides it). Only repaints when something changed (called ~10x a second)."""
        text = str(text or "")
        if text == self.live.text() and self.live.isVisible() == bool(text) and self.live.property("badge") == kind:
            return
        if text:
            set_badge(self.live, text, kind)
        self.live.setVisible(bool(text))
        if not text:
            self.live.setText("")

    def set_background(self, text, kind="warning"):
        """Background processing chip ("" hides it)."""
        text = str(text or "")
        if text == self.background.text() and self.background.isVisible() == bool(text) and self.background.property("badge") == kind:
            return
        if text:
            set_badge(self.background, text, kind)
        self.background.setVisible(bool(text))
        if not text:
            self.background.setText("")

    def set_processing(self, text, kind="accent"):
        """Data Processing chip ("" hides it)."""
        text = str(text or "")
        if text == self.processing.text() and self.processing.isVisible() == bool(text):
            return
        if text:
            set_badge(self.processing, text, kind)
        self.processing.setVisible(bool(text))
        if not text:
            self.processing.setText("")

    def set_cloud(self, text, kind="accent"):
        """Google Drive chip ("" hides it)."""
        text = str(text or "")
        if text:
            set_badge(self.cloud, text, kind or "accent")
        self.cloud.setVisible(bool(text))

    def set_pose(self, text, kind="accent"):
        """Pose analysis chip ("" hides it)."""
        text = str(text or "")
        if "waiting for the test" in text:
            kind = "neutral"
        if text == self.pose.text() and self.pose.isVisible() == bool(text) and self.pose.property("badge") == kind:
            return
        if text:
            set_badge(self.pose, text, kind)
        self.pose.setVisible(bool(text))
        if not text:
            self.pose.setText("")

    def _paint_dot(self):
        color = theme.manager().status_color(self._state)
        self.dot.setStyleSheet(f"background: {color}; border-radius: 4px;")

    def set_meta(self, folder, port):
        short = folder if len(folder) <= 52 else "…" + folder[-51:]
        self.folder.setText(f"Data  {short}")
        self.folder.setToolTip(folder)
        self.port.setText(f"Port  {port}")


class Sidebar(QFrame):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(232)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 18, 14, 14)
        lay.setSpacing(4)

        brand = QHBoxLayout()
        brand.setSpacing(11)
        self.logo = QLabel()
        self.logo.setFixedSize(38, 38)
        brand.addWidget(self.logo)
        texts = QVBoxLayout()
        texts.setSpacing(0)
        t1 = QLabel(APP_NAME)
        t1.setObjectName("Brand")
        t2 = QLabel("Pressure mat + cameras")
        t2.setObjectName("BrandSub")
        texts.addWidget(t1)
        texts.addWidget(t2)
        brand.addLayout(texts, 1)
        lay.addLayout(brand)
        lay.addSpacing(22)

        section = label("WORKSPACE", "overline")
        section.setContentsMargins(8, 0, 0, 4)
        lay.addWidget(section)

        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = []
        for text, icon, shortcut in NAV_PAGES:
            b = QPushButton("  " + text)
            b.setObjectName("NavButton")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(f"{text}  ({shortcut})")
            icons.bind(b, icon, role="secondary", size=18)
            self.group.addButton(b, len(self.buttons))
            self.buttons.append(b)
            lay.addWidget(b)

        lay.addStretch(1)

        # quick info card
        info = QFrame()
        info.setObjectName("CardFlat")
        il = QVBoxLayout(info)
        il.setContentsMargins(12, 10, 12, 10)
        il.setSpacing(6)
        row1 = QHBoxLayout()
        row1.addWidget(IconLabel("usb", "muted", 15))
        self.port_label = label("COM6", "secondary")
        row1.addWidget(self.port_label, 1)
        il.addLayout(row1)
        row2 = QHBoxLayout()
        row2.addWidget(IconLabel("gauge", "muted", 15))
        self.unit_label = label("Pressure in N/m²", "secondary")
        row2.addWidget(self.unit_label, 1)
        il.addLayout(row2)
        row3 = QHBoxLayout()
        row3.addWidget(IconLabel("palette", "muted", 15))
        self.theme_label = label("Midnight", "secondary")
        row3.addWidget(self.theme_label, 1)
        il.addLayout(row3)
        lay.addWidget(info)
        lay.addSpacing(8)

        self.settings_button = QPushButton("  Settings")
        self.settings_button.setObjectName("NavButton")
        self.settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.settings_button.setToolTip("Settings  (Ctrl+,)")
        icons.bind(self.settings_button, "settings", role="secondary", size=18)
        lay.addWidget(self.settings_button)

        theme.manager().changed.connect(self._refresh_logo)
        self._refresh_logo()

    def _refresh_logo(self):
        self.logo.setPixmap(icons.logo_pixmap(38))

    def set_info(self, port, unit_label, theme_name, accent):
        self.port_label.setText(f"Mat port  {port}")
        self.unit_label.setText(f"Pressure in {unit_label}")
        self.theme_label.setText(f"{theme_name} · {accent}")


class TopNav(QFrame):
    """Compact horizontal workspace navigation; replaces the wide left sidebar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("TopNav")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 8, 18, 8)
        lay.setSpacing(8)
        self.group = QButtonGroup(self); self.group.setExclusive(True)
        self.buttons = []
        for text, icon, shortcut in NAV_PAGES:
            b = QPushButton("  " + text)
            b.setObjectName("NavButton")
            b.setCheckable(True); b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.setToolTip(f"{text}  ({shortcut})")
            icons.bind(b, icon, role="secondary", size=17)
            self.group.addButton(b, len(self.buttons)); self.buttons.append(b); lay.addWidget(b)
        lay.addStretch(1)
        self.status = label("", "caption")
        lay.addWidget(self.status)
        self.settings_button = QPushButton("  Settings")
        self.settings_button.setObjectName("NavButton")
        self.settings_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.settings_button.setToolTip("Settings  (Ctrl+,)")
        icons.bind(self.settings_button, "settings", role="secondary", size=17)
        lay.addWidget(self.settings_button)

    def set_status(self, text):
        self.status.setText(text)


class MainWindow(QMainWindow):

    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(icons.app_icon())
        self.setMinimumSize(1100, 700)

        root = QWidget()
        root.setObjectName("AppRoot")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self.topnav = TopNav()
        outer.addWidget(self.topnav)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        outer.addLayout(body, 1)

        self.sidebar = Sidebar()  # retained for shared quick-info/settings state
        self.sidebar.setVisible(False)

        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)

        self.statusbar = StatusBar()
        outer.addWidget(self.statusbar)

        self.toasts = ToastHost(self, bottom_margin=44)

        # pages (imported here so the splash screen can show progress first)
        from ui.collection_page import CollectionPage
        from ui.processing_manager import ProcessingManager
        from ui.processing_page import ProcessingPage
        from ui.retrieval_page import RetrievalPage
        from ui.pose_manager import PoseManager
        from ui.pose_page import PosePage
        from core import camera as CAM
        from core import mat_hub
        self.processing = ProcessingManager(self)          # before the pages: they listen to it
        # Plantar Pose Analysis: the shared mat connection, the cameras and the pose queue (before the pages)
        self.mat_hub = mat_hub.hub()
        self.cameras = CAM.CameraHub()
        self._devices_pending = False
        self._configure_devices()
        self.pose = PoseManager(self)
        from ui.cloud_manager import CloudSyncManager
        self.cloud = CloudSyncManager(self)               # 1.1: Google Drive uploads (per Windows user)
        self.collection = CollectionPage(self)
        self.retrieval = RetrievalPage(self)
        self.processing_page = ProcessingPage(self)
        self.pose_page = PosePage(self)
        self.stack.addWidget(self.collection)
        self.stack.addWidget(self.retrieval)
        self.stack.addWidget(self.processing_page)
        self.stack.addWidget(self.pose_page)
        self.processing.activity.connect(self.statusbar.set_processing)
        self.pose.activity.connect(self.statusbar.set_pose)
        self.pose.finished.connect(lambda _key, session, state: session and state == "done"
                                   and self.sync_cloud_session(session, "pose results"))
        self.cloud.activity.connect(self.statusbar.set_cloud)
        self.statusbar.cloud.setCursor(Qt.CursorShape.PointingHandCursor)
        self.statusbar.cloud.setToolTip("Google Drive uploads - click for Retry / Cloud Storage settings")
        self.statusbar.cloud.installEventFilter(self)
        self.cloud._announce()
        self.statusbar.pose.setCursor(Qt.CursorShape.PointingHandCursor)
        self.statusbar.pose.setToolTip("Click: show it in Pose Analysis")
        self.statusbar.pose.installEventFilter(self)
        # settings that touch the mat / cameras wait until a running test has ended
        self._device_timer = QTimer(self)
        self._device_timer.setInterval(700)
        self._device_timer.timeout.connect(self._apply_pending_devices)
        # v38: click the processing chip -> show the session / cancel the batch / cancel everything
        self.statusbar.processing.setCursor(Qt.CursorShape.PointingHandCursor)
        self.statusbar.processing.setToolTip("Click: show it in Data Processing, or cancel")
        self.statusbar.processing.installEventFilter(self)

        self.topnav.group.idClicked.connect(self.show_page)
        self.topnav.settings_button.clicked.connect(self.open_settings)
        self.show_page(0)

        self._bind_shortcuts()
        self._refresh_meta()
        theme.manager().changed.connect(lambda: (icons.refresh_all(), self._refresh_meta()))
        self.set_status("Ready.")

        geometry = settings.get("window_geometry")
        if geometry:
            try:
                self.restoreGeometry(QByteArray.fromBase64(geometry.encode()))
            except Exception:
                pass

        # v38: temporary processed data left behind by a crash / power cut
        QTimer.singleShot(2000, lambda: self.processing.startup_cleanup(self.settings["base_directory"]))

    # ========================================================
    # NAVIGATION
    # ========================================================

    def show_page(self, index):
        from ui.widgets import hide_hover_tips
        hide_hover_tips()
        self.stack.setCurrentIndex(index)
        self.topnav.buttons[index].setChecked(True)
        page = self.stack.currentWidget()
        if hasattr(page, "on_shown"):
            page.on_shown()

    def show_session(self, path):
        """Jump to Data Retrieval and open the session at `path`."""
        self.show_page(1)
        self.retrieval.select_path(path)

    def eventFilter(self, obj, event):
        from PySide6.QtCore import QEvent
        if obj is self.statusbar.processing and event.type() == QEvent.Type.MouseButtonRelease:
            self._processing_menu()
            return True
        if obj is self.statusbar.cloud and event.type() == QEvent.Type.MouseButtonRelease:
            self._cloud_menu()
            return True
        if obj is self.statusbar.pose and event.type() == QEvent.Type.MouseButtonRelease:
            job = self.pose.running_job()
            self.show_page(3)
            if job is not None:
                self.pose_page._pending_select = job.key
                self.pose_page.refresh(force=True)
            return True
        return super().eventFilter(obj, event)

    def processing_menu_actions(self):
        """[(text, callback)] of the processing chip's menu."""
        job = self.processing.running_job()
        batch = self.processing.batch_status()
        out = []
        if job is not None:
            out.append(("Show it in Data Processing", lambda p=job.path: self.show_processing(p)))
        else:
            out.append(("Open Data Processing", lambda: self.show_processing()))
        if batch is not None and not batch["finished"]:
            left = batch["total"] - (batch["done"] + len(batch["failed"]) + batch["cancelled"])
            out.append((f"Cancel the rest of the batch ({left} session{'s' if left != 1 else ''})",
                        lambda: self.processing.cancel_batch()))
        if job is not None or self.processing.queued_count():
            out.append(("Cancel all processing", lambda: self.processing.cancel_all()))
        cut = self.processing.cut_status()                  # v38.10: Settings -> Delete 1st 5 seconds
        if cut is not None and cut["running"] and not cut["cancelling"]:
            left = cut["total"] - cut["handled"]
            out.append((f"Stop cutting the first 5 s ({left} video{'s' if left != 1 else ''} left)",
                        lambda: self.processing.cancel_cut()))
        return out

    def _processing_menu(self):
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)
        for text, callback in self.processing_menu_actions():
            menu.addAction(text).triggered.connect(lambda _checked=False, cb=callback: cb())
        menu.exec(QCursor.pos())

    def show_processing(self, path=None):
        """Jump to Data Processing (and select the session at `path`)."""
        self.show_page(2)
        if path:
            self.processing_page.select_path(path)

    def show_pose(self, path=None):
        """Jump to Pose Analysis (and show the camera clips of the session at `path`)."""
        self.show_page(3)
        if path:
            self.pose_page.select_session(path)

    def mark_sessions_dirty(self):
        """A session was added / removed (Data Collection): the session lists re-scan when shown."""
        self.retrieval.mark_dirty()
        self.processing_page.mark_dirty()
        self.pose_page.mark_dirty()
        page = self.stack.currentWidget()
        if page in (self.retrieval, self.processing_page):
            page.refresh()

    def _session_page(self):
        """The page F5 / Ctrl+P act on: the one shown, or Data Retrieval from the Data Collection page."""
        page = self.stack.currentWidget()
        return page if page in (self.retrieval, self.processing_page, self.pose_page) else self.retrieval

    def _bind_shortcuts(self):
        QShortcut(QKeySequence("Ctrl+1"), self, activated=lambda: self.show_page(0))
        QShortcut(QKeySequence("Ctrl+2"), self, activated=lambda: self.show_page(1))
        QShortcut(QKeySequence("Ctrl+3"), self, activated=lambda: self.show_page(2))
        QShortcut(QKeySequence("Ctrl+4"), self, activated=lambda: self.show_page(3))
        QShortcut(QKeySequence("F5"), self, activated=lambda: self._session_page().refresh(force=True))
        QShortcut(QKeySequence("Ctrl+,"), self, activated=self.open_settings)
        QShortcut(QKeySequence("Ctrl+P"), self, activated=lambda: self._session_page().print_report())

    # ========================================================
    # STATUS (thread-safe)
    # ========================================================

    def set_status(self, msg, state="idle"):
        if threading.current_thread() is threading.main_thread():
            self.statusbar.set_message(msg, state)
        else:
            workers.on_ui(self.statusbar.set_message, msg, state)

    def set_live_status(self, text, kind="accent"):
        """What the running test is doing right now (shown in the status bar on every page). "" clears it."""
        if threading.current_thread() is threading.main_thread():
            self.statusbar.set_live(text, kind)
        else:
            workers.on_ui(self.statusbar.set_live, text, kind)

    def set_background_status(self, text, kind="warning"):
        """Background processing indicator in the status bar. "" clears it."""
        if threading.current_thread() is threading.main_thread():
            self.statusbar.set_background(text, kind)
        else:
            workers.on_ui(self.statusbar.set_background, text, kind)

    def toast(self, text, kind="success", actions=None, duration=4500, detail=None):
        return self.toasts.show(text, kind, actions, duration, detail)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.toasts.relayout()

    def sync_cloud_session(self, session_path, reason="test"):
        """A session is complete (saved / processed / camera clips / pose results): upload it to Google Drive in
        the background when Settings -> Cloud Storage is set up (ui/cloud_manager.py). Never blocks, never fails
        a test: every problem is shown as an upload problem only."""
        cloud = getattr(self, "cloud", None)
        if cloud is not None and session_path:
            cloud.request(session_path, reason)

    def _refresh_meta(self):
        s = self.settings
        m = theme.manager()
        source = "DEMO" if s.get("demo_mat_enabled", False) else s["serial_port"]
        self.statusbar.set_meta(s["base_directory"], source)
        self.sidebar.set_info(source, app_settings.pressure_unit_label(s["pressure_unit"]),
                              m.t.name, m.accent_name)
        self.topnav.set_status(f"{source} · {app_settings.pressure_unit_label(s["pressure_unit"])}")

    # ========================================================
    # DEVICES (Plantar Pose Analysis)
    # ========================================================

    def _configure_devices(self):
        """Mat connection + cameras from the settings."""
        s = self.settings
        self.mat_hub.configure(s.get("serial_port", ""), demo=bool(s.get("demo_mat_enabled", False)),
                               idle=bool(s.get("live_mat_idle", True)))
        try:
            w, h = (int(v) for v in str(s.get("camera_resolution", "1280x720")).lower().split("x"))
        except ValueError:
            w, h = 1280, 720
        enabled = bool(s.get("camera_enabled", True))
        self.cameras.configure(s.get("camera_front_source", "webcam:0"), s.get("camera_side_source", "webcam:0"),
                               size=(w, h), fps=int(s.get("camera_fps", 30) or 30), enabled=enabled)
        self.cameras.want("idle", enabled and bool(s.get("live_camera_idle", True)))
        self._devices_pending = False

    def _apply_pending_devices(self):
        if not self._devices_pending:
            self._device_timer.stop()
            return
        if self.collection.running:
            return
        self._configure_devices()
        self._device_timer.stop()
        self.collection.live_settings_changed()
        self.set_status("The camera / mat settings are applied now that the test has ended.", "success")

    def _devices_changed(self):
        """Settings that touch the mat or the cameras were saved."""
        if self.collection.running:
            self._devices_pending = True
            self._device_timer.start()
            self.toast("The new mat / camera settings apply when this test has ended.", "info", duration=4000)
            return
        self._configure_devices()
        self.collection.live_settings_changed()

    # ========================================================
    # SETTINGS
    # ========================================================

    def open_settings(self, tab=None):
        from ui.settings_dialog import SettingsDialog
        dlg = SettingsDialog(self)
        if tab:
            from PySide6.QtWidgets import QTabWidget
            tabs = dlg.findChild(QTabWidget)
            for i in range(tabs.count() if tabs is not None else 0):
                if tabs.tabText(i) == tab:
                    tabs.setCurrentIndex(i)
        dlg.exec()

    def _cloud_menu(self):
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)
        failed = self.cloud.counts()["failed"]
        retry = menu.addAction(f"Retry failed uploads ({failed})")
        retry.setEnabled(bool(failed))
        settings = menu.addAction("Cloud Storage settings…")
        log = menu.addAction("Open the upload log")
        chosen = menu.exec(QCursor.pos())
        if chosen is retry:
            self.cloud.retry_failed()
        elif chosen is settings:
            self.open_settings("Cloud Storage")
        elif chosen is log:
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.cloud.log_path))

    def apply_settings(self, new):
        """Apply a (full or partial) dict of settings from the Settings dialog."""
        new = dict(new)
        old = dict(self.settings)
        report_window = new.pop("report_window_enabled", None)
        self.settings.update(new)
        app_settings.update(**{k: v for k, v in new.items() if k in app_settings.DEFAULTS})
        if report_window is not None:
            app_settings.save_report_window_setting(report_window)
            self.settings["report_window_enabled"] = bool(report_window)

        def changed(key):
            return key in new and new[key] != old.get(key)

        if "remove_background" in new:
            from core import render as RND
            RND.set_white_background(bool(self.settings.get("remove_background")), self.settings.get("remove_background_threshold", 50))
        if "adc_threshold" in new:
            from core import render as RND
            RND.set_adc_threshold(self.settings.get("adc_threshold"))

        if changed("theme") or changed("accent") or changed("plots_white"):
            theme.manager().apply(self.settings.get("theme"), self.settings.get("accent"),
                                  self.settings.get("plots_white"))

        self.collection.set_serial_port(self.settings["serial_port"])
        self.collection.set_demo_mat_enabled(self.settings.get("demo_mat_enabled", False))
        self.collection.set_base_directory(self.settings["base_directory"])
        if changed("height_unit") and hasattr(self.collection, "set_height_unit"):
            self.collection.set_height_unit(self.settings.get("height_unit"))      # v38.3
        if changed("disorders") and hasattr(self.collection, "refresh_disorders"):
            self.collection.refresh_disorders(self.settings.get("disorders"))

        if any(changed(k) for k in ("serial_port", "demo_mat_enabled", "live_mat_idle", "live_camera_idle",
                                    "camera_enabled", "camera_front_source", "camera_side_source",
                                    "camera_resolution", "camera_fps")):
            self._devices_changed()
        if changed("base_directory"):
            self.retrieval.set_base_directory(self.settings["base_directory"])
            self.processing_page.set_base_directory(self.settings["base_directory"])   # leaves (releases) its session
            self.processing.startup_cleanup(self.settings["base_directory"])
            self.pose_page.set_base_directory(self.settings["base_directory"])
        elif changed("pressure_unit"):
            self.retrieval.unit_changed()
            self.processing_page.unit_changed()
        if changed("save_processed_permanently"):
            if self.settings.get("save_processed_permanently"):
                self.processing.make_all_permanent()     # what is temporary right now is kept too
            if self.processing_page.current is not None:
                self.processing_page._current_changed()  # texts that mention the mode
        if changed("pressure_unit"):
            self.collection.unit_changed()
        if any(changed(k) for k in ("remove_background", "remove_background_threshold", "dynamic_remove_background",
                                    "dynamic_remove_background_threshold", "dynamic_point_color")):
            for page in (self.retrieval, self.processing_page):
                dv = getattr(page, "dynamic_view", None)               # v37: Dynamic pictures follow these
                if dv is not None:
                    dv.settings_changed()

        if any(k.startswith("pose_show_") and changed(k) for k in new):
            self.pose_page.settings_changed()                         # 1.2: shown pose parameters

        self._refresh_meta()
        self.set_status("Settings saved.", "success")
        self.toast("Settings saved", "success", duration=2200)

    # ========================================================
    # CLOSE
    # ========================================================

    def closeEvent(self, event):
        job = self.processing.running_job()
        waiting = self.processing.queued_count()
        if (job is not None and not job.temporary) or waiting:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Processing in progress")
            text = f"A session is being processed:\n{job.label}" if job is not None else "Sessions are waiting to be processed."
            if waiting and job is not None:
                text += f"\n{waiting} more {'are' if waiting != 1 else 'is'} waiting."
            box.setText(text)
            box.setInformativeText("Closing stops it and removes its unfinished data. Sessions already processed stay "
                                   "processed; the others can be processed again later (Settings → Data Processing → "
                                   "Process all skips what is done). Close anyway?")
            box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            box.setDefaultButton(QMessageBox.StandardButton.No)
            if box.exec() != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        pose_job = self.pose.running_job()
        if pose_job is not None or self.pose.queued_count():
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Pose analysis in progress")
            waiting = self.pose.queued_count()
            text = (f"A camera clip is being analysed:\n{pose_job.clip.label or pose_job.clip.name}"
                    if pose_job is not None else "Camera clips are waiting to be analysed.")
            if waiting and pose_job is not None:
                text += f"\n{waiting} more {'are' if waiting != 1 else 'is'} waiting."
            box.setText(text)
            box.setInformativeText("Closing stops it. Clips already analysed keep their results; the others can be "
                                   "analysed later (Pose Analysis → Analyse all). Close anyway?")
            box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            box.setDefaultButton(QMessageBox.StandardButton.No)
            if box.exec() != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
        if self.collection.is_running():
            processing = self.collection.is_processing()
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Test in progress")
            if processing:
                box.setText("The test data is still being processed.")
                box.setInformativeText("Closing now leaves this session incomplete "
                                       "(videos / COP / CG files may be missing). Close anyway?")
            else:
                box.setText("A test is still running.")
                box.setInformativeText("Stop it and exit? Data from this run will be discarded.")
            box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            box.setDefaultButton(QMessageBox.StandardButton.No)
            if box.exec() != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.collection.shutdown()

        try:
            geom = bytes(self.saveGeometry().toBase64()).decode()
            app_settings.update(window_geometry=geom)
        except Exception:
            pass

        self.retrieval.shutdown()
        self.processing_page.shutdown()
        # Plantar Pose Analysis: stop the live view, release the COM port and the cameras, stop the pose queue
        try:
            self.collection.close_live()
            self.cloud.shutdown()                 # an interrupted upload is finished at the next start
            self.pose_page.shutdown()
            self.pose.shutdown()
            self.cameras.close()
            self.mat_hub.close()
        except Exception:
            pass
        # v38: stop the processing job and delete this app's temporary processed data
        from PySide6.QtWidgets import QApplication
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            self.processing.shutdown()
        finally:
            QApplication.restoreOverrideCursor()
        workers.shutdown()
        try:
            from core import parallel
            parallel.shutdown()
        except Exception:
            pass
        event.accept()
