"""
ui/collection_page.py

Data Collection page.

    Subject      name, weight (kg), height (cm)
    Test type    Static / Postural / Spot Matching / Dynamic
    Start / Stop 3-second countdown, then the live heatmap
    Live view    the capture module's own live figure (static_module /
                 posturography_module), a Capture button for Static,
                 a phase tracker for Postural
                 Plantar Pose Analysis: the Live View is live from the moment the app opens - the pressure
                 mat on the left (ui/live_panels.MatPreview, fed by core/mat_hub) and the front and side
                 cameras on the right (CameraColumn, fed by core/camera). "Not connected" is shown in a
                 panel whose device is missing. Settings -> General -> Live view switches each of them to
                 "only while a test runs". A test records the cameras together with the mat: one clip
                 per recorded phase and a picture at every static capture (CameraRun), moved into
                 <session>/Camera when the test is saved and deleted when it is discarded.
    Saved        v38: what the test saved - the raw recording (every matrix), the video, the
                 static image. NOTHING is processed while collecting any more: frames, COP / MAX
                 pictures, CG and the Spot Marching analysis are made on request in Data
                 Processing (ui/processing_page.py), which keeps a Spot Marching + Postural session
                 at a few MB instead of 200-400 MB. Dynamic tests are unchanged (they never stored
                 per-frame pictures).
                 v38.2: Settings -> General -> "Process each test right after it is saved" queues the
                 saved session in Data Processing (its processed data is kept) and opens it there.

The capture modules call back from their own threads (serial reader,
processing worker); every callback here is routed to the GUI thread.
"""

import math
import os
import threading
import time
import csv
import json
import random
from datetime import datetime

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut, QPixmap, QImage
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
    QProgressBar, QPushButton, QScrollArea, QStackedWidget, QVBoxLayout, QWidget, QLabel, QListView,
)

import app_settings
from core import camera as CAM
from core import mat_hub
from core import processing as PR
from core import render as RND
from core import sessions as S
from ui import workers
from ui.live_panels import READY_TITLE, CameraColumn, IdlePanel
from ui.live_view import QtCaptureHost
from ui.dynamic_collection import DynamicCollectionMixin
from ui.widgets import (
    Card, EmptyState, IconLabel, ImageView, KeyValueTable, LoadingPanel, SegmentedControl, badge, button, label,
    WheelGuard, load_qimage, repolish, set_badge,
)


class _ReliableDisorderComboBox(QComboBox):
    """Use an explicit Qt item view so the disorder list opens reliably."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setView(QListView())
        view = self.view()
        view.setMouseTracking(True)
        view.setVerticalScrollMode(QListView.ScrollMode.ScrollPerItem)
        view.setSelectionMode(QListView.SelectionMode.SingleSelection)
        view.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMaxVisibleItems(12)

    def showPopup(self):
        view = self.view()
        idx = self.currentIndex()
        if idx >= 0 and self.model() is not None:
            view.setCurrentIndex(self.model().index(idx, self.modelColumn()))
        super().showPopup()
        view.raise_()
        view.activateWindow()


def _phase_durations():
    """Postural phase durations from saved settings."""
    try:
        return (float(app_settings.get("postural_phase_open") or 10),
                float(app_settings.get("postural_phase_pause") or 0),
                float(app_settings.get("postural_phase_closed") or 10))
    except Exception:
        return 10.0, 2.0, 10.0


# ============================================================
# TEST-TYPE TILE
# ============================================================

class TileButton(QPushButton):
    def __init__(self, icon_name, title, subtitle, parent=None):
        super().__init__(parent)
        self.setObjectName("Tile")
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(12)
        self.icon = IconLabel(icon_name, "secondary", 22)
        lay.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignVCenter)
        texts = QVBoxLayout()
        texts.setSpacing(1)
        t = QLabel(title)
        f = t.font()
        f.setWeight(f.Weight.DemiBold)
        f.setPointSizeF(f.pointSizeF() + 0.5)
        t.setFont(f)
        s = label(subtitle, "caption")
        texts.addWidget(t)
        texts.addWidget(s)
        lay.addLayout(texts, 1)
        for w in (self.icon, t, s):
            w.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setMinimumHeight(62)
        self.toggled.connect(lambda on: self.icon.set_icon(icon_name, "accent" if on else "secondary"))


class PhaseTracker(QFrame):
    """Eyes open -> pause -> eyes closed -> processing, with a progress bar."""

    STEPS = (("preview", "Check position"), ("buffer", "Get ready"), ("eyes_open", "Eyes open"), ("pause", "Pause"),
             ("eyes_closed", "Eyes closed"), ("processing", "Processing"))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CardFlat")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 10, 14, 12)
        lay.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.test_label = label("", "accent")
        row.addWidget(self.test_label)
        self.labels = {}
        self.arrows = {}                     # the arrow in front of each badge (v38.3: hidden with the preview step)
        for i, (key, text) in enumerate(self.STEPS):
            if i:
                arrow = IconLabel("chevron-right", "muted", 14)
                row.addWidget(arrow)
                self.arrows[key] = arrow
            lab = badge(f"{i + 1}  {text}", "neutral")
            self.labels[key] = lab
            row.addWidget(lab)
        row.addStretch(1)
        self.remaining = label("", "secondary")
        row.addWidget(self.remaining)
        lay.addLayout(row)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar)
        self.phase = None

    def set_test(self, name, pause_text="Pause", preview=False):
        """Name of the running recording (e.g. "Spot Marching") and the label of the middle step. preview (v38.3):
        the test opens with the live mat and Start Postural - step 1 "Check position"."""
        display_name = "Spot Matching" if str(name or "").startswith("Spot Marching") else name
        self.test_label.setText(display_name or "")
        self.test_label.setVisible(bool(name))
        if str(name or "").startswith("Spot Marching"):
            texts = {"eyes_open": "Spot Matching", "pause": "Complete", "eyes_closed": "Saved"}
        elif str(name or "") == "Dynamic":
            texts = {"eyes_open": "Walking · eyes open", "pause": "Far end reached", "eyes_closed": "Saved"}
        else:
            texts = {"eyes_open": "Eyes open", "pause": pause_text, "eyes_closed": "Eyes closed"}
        texts.update(preview="Check position", buffer="Get ready", processing="Processing")
        n = 0
        for key, _text in self.STEPS:
            shown = preview or key != "preview"
            self.labels[key].setVisible(shown)
            if key in self.arrows:
                self.arrows[key].setVisible(shown and (preview or key != "buffer"))
            if shown:
                n += 1
                set_badge(self.labels[key], f"{n}  {texts[key]}", "neutral")

    def set_phase(self, phase):
        self.phase = phase
        order = [k for k, _ in self.STEPS]
        idx = order.index(phase) if phase in order else -1
        for i, key in enumerate(order):
            kind = "accent" if i == idx else ("success" if i < idx else "neutral")
            set_badge(self.labels[key], self.labels[key].text(), kind)
        if phase == "processing":
            self.bar.setRange(0, 0)       # busy
        else:
            self.bar.setRange(0, 1000)

    def set_progress(self, fraction, remaining_s=None):
        if self.bar.maximum() > 0:
            self.bar.setValue(int(max(0.0, min(1.0, fraction)) * 1000))
        self.remaining.setText(f"{remaining_s:.1f} s left" if remaining_s is not None else "")


def _norm(path):
    return os.path.normcase(os.path.abspath(path)) if path else ""


READY_TEXT = ("Enter the subject's details, choose a test and press Start. "
              "The live pressure heatmap will appear here.")
COUNTDOWN_HINT = "Ask the subject to step onto the mat."
# camera clips of a Postural recording: {phase of posturography_module: (clip name, label)}
POSTURAL_CLIPS = {"EYES_OPEN": ("EyesOpen", "Eyes open"), "EYES_CLOSED": ("EyesClosed", "Eyes closed")}
SPOT_CLIPS = {"EYES_OPEN": ("Marching", "Marching")}          # the marching is the EYES_OPEN phase of its run


def camera_saved(folder):
    """(text, bytes) of what the cameras saved with a session, its Postural part included; ("", 0) when nothing."""
    clips = stills = size = 0
    seconds = 0.0
    for sub in (folder, os.path.join(folder, S.SPOT_POSTURAL_DIR)):
        info = CAM.summary(sub)
        clips += info["clips"]
        stills += info["stills"]
        seconds += info["seconds"]
        size += info["bytes"]
    if not clips and not stills:
        return "", 0
    parts = []
    if clips:
        parts.append(f"{clips} clip{'s' if clips != 1 else ''} · {seconds:.1f} s")
    if stills:
        parts.append(f"{stills} picture{'s' if stills != 1 else ''}")
    parts.append(PR.human_size(size))
    return " · ".join(parts), size


class SavedPanel(QWidget):
    """v38: what a finished test saved. Nothing is processed while collecting - Data Processing does that.
    v38.2: with "Process each test right after it is saved" on, it also shows how far that processing is."""

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.folder = None
        self._token = 0
        self._image_path = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        top = QHBoxLayout()
        top.setSpacing(12)
        top.addWidget(IconLabel("check-circle", "status-success", 30), 0, Qt.AlignmentFlag.AlignTop)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        self.title = label("", "h2")
        self.subtitle = label("", "secondary", wrap=True)
        titles.addWidget(self.title)
        titles.addWidget(self.subtitle)
        top.addLayout(titles, 1)
        lay.addLayout(top)
        body = QHBoxLayout()
        body.setSpacing(12)
        self.image_card = Card("Static image", flat=True, padding=10, spacing=6)
        self.image = ImageView(placeholder="Loading…")
        self.image_card.add(self.image, 1)
        body.addWidget(self.image_card, 1)
        info = Card("Saved in the session folder", flat=True, padding=12, spacing=8)
        self.table = KeyValueTable()
        info.add(self.table)
        self.note = label("", "caption", wrap=True)
        info.add(self.note)
        # v38.2: a test processed right after it was saved - where its processing stands
        self.kind = None
        self._auto = False
        self.process_state = label("", "secondary", wrap=True)
        self.process_state.setVisible(False)
        info.add(self.process_state)
        self.process_bar = QProgressBar()
        self.process_bar.setTextVisible(False)
        self.process_bar.setVisible(False)
        info.add(self.process_bar)
        info.body.addStretch(1)
        row = QHBoxLayout()
        self.open_btn = button("  Open in Data Processing", icon="database", variant="primary", icon_size=14)
        self.open_btn.clicked.connect(page._open_last_session)
        row.addWidget(self.open_btn)
        self.folder_btn = button("  Open folder", icon="folder-open", icon_size=14)
        self.folder_btn.clicked.connect(self._open_folder)
        row.addWidget(self.folder_btn)
        # Plantar Pose Analysis: the camera clips recorded with this test
        self.pose_btn = button("  Pose Analysis", icon="posture", icon_size=14,
                               tooltip="The camera clips of this session and their skeleton analysis")
        self.pose_btn.clicked.connect(self._open_pose)
        self.pose_btn.setVisible(False)
        row.addWidget(self.pose_btn)
        row.addStretch(1)
        info.add_layout(row)
        body.addWidget(info, 1)
        lay.addLayout(body, 1)
        manager = getattr(page.app, "processing", None)
        if manager is not None:
            manager.changed.connect(self._processing_changed)
            manager.progress.connect(self._processing_progress)

    def _open_folder(self):
        if self.folder and os.path.isdir(self.folder):
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.folder))

    def _open_pose(self):
        if self.folder and hasattr(self.page.app, "show_pose"):
            self.page.app.show_pose(self.folder)

    def camera_changed(self, folder):
        """The camera clips of `folder` were just moved into it: show them (if this panel shows that session)."""
        if self.folder and self.kind and _norm(folder).startswith(_norm(self.folder)):
            self._load(clear=False)

    def show_session(self, kind, folder, title, processing=False):
        """processing (v38.2): the session is being processed right after the test (Settings -> General)."""
        self.folder = folder
        self.kind = kind
        self._auto = bool(processing)
        self._token += 1
        token = self._token
        self.title.setText(title)
        saved = {"static": "the static image and its raw matrix",
                 "postural": "the raw recording of every matrix and the videos",
                 "spot_marching": "the baseline image, the raw recording of every matrix and the videos"}.get(kind, "")
        if processing:
            self.subtitle.setText(f"Saved: {saved}. It is being processed now and its processed data is kept "
                                  "(Settings → General → Process each test right after it is saved).")
        else:
            self.subtitle.setText(f"Only what can't be made again was saved: {saved}. Nothing is processed while "
                                  "collecting – open the session in Data Processing to make its frames, COP / MAX "
                                  "pictures and analysis." if kind != "static" else
                                  f"Only what can't be made again was saved: {saved}. Nothing is processed while "
                                  "collecting – open the session in Data Processing to make its COP / MAX pictures "
                                  "and pressure table.")
        image = None
        if kind == "static":
            image = S.find_static_files(folder).get("frame")
        elif kind == "spot_marching":
            b = S.find_spot_baseline(folder)
            image = b.get("render") or b.get("snapshot")
        self.image_card.set_title("Static image" if kind == "static" else "Spot Marching baseline")
        self.image_card.setVisible(bool(image))
        self._image_path = image
        self.pose_btn.setVisible(False)
        self._load(clear=True)
        self._refresh_processing()

    def _load(self, clear=True):
        """Fill the table (in the background). clear=False: keep what is shown until the new rows are there."""
        folder, kind, processing, image = self.folder, self.kind, self._auto, self._image_path
        self._token += 1
        token = self._token
        if clear:
            self.image.set_image(None)
            self.image.set_placeholder("Loading…")
            self.table.set_rows([("files", "Saved files", "…")])
            self.note.setText("")
        parts = os.path.normpath(folder).split(os.sep)
        where = " / ".join(parts[-3:]) if len(parts) >= 3 else folder

        def work():
            return (PR.saved_summary(folder, kind), (load_qimage(image, 1000) if image and clear else None),
                    camera_saved(folder))

        def done(result):
            if token != self._token:
                return
            summary, img, (camera_text, camera_bytes) = result
            if image and clear:
                self.image.set_image(img)
                if img is None:
                    self.image.set_placeholder("Image not found.")
            rows = [("session", "Session", where)]
            eye_text = {"open": "eyes open", "closed": "eyes closed"}
            for name, eye, n, seconds in summary["recordings"]:
                label_ = f"{name} · {eye_text[eye]}" if name else eye_text[eye].capitalize()
                rows.append((f"rec_{name}_{eye}", label_, f"{n} matrices" + (f" · {seconds:.1f} s" if seconds else "")))
            total = 0
            for key, text in (("raw", "Raw matrix (ADC / voltage)" if kind == "static" else "Raw recording"),
                              ("video", "Video"), ("image", "Static image" if kind == "static" else "Baseline image")):
                files, size = summary[key]
                total += size
                if files:
                    rows.append((key, text, f"{files} file{'s' if files != 1 else ''} · {PR.human_size(size)}"))
            if camera_text:
                rows.append(("camera", "Camera", camera_text))
            self.pose_btn.setVisible(bool(camera_text))
            total += summary["other"][1] + camera_bytes
            rows.append(("total", "Session folder", PR.human_size(total)))
            if summary["processed"][0]:
                rows.append(("processed", "Processed data", PR.human_size(summary["processed"][1])))
            self.table.set_rows(rows)
            if kind != "static" and not summary["recordings"]:
                self.note.setText("Not enough data was recorded (fewer than two matrices) – this session can't be "
                                  "processed.")
            elif processing:
                self.note.setText("Open in Data Processing shows the progress, then the results.")
            else:
                made = "COP / MAX pictures and the pressure table" if kind == "static" else \
                    "frames, COP / MAX pictures and the analysis"
                self.note.setText(f"Data Processing → Process makes the {made} (Settings → Data Processing decides "
                                  "whether they are kept).")

        workers.run_task(work, on_done=done, owner=self)

    # ---- v38.2: where the processing after the test stands
    def _refresh_processing(self):
        manager = getattr(self.page.app, "processing", None)
        if not self._auto or manager is None or not self.folder or not os.path.isdir(self.folder):
            self.process_state.setVisible(False)
            self.process_bar.setVisible(False)
            return
        info = manager.describe(self.folder, self.kind)
        if info.job == "running":
            self._show_progress(*info.progress)
            return
        st = info.status
        if info.job == "queued":
            msg = "Waiting to be processed…"
        elif info.deleting:
            msg = "Its processed data is being deleted."
        elif st.state == "processed":
            msg = "Processed – Open in Data Processing shows the results."
        elif st.state == "partial":
            msg = f"Processing failed: {st.error}" if st.error else \
                "Processing did not finish – open it in Data Processing to process it again."
        else:
            msg = "Not processed – open it in Data Processing to process it."
        self.process_state.setText(msg)
        self.process_state.setVisible(True)
        self.process_bar.setVisible(False)

    def _show_progress(self, done, total, text):
        """ONE bar for the whole session (core.processing), the step that runs and "Step k of m · p %"."""
        caption = PR.progress_caption(done, total)
        self.process_state.setText(f"Processing… {text}" + (f" · {caption}" if caption else ""))
        self.process_state.setVisible(True)
        if total >= PR.STEP_UNITS:
            self.process_bar.setRange(0, total)
            self.process_bar.setValue(min(done, total))
        else:
            self.process_bar.setRange(0, 0)
        self.process_bar.setVisible(True)

    def _processing_changed(self, key):
        if self._auto and self.folder and key == _norm(self.folder):
            self._refresh_processing()

    def _processing_progress(self, key, done, total, text):
        if self._auto and self.folder and key == _norm(self.folder):
            self._show_progress(done, total, text)


# ============================================================
# PAGE
# ============================================================

class CollectionPage(DynamicCollectionMixin, QWidget):

    def __init__(self, app):
        super().__init__()
        self.setObjectName("Page")
        self.app = app
        self.serial_port = app.settings["serial_port"]
        self.demo_mat_enabled = bool(app.settings.get("demo_mat_enabled", False))
        self.base_directory = app.settings["base_directory"]

        self.running = False
        self.processing = False
        self._processing_jobs = 0
        self._postural_processing_pending = False
        self._postural_processing_jobs = 0
        self._postural_run_ids = {}
        self._mode_run_id = 0
        self.mode = "Static"
        self._spot = None              # running Spot Marching session (see _start_spot_session)
        self._durations = None         # (eyes open, pause, eyes closed) of the running recording
        self._active_static_run = None
        self._active_postural_run = None
        self._static_weight = None
        self._busy_dirs = {}           # v38: session folders being recorded / saved (Data Processing waits for them)
        self._host = None
        self._launching = False
        self._live_name = ""           # name shown in the status bar chip ("Spot Matching", "Postural", ...)
        self._last_status = ""
        self._countdown = 0
        self._countdown_timer = QTimer(self)
        self._countdown_timer.setInterval(1000)
        self._countdown_timer.timeout.connect(self._countdown_tick)
        self._pending = None
        self._phase_start = None
        self._phase = None
        self._phase_timer = QTimer(self)
        self._phase_timer.setInterval(100)
        self._phase_timer.timeout.connect(self._phase_tick)
        self._proc_timer = QTimer(self)
        self._proc_timer.setInterval(600)
        self._proc_timer.timeout.connect(self._processing_tick)
        self._session_dir = None
        self._last_result = None      # ("static", results) / ("postural", directory, name)
        # Plantar Pose Analysis: cameras
        self._cam_active = None       # CameraRun of the Static / Postural test being recorded
        self._cam_by_dir = {}         # session folder -> CameraRun of a Postural test whose video is being written
        self._camera_saving = set()   # 1.1: session folders whose camera clips are being moved in (no upload yet)
        self._live_badge_at = 0.0
        self._dynamic_init()

        self._build()
        self.live_settings_changed()
        # the Live View is live from the start: mat preview + cameras (20 pictures a second)
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(50)
        self._live_timer.timeout.connect(self._live_tick)
        self._live_timer.start()

    # ========================================================
    # PUBLIC (used by the main window)
    # ========================================================

    def set_serial_port(self, port):
        self.serial_port = port        # next test
        self._refresh_mat_badge()

    def set_demo_mat_enabled(self, enabled):
        self.demo_mat_enabled = bool(enabled)
        self._refresh_mat_badge()

    def _refresh_mat_badge(self):
        try:
            if self.demo_mat_enabled:
                set_badge(self.mat_badge, "Virtual Demo Mat", "success")
            else:
                set_badge(self.mat_badge, str(self.serial_port), "neutral")
        except Exception:
            pass

    def _acquisition_source(self):
        return "DEMO" if self.demo_mat_enabled else self.serial_port

    def set_base_directory(self, folder):
        self.base_directory = folder   # next test

    def refresh_disorders(self, disorders=None):
        """Refresh the subject condition dropdown after editing Defaults -> disorder list."""
        values = disorders or app_settings.get("disorders") or app_settings.DEFAULTS["disorders"]
        current = self.disorder_combo.currentText() if hasattr(self, "disorder_combo") else "None"
        self.disorder_combo.blockSignals(True)
        self.disorder_combo.clear()
        self.disorder_combo.addItems([str(v) for v in values])
        if self.disorder_combo.findText("Other") < 0 and self.disorder_combo.findText("Others") < 0:
            self.disorder_combo.addItem("Other")
        idx = self.disorder_combo.findText(current)
        self.disorder_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.disorder_combo.blockSignals(False)

    def is_running(self):
        # Processing jobs continue after recording controls are released.
        return bool(self.running or self._processing_jobs or self._postural_processing_jobs)

    def is_processing(self):
        return bool(self.processing or self._processing_jobs or self._postural_processing_jobs)

    def unit_changed(self):
        """Nothing on this page shows pressures any more (v38: the saved panel lists files)."""

    def camera_busy_paths(self):
        """Session folders whose camera clips are being moved into them right now (Google Drive waits)."""
        return set(self._camera_saving)

    def busy_paths(self):
        """v38: normalised session folders that are still being recorded or saved (not to be processed yet)."""
        return set(self._busy_dirs)

    def _set_busy(self, folder, reason=None):
        """Mark / unmark a session folder as being recorded or saved, and tell the pages that show it."""
        key = _norm(folder)
        if not key:
            return
        if reason:
            self._busy_dirs[key] = reason
        else:
            self._busy_dirs.pop(key, None)
        manager = getattr(self.app, "processing", None)
        if manager is not None:
            manager.changed.emit(key)

    def shutdown(self):
        """Stop any running capture without saving (used when the app closes)."""
        self._countdown_timer.stop()
        self._phase_timer.stop()
        self._live_timer.stop()
        self._publish_live("")
        self._dynamic_shutdown()
        self._camera_discard(self._cam_active)
        self._cam_active = None
        # recordings whose mat data stays on disk keep their camera clips: a Postural test whose video is still
        # being written, and the marching part of a Spot Marching session that is past its recording
        for folder, cam in list(self._cam_by_dir.items()):
            self._camera_keep(cam, folder)
        self._cam_by_dir.clear()
        sp = self._spot
        if sp is not None and sp.get("stage") not in ("baseline", "countdown", "spot"):
            self._camera_keep(sp.pop("cam", None), sp.get("dir"))
            self._camera_discard(sp.pop("cam_postural", None))
        if self._spot is not None and self._spot.get("stage") in ("baseline", "countdown", "spot"):
            # an unfinished Spot Marching session is useless without its recording
            for active in (self._active_static_run, self._active_postural_run):
                if active:
                    try:
                        active["stop_capture_now"]()
                    except Exception:
                        pass
            self._discard_spot_files()
            return
        for active in (self._active_static_run, self._active_postural_run):
            if not active:
                continue
            for key in ("stop_capture_now", "stop_and_discard"):
                try:
                    active[key]()
                except Exception:
                    pass

    # ========================================================
    # LAYOUT
    # ========================================================

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(26, 22, 26, 18)
        outer.setSpacing(16)

        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label("Data Collection", "h1"))
        titles.addWidget(label("Record static, postural, spot-matching or dynamic walking pressure data.", "secondary"))
        head.addLayout(titles, 1)
        outer.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(18)
        outer.addLayout(body, 1)

        # ---------------- left column ----------------
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        left_scroll.setFixedWidth(356)
        left = QWidget()
        left.setObjectName("Transparent")
        left_scroll.setWidget(left)
        col = QVBoxLayout(left)
        col.setContentsMargins(0, 0, 6, 0)
        col.setSpacing(14)
        body.addWidget(left_scroll)

        # subject
        subject = Card("Subject", icon="user")
        form = QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(4)
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("e.g. Shyam")
        self.weight_edit = QLineEdit()
        self.weight_edit.setPlaceholderText("65.5")
        self.height_edit = QLineEdit()
        self.height_edit.setPlaceholderText("170")
        self.name_error = label("", "error")
        self.weight_error = label("", "error")
        self.height_error = label("", "error")
        # v38.3: height in cm, or in feet + inches (Settings -> Defaults -> Height unit); always saved in cm
        self.height_ft = QLineEdit()
        self.height_ft.setPlaceholderText("5")
        self.height_in = QLineEdit()
        self.height_in.setPlaceholderText("7")
        ft_box = QWidget()
        ft_box.setObjectName("Transparent")
        ft_row = QHBoxLayout(ft_box)
        ft_row.setContentsMargins(0, 0, 0, 0)
        ft_row.setSpacing(4)
        ft_row.addWidget(self.height_ft, 1)
        ft_row.addWidget(label("′", "secondary"))
        ft_row.addWidget(self.height_in, 1)
        ft_row.addWidget(label("″", "secondary"))
        self.height_stack = QStackedWidget()
        self.height_stack.addWidget(self.height_edit)
        self.height_stack.addWidget(ft_box)
        self.height_unit = SegmentedControl([("cm", "cm"), ("ft", "ft")], app_settings.get("height_unit", "cm"))
        self.height_unit.changed.connect(self._height_unit_changed)
        self.height_stack.setCurrentIndex(1 if self.height_unit.value() == "ft" else 0)
        height_head = QWidget()
        height_head.setObjectName("Transparent")
        hh = QHBoxLayout(height_head)
        hh.setContentsMargins(0, 0, 0, 0)
        hh.setSpacing(6)
        hh.addWidget(label("Height", "secondary"))
        hh.addStretch(1)
        hh.addWidget(self.height_unit)
        form.addWidget(label("Name", "secondary"), 0, 0, 1, 2)
        form.addWidget(self.name_edit, 1, 0, 1, 2)
        form.addWidget(self.name_error, 2, 0, 1, 2)
        form.addWidget(label("Weight (kg)", "secondary"), 3, 0)
        form.addWidget(height_head, 3, 1)
        form.addWidget(self.weight_edit, 4, 0)
        form.addWidget(self.height_stack, 4, 1)
        form.addWidget(self.weight_error, 5, 0)
        form.addWidget(self.height_error, 5, 1)
        # optional demographics (Standing & Balance report)
        self.age_edit = QLineEdit()
        self.age_edit.setPlaceholderText("e.g. 23")
        self.gender_combo = QComboBox()
        self.gender_combo.addItems(["", "Male", "Female", "Other"])
        self.shoe_edit = QLineEdit()
        self.shoe_edit.setPlaceholderText("e.g. UK 8")
        form.addWidget(label("Age (years)", "secondary"), 6, 0)
        form.addWidget(label("Gender", "secondary"), 6, 1)
        form.addWidget(self.age_edit, 7, 0)
        form.addWidget(self.gender_combo, 7, 1)
        form.addWidget(label("Shoe size", "secondary"), 8, 0)
        form.addWidget(self.shoe_edit, 9, 0)
        self.disorder_combo = _ReliableDisorderComboBox()
        disorders = app_settings.get("disorders") or app_settings.DEFAULTS["disorders"]
        self.disorder_combo.addItems([str(x) for x in disorders])
        if self.disorder_combo.findText("Other") < 0:
            self.disorder_combo.addItem("Other")
        self.disorder_other = QLineEdit()
        self.disorder_other.setPlaceholderText("Specify other condition")
        self.disorder_other.setVisible(False)
        self.disorder_combo.currentTextChanged.connect(
            lambda value: self.disorder_other.setVisible(value.strip().lower() in ("other", "others"))
        )
        form.addWidget(label("Foot / joint condition", "secondary"), 8, 1)
        form.addWidget(self.disorder_combo, 9, 1)
        form.addWidget(self.disorder_other, 10, 1)
        form.addWidget(label("Age, gender, shoe size and condition are optional.", "caption", wrap=True),
                       11, 0, 1, 2)
        for e in (self.name_error, self.weight_error, self.height_error):
            e.setVisible(False)
        subject.add_layout(form)
        col.addWidget(subject)
        for edit in (self.name_edit, self.weight_edit, self.height_edit, self.height_ft, self.height_in):
            edit.textEdited.connect(lambda _t, e=edit: self._clear_error(e))
            edit.returnPressed.connect(self.on_start)

        # test type
        p1, pz, p2 = _phase_durations()
        test = Card("Test type", icon="activity")
        self.tiles = {
            "Static": TileButton("footprint", "Static", "Single pressure snapshot"),
            "Postural": TileButton("posture", "Postural",
                                   f"Eyes open {p1:g} s → pause {pz:g} s → closed {p2:g} s"),
            "Spot Marching": TileButton("activity", "Spot Matching",
                                        "Static baseline + 15 s stepping capture"),
            "Dynamic": TileButton("zap", "Dynamic", "Walking test · eyes open"),
        }
        self.tile_group = QButtonGroup(self)
        self.tile_group.setExclusive(True)
        for name, tile in self.tiles.items():
            self.tile_group.addButton(tile)
            test.add(tile)
            tile.clicked.connect(lambda _=False, n=name: self._set_mode(n))
        self.tiles["Static"].setChecked(True)
        col.addWidget(test)

        # start / stop
        actions = QVBoxLayout()
        actions.setSpacing(8)
        self.start_button = button("  Start test", icon="play", variant="success", size="lg", icon_size=16)
        self.start_button.clicked.connect(self.on_start)
        self.stop_button = button("  Stop", icon="stop", variant="danger", size="lg", icon_size=14)
        self.stop_button.clicked.connect(self.on_stop)
        self.stop_button.setEnabled(False)
        actions.addWidget(self.start_button)
        actions.addWidget(self.stop_button)
        self.busy = QProgressBar()
        self.busy.setTextVisible(False)
        self.busy.setRange(0, 0)
        self.busy.setVisible(False)
        actions.addWidget(self.busy)
        col.addLayout(actions)

        # activity log
        log = Card("Activity", icon="list")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        self.log.setMinimumHeight(120)
        f = self.log.font()
        f.setPointSizeF(f.pointSizeF() - 0.75)
        self.log.setFont(f)
        clear = button("Clear", size="sm", variant="ghost")
        clear.clicked.connect(self.log.clear)
        log.actions.addWidget(clear)
        log.add(self.log, 1)
        col.addWidget(log, 1)

        # Persistent background processing status; remains visible while another test is recorded.
        self.background_card = Card("Background processing", icon="activity", padding=10, spacing=6)
        self.background_status = label("No background jobs", "caption", wrap=True)
        self.background_progress = QProgressBar()
        self.background_progress.setTextVisible(False)
        self.background_progress.setRange(0, 100)
        self.background_progress.setValue(0)
        self.background_card.add(self.background_status)
        self.background_card.add(self.background_progress)
        col.addWidget(self.background_card)

        # ---------------- live view ----------------
        self.live_card = Card("Live View", icon="eye", subtitle="The live heatmap appears here during a test.")
        # back from a result / error page to the live mat and cameras (shown only on those pages)
        self.live_btn = button("  Live view", icon="eye", size="sm", icon_size=13,
                               tooltip="Back to the live pressure mat and cameras")
        self.live_btn.clicked.connect(self._back_to_live)
        self.live_btn.setVisible(False)
        self.live_card.actions.addWidget(self.live_btn)
        self.state_badge = badge("Idle", "neutral")
        self.live_card.actions.addWidget(self.state_badge)
        self.mat_badge = badge("Hardware Mat", "neutral")
        self.live_card.actions.addWidget(self.mat_badge)
        self.camera_badge = badge("Camera", "neutral")
        self.camera_badge.setVisible(False)
        self.live_card.actions.addWidget(self.camera_badge)
        self._refresh_mat_badge()
        body.addWidget(self.live_card, 1)

        # Plantar Pose Analysis: the pressure mat (a test's pages) on the left, the cameras on the right
        live_row = QHBoxLayout()
        live_row.setContentsMargins(0, 0, 0, 0)
        live_row.setSpacing(14)
        self.stack = QStackedWidget()
        live_row.addWidget(self.stack, 3)
        self.camera_column = CameraColumn()
        self.camera_column.setVisible(False)
        live_row.addWidget(self.camera_column, 2)
        self.live_card.add_layout(live_row, 1)

        # idle: the live mat when "mat live data" is on, otherwise (and for messages) the text
        self.idle = IdlePanel("footprint", READY_TITLE, READY_TEXT)
        self.stack.addWidget(self.idle)

        # countdown
        self.countdown_view = QWidget()
        cv = QVBoxLayout(self.countdown_view)
        cv.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.countdown_number = label("3", "big-number")
        self.countdown_number.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.countdown_text = label("", "h3")
        self.countdown_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cv.addWidget(self.countdown_number)
        cv.addWidget(self.countdown_text)
        hint = label(COUNTDOWN_HINT, "muted")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cv.addWidget(hint)
        self.stack.addWidget(self.countdown_view)

        # live
        self.live_view = QWidget()
        lv = QVBoxLayout(self.live_view)
        lv.setContentsMargins(0, 0, 0, 0)
        lv.setSpacing(10)
        self.phase_tracker = PhaseTracker()
        lv.addWidget(self.phase_tracker)
        self.host_slot = QVBoxLayout()
        self.host_slot.setContentsMargins(0, 0, 0, 0)
        lv.addLayout(self.host_slot, 1)
        # v38.3: a Postural test (also the one after Spot Marching) opens with the live mat - this button starts it
        self.start_postural_btn = button("  Start Postural", icon="play", variant="success", size="lg", icon_size=16,
                                         tooltip="The subject stands correctly on the mat: start the get-ready "
                                                 "buffer (live mat, not recorded), then the recording")
        self.start_postural_btn.clicked.connect(self._begin_postural)
        self.start_postural_btn.setVisible(False)
        lv.addWidget(self.start_postural_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        self.live_hint = label("", "caption")
        self.live_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lv.addWidget(self.live_hint)
        self.stack.addWidget(self.live_view)

        # processing
        self.processing_view = LoadingPanel("Processing…", with_progress=True)
        self.stack.addWidget(self.processing_view)

        # v38: what a test saved (nothing is processed while collecting)
        self.saved_view = SavedPanel(self)
        self.stack.addWidget(self.saved_view)

        # error
        self.error_view = EmptyState("alert", "Something went wrong", "", "Open Settings",
                                     on_click=lambda: self.app.open_settings())
        self.stack.addWidget(self.error_view)

        self.stack.setCurrentWidget(self.idle)

        self._wheel_guard = WheelGuard(self).attach(self)     # the wheel never changes gender / condition

        # keyboard: S / Space capture during a Static test
        self._capture_shortcuts = []
        for key in ("S", "Space"):
            sc = QShortcut(QKeySequence(key), self.live_card)
            sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            sc.activated.connect(self._shortcut_capture)
            sc.setEnabled(False)
            self._capture_shortcuts.append(sc)

    # ========================================================
    # LIVE VIEW WHILE NO TEST RUNS  +  CAMERAS   (Plantar Pose Analysis)
    # ========================================================

    def _mat_hub(self):
        return getattr(self.app, "mat_hub", None) or mat_hub.hub()

    def _cameras(self):
        return getattr(self.app, "cameras", None)

    def live_settings_changed(self):
        """Settings -> General -> Live view / Cameras changed (the main window has set up the hubs already)."""
        mat_live = bool(app_settings.get("live_mat_idle", True))
        cams = self._cameras()
        cam_on = bool(cams is not None and cams.enabled and cams.any_used())
        cam_live = cam_on and bool(app_settings.get("live_camera_idle", True))
        self.idle.set_live(mat_live)
        if mat_live and cam_live:
            text = "Live pressure mat and cameras. A test records both."
        elif mat_live:
            text = "Live pressure mat." + (" The cameras come on with a test." if cam_on else "")
        elif cam_live:
            text = "Live cameras. The pressure heatmap appears here during a test."
        else:
            text = "The live heatmap" + (" and the cameras appear" if cam_on else " appears") + " here during a test."
        self._idle_subtitle = text
        if not self.running:
            self.live_card.set_subtitle(text)
        self._live_badge_at = 0.0

    def close_live(self):
        """The app is closing: stop the live view (the window closes the mat connection and the cameras)."""
        self._live_timer.stop()

    def _camera_panels_wanted(self):
        """The camera panels belong to the live pages: always while a test is being set up / recorded, on the
        idle page only when "camera live data" is on. Result pages get the full width."""
        cams = self._cameras()
        if cams is None or not cams.enabled or not cams.any_used():
            return False
        page = self.stack.currentWidget()
        if page is self.live_view or page is self.countdown_view:
            return True
        if page is self.idle:
            return self.running or bool(app_settings.get("live_camera_idle", True))
        return False

    def _live_tick(self):
        """20 times a second: keep the mat connection up, repaint the idle mat and the camera panels."""
        hub = self._mat_hub()
        try:
            hub.poll()
        except Exception:
            pass
        cams = self._cameras()
        if cams is not None:
            cams.want("test", bool(self.running))          # cameras are on for the whole test, countdown included
        page = self.stack.currentWidget()
        shown = self.isVisible()
        if shown and page is self.idle and self.idle.live_shown():
            self.idle.show_snapshot(hub.snapshot())
        want_cams = self._camera_panels_wanted()
        if self.camera_column.isVisible() != want_cams:
            self.camera_column.setVisible(want_cams)
        if shown and want_cams:
            self.camera_column.refresh(cams, recording=self._camera_recording())
        back = (not self.running and page is not self.idle and page is not self.live_view
                and page is not self.countdown_view
                and (self.idle._live or (cams is not None and cams.enabled and cams.any_used()
                                         and app_settings.get("live_camera_idle", True))))
        if self.live_btn.isVisible() != bool(back):
            self.live_btn.setVisible(bool(back))
        now = time.monotonic()
        if now - self._live_badge_at >= 0.5:
            self._live_badge_at = now
            self._refresh_camera_badge()

    def _refresh_camera_badge(self):
        cams = self._cameras()
        if cams is None or not cams.enabled or not cams.any_used():
            self.camera_badge.setVisible(False)
            return
        self.camera_badge.setVisible(True)
        if not cams.wanted():
            set_badge(self.camera_badge, "Camera · on with a test", "neutral")
            return
        states = [cams.snapshot(v)["state"] for v in CAM.VIEWS if cams.used(v)]
        if states and all(st == "live" for st in states):
            set_badge(self.camera_badge, "Camera · live" if cams.shared() or len(states) == 1 else "Cameras · live",
                      "success")
        elif any(st == "live" for st in states):
            set_badge(self.camera_badge, "1 of 2 cameras live", "warning")
        elif any(st == "connecting" for st in states):
            set_badge(self.camera_badge, "Camera · connecting", "neutral")
        else:
            set_badge(self.camera_badge, "Camera not connected", "danger")

    def _back_to_live(self):
        if self.running:
            return
        self.stack.setCurrentWidget(self.idle)
        self._set_state("Idle", "neutral")
        self.live_card.set_subtitle(getattr(self, "_idle_subtitle", ""))

    def _camera_recording(self):
        runs = [self._cam_active]
        if self._spot is not None:
            runs += [self._spot.get("cam"), self._spot.get("cam_postural")]
        dyn = getattr(self, "_dyn", None)
        if dyn is not None:
            runs.append(dyn.get("cam"))
        return any(r is not None and not r.closed and r.recording for r in runs)

    def _camera_start(self, test):
        """A CameraRun for the test that is starting, or None when no camera is in use."""
        cams = self._cameras()
        if cams is None or not cams.enabled or not cams.any_used():
            return None
        cams.want("test", True)
        try:
            run = CAM.CameraRun(cams, test)
        except Exception as e:
            self._status(f"The cameras could not be prepared: {e}", "warning")
            return None
        return run if run.active else None

    def _camera_still(self, run, name, label_):
        if run is None or run.closed:
            return
        try:
            if not run.still(name, label_):
                self._status("Camera: no picture could be taken (camera not connected).", "warning")
        except Exception as e:
            self._status(f"Camera picture failed: {e}", "warning")

    def _camera_discard(self, run):
        if run is not None:
            try:
                run.discard()
            except Exception:
                pass

    def _camera_keep(self, run, folder):
        """The app is closing: move the clips into the session now (waits for the files), or delete them."""
        if run is None or run.closed:
            return
        try:
            if folder and os.path.isdir(folder):
                run.finalize(folder)
                return
        except Exception:
            pass
        self._camera_discard(run)

    def _camera_save(self, run, folder, announce=True):
        """Move what the cameras recorded into <folder>/Camera (in the background), then queue its pose analysis."""
        if run is None or run.closed or not folder:
            return

        key = _norm(folder)
        self._camera_saving.add(key)

        def done(meta):
            self._camera_saving.discard(key)
            if not meta:
                if announce:
                    self._status("Camera: nothing was recorded for this test (camera not connected).", "warning")
                return
            clips, stills = len(meta.get("clips", [])), len(meta.get("stills", []))
            self._status(f"Camera: {clips} clip{'s' if clips != 1 else ''} and {stills} picture"
                         f"{'s' if stills != 1 else ''} saved with the session.", "success")
            self.saved_view.camera_changed(folder)
            self._camera_saved_hook(folder)
            pose = getattr(self.app, "pose", None)
            if pose is not None:
                pose.session_recorded(folder)
            self.app.sync_cloud_session(folder, "camera clips")      # 1.1: the clips go to Google Drive too

        def failed(e):
            self._camera_saving.discard(key)
            self._status(f"The camera clips could not be saved: {e}", "error")

        workers.run_task(run.finalize, folder, on_done=done, owner=self, on_error=failed)

    def _camera_saved_hook(self, folder):
        """Dynamic results panel: show the Pose Analysis button once the clips are in the session."""
        btn = getattr(self, "dynamic_pose_btn", None)
        if btn is not None and self._session_dir and _norm(folder) == _norm(self._session_dir):
            btn.setVisible(True)

    # ========================================================
    # HELPERS
    # ========================================================

    def _set_mode(self, mode):
        self.mode = mode

    def _set_state(self, text, kind):
        set_badge(self.state_badge, text, kind)

    def _log(self, msg):
        stamp = datetime.now().strftime("%H:%M:%S")
        for line in str(msg).strip().splitlines() or [""]:
            self.log.appendPlainText(f"{stamp}  {line}")
            stamp = " " * len(stamp)

    def _status(self, msg, state="running"):
        """Thread-safe: the capture modules call this from worker threads."""
        def ui():
            self._last_status = str(msg)
            self._log(msg)
            self.app.set_status(msg, state)
            self._track_phase(str(msg))
        if threading.current_thread() is threading.main_thread():
            ui()
        else:
            workers.on_ui(ui)

    def _clear_error(self, edit):
        edit.setProperty("error", False)
        repolish(edit)
        err = {self.name_edit: self.name_error, self.weight_edit: self.weight_error,
               self.height_edit: self.height_error, self.height_ft: self.height_error,
               self.height_in: self.height_error}[edit]
        err.setVisible(False)

    def _error(self, edit, err_label, text):
        edit.setProperty("error", True)
        repolish(edit)
        err_label.setText(text)
        err_label.setVisible(True)

    def _validate_inputs(self):
        for edit in (self.name_edit, self.weight_edit, self.height_edit, self.height_ft, self.height_in):
            self._clear_error(edit)
        name = self.name_edit.text().strip()
        weight_str = self.weight_edit.text().strip().replace(",", ".")
        ok = True
        weight = height = None
        if not name:
            self._error(self.name_edit, self.name_error, "Please enter the subject's name.")
            ok = False
        try:
            weight = float(weight_str)
            if weight <= 0:
                raise ValueError
        except ValueError:
            self._error(self.weight_edit, self.weight_error, "Enter a number, e.g. 65.5")
            ok = False
        height, height_box = self._height_cm()         # v38.3: cm, or feet + inches converted to cm
        if height is None:
            self._error(height_box, self.height_error, "Enter feet and inches, e.g. 5′ 7″"
                        if self.height_unit.value() == "ft" else "Enter a number, e.g. 170")
            ok = False
        if not ok:
            return None
        return name, weight, height

    def _ensure_data_folder(self):
        """Never save a test into a folder the user didn't choose."""
        folder = self.base_directory
        if folder and os.path.isdir(folder):
            return True
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Data folder not found")
        box.setText("The data folder for new sessions doesn't exist.")
        box.setInformativeText(f"{folder}\n\nCreate it, or choose your existing data folder in Settings.")
        create = box.addButton("Create this folder", QMessageBox.ButtonRole.AcceptRole)
        settings = box.addButton("Open Settings", QMessageBox.ButtonRole.ActionRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is create:
            try:
                os.makedirs(folder, exist_ok=True)
                return True
            except OSError as e:
                QMessageBox.critical(self, "Data folder", f"Could not create the folder:\n{e}")
                return False
        if box.clickedButton() is settings:
            self.app.open_settings()
        return False

    def _publish_live(self, text, kind="accent"):
        """What the running test is doing right now -> the main window's status bar (visible on every page)."""
        try:
            self.app.set_live_status(text, kind)
        except Exception:
            pass

    @staticmethod
    def _seconds_left(duration, elapsed):
        """Whole seconds still to go (rounded up, never negative) - what a countdown should show."""
        return max(0, int(math.ceil(float(duration) - float(elapsed) - 1e-6)))

    def _set_background_status(self, text, busy=None, value=None):
        """Update the persistent sidebar progress indicator on the GUI thread."""
        try:
            running = busy is True or (value is not None and value < 100)
            self.app.set_background_status(str(text) if running else "")
        except Exception:
            pass
        self.background_status.setText(text)
        if busy is True:
            self.background_progress.setRange(0, 0)
        elif value is not None:
            self.background_progress.setRange(0, 100)
            self.background_progress.setValue(max(0, min(100, int(value))))
        elif busy is False:
            self.background_progress.setRange(0, 100)
            self.background_progress.setValue(100)

    def _controls_running(self, running):
        self.start_button.setEnabled(not running)
        self.busy.setVisible(running)
        for tile in self.tiles.values():
            tile.setEnabled(not running)
        for edit in (self.name_edit, self.weight_edit, self.height_edit, self.height_ft, self.height_in, self.age_edit,
                     self.shoe_edit, self.disorder_other):
            edit.setReadOnly(running)
        self.height_unit.setEnabled(not running)
        self.gender_combo.setEnabled(not running)
        self.disorder_combo.setEnabled(not running)

    def _demographics(self):
        condition = self.disorder_combo.currentText().strip()
        if condition.casefold() in ("other", "others"):
            condition = self.disorder_other.text().strip() or "Other"
        return {"age": self.age_edit.text().strip() or None,
                "gender": self.gender_combo.currentText().strip() or None,
                "shoe_size": self.shoe_edit.text().strip() or None,
                "foot_joint_condition": condition or None}

    def _reset_controls(self):
        self.idle.countdown(None)
        self.idle.set(icon="footprint", title=READY_TITLE, text=READY_TEXT)
        self.live_card.set_subtitle(getattr(self, "_idle_subtitle", "The live heatmap appears here during a test."))
        self.running = False
        self.processing = bool(self._processing_jobs or self._postural_processing_jobs)
        if self.processing:
            self._set_background_status(f"{self._processing_jobs + self._postural_processing_jobs} background job(s) running", busy=True)
        self._active_static_run = None
        self._active_postural_run = None
        self._pending = None
        self._countdown_timer.stop()
        self._phase_timer.stop()
        self._proc_timer.stop()
        self.stop_button.setEnabled(False)
        self._controls_running(False)
        self._live_name = ""
        self._publish_live("")
        for sc in self._capture_shortcuts:
            sc.setEnabled(False)

    def _new_host(self):
        self.start_postural_btn.setVisible(False)
        if self._host is not None:
            self._host.clear()
        container = QWidget()
        lay = QVBoxLayout(container)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        while self.host_slot.count():
            item = self.host_slot.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.host_slot.addWidget(container, 1)
        self._host = QtCaptureHost(container)
        return self._host

    def _show_error(self, title, text):
        self.error_view.set(title=title, text=text, icon="alert")
        self.stack.setCurrentWidget(self.error_view)
        self._set_state("Error", "danger")

    def _show_hardware_disconnect_warning(self, text):
        """Show a simple warning; technical serial details stay in the log."""
        QMessageBox.warning(
            self,
            "Arduino / Pressure Mat Disconnected",
            "The Arduino / pressure mat was disconnected during the test.\n\n"
            "The test has been stopped and no data was saved."
        )

    # ========================================================
    # START
    # ========================================================

    def on_start(self):
        if self.running:
            self.app.toast("A test is already in progress.", "info", duration=2500)
            return

        mode = self.mode
        validated = self._validate_inputs()
        if validated is None:
            self.app.set_status("Please check the subject details.", "warning")
            return
        name, weight, height = validated

        if mode not in ("Static", "Postural", "Spot Marching", "Dynamic"):
            QMessageBox.critical(self, "Unknown test type", f"Unrecognized test type: {mode}")
            return

        if not self._ensure_data_folder():
            return

        # v38.9: no worker processes are started here any more - starting up to 8 of them competed with the live mat
        # and the serial capture; nothing is processed while collecting (Data Processing starts them when it opens)

        self._mode_run_id += 1
        self.running = True
        self._controls_running(True)
        self.stop_button.setEnabled(True)            # Stop cancels the countdown
        self.live_card.set_subtitle(f"{mode} test · {name} · {weight:g} kg · {height:g} cm")
        if mode == "Spot Marching":
            self._start_spot_session(name, weight, height)
            return
        self._pending = (mode, name, weight, height)
        self._start_countdown(f"Starting {mode.lower()} test for {name}")
        self._status(f"Starting in 3 seconds for {name}...")

    def _start_countdown(self, text):
        self._countdown = 3
        self.countdown_number.setText("3")
        self.countdown_text.setText(text)
        self._countdown_caption = f"{text}\n{COUNTDOWN_HINT}"
        # with mat live data on, the live mat stays visible and carries the countdown
        if self.idle.countdown("3", self._countdown_caption):
            self.stack.setCurrentWidget(self.idle)
        else:
            self.stack.setCurrentWidget(self.countdown_view)
        self._set_state("Starting", "warning")
        self._countdown_label = self._pending[0] if self._pending else self.mode
        self._publish_countdown()
        self._countdown_timer.start()

    def _publish_countdown(self):
        names = {"Spot Marching Recording": "Spot Matching", "Spot Postural": "Postural (after Spot Matching)",
                 "Spot Marching": "Spot Matching", "Dynamic": "Dynamic · static stance",
                 "Dynamic Walk": "Dynamic walking"}
        name = names.get(getattr(self, "_countdown_label", ""), getattr(self, "_countdown_label", "") or "Test")
        self._publish_live(f"{name} · starting in {max(self._countdown, 0)} s", "warning")

    def _countdown_tick(self):
        self._countdown -= 1
        if self._countdown > 0:
            self.countdown_number.setText(str(self._countdown))
            if self.idle._counting:
                self.idle.countdown(str(self._countdown), getattr(self, "_countdown_caption", ""))
            self._publish_countdown()
            return
        self._countdown_timer.stop()
        self.idle.countdown(None)
        pending, self._pending = self._pending, None
        if pending is None:
            return
        mode, name, weight, height = pending
        if mode == "Static":
            self._launch_static(name, weight, height)
        elif mode == "Dynamic":
            self._launch_dynamic(name, weight, height)
        elif mode == "Dynamic Walk":
            self._launch_dynamic_walk()
        elif mode == "Spot Marching Recording":
            self._launch_spot_recording()
        elif mode == "Spot Postural":
            self._launch_postural(name, weight, height, session_dir=self._spot["postural_dir"], chained=True)
        else:
            self._launch_postural(name, weight, height)

    # ========================================================
    # STOP
    # ========================================================

    def on_stop(self):
        if self.mode == "Dynamic" and self._dynamic_active():
            self._dynamic_stop_clicked()
            return
        if self._pending is not None:                  # still counting down
            pending, self._pending = self._pending, None
            self._countdown_timer.stop()
            self.idle.countdown(None)
            if pending[0] == "Dynamic Walk":
                # v37: between the static stance and the walk - nothing is saved
                self._finish_dynamic(False, None, discard_quietly=True)
                return
            if pending[0] == "Spot Postural" and self._spot is not None:
                # the Spot Marching recording is kept; only the Postural part is skipped
                self._status("Postural test cancelled - saving the Spot Marching recording.")
                self._finish_spot_session()
                return
            if pending[0] == "Spot Marching Recording" and self._spot is not None:
                self._discard_spot_session("Spot Marching cancelled - nothing was saved.")
                return
            self._reset_controls()
            self.stack.setCurrentWidget(self.idle)
            self._set_state("Idle", "neutral")
            self._status("Start cancelled.", "idle")
            return

        if self._active_static_run:
            active = self._active_static_run
            active["stop_capture_now"]()
            active["stop_and_discard"]()
            return

        active = self._active_postural_run
        if active is None:
            return

        active["stop_capture_now"]()
        self._phase_timer.stop()
        if self._phase in ("preview", "buffer") and not (self._spot is not None and self._spot.get("stage") == "spot"):
            # v38.3: Postural live preview / get-ready buffer - nothing is recorded yet, so there is nothing to save
            self.start_postural_btn.setVisible(False)
            active["stop_and_discard"]()
            return

        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Stop test")
        box.setText("Do you want to save this data?")
        if self._spot is not None and self._spot.get("stage") == "spot":
            box.setInformativeText("Save keeps the Spot Marching recording made so far. "
                                   "Discard deletes this whole Spot Marching session (baseline included).")
        elif self._spot is not None and self._spot.get("stage") == "postural":
            box.setInformativeText("Save keeps the Postural recording made so far. Discard deletes only the "
                                   "Postural part; the Spot Marching recording is kept.")
        else:
            box.setInformativeText("Save keeps what was recorded so far (raw recording and video). It can be "
                                   "processed in Data Processing.")
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        save = box.addButton("Yes, save", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(save)
        box.exec()
        if box.clickedButton() is discard:
            active["stop_and_discard"]()
        else:
            if self._spot is None:
                self._enter_processing("Saving the recorded data (raw recording and video)…")
            active["stop_and_save"]()

    def _shortcut_capture(self):
        dyn = getattr(self, "_dyn", None)
        if dyn is not None and dyn.get("stage") == "static":         # v37: Dynamic static stance
            self._dynamic_capture_static()
            return
        active = self._active_static_run
        if active:
            active["stop_and_save"]()

    # ========================================================
    # STATIC
    # ========================================================

    def _configure_background_for(self, test_key):
        """Global background removal is the master override; otherwise use the test-specific switch."""
        global_on = bool(app_settings.get("remove_background"))
        local_on = bool(app_settings.get(f"{test_key}_remove_background", False))
        threshold = (app_settings.get("remove_background_threshold", 50) if global_on
                     else app_settings.get(f"{test_key}_remove_background_threshold", 50))
        RND.set_white_background(global_on or local_on, threshold)

    def _launch_static(self, name, weight, height):
        self._configure_background_for("static")
        import static_module
        self._static_weight = float(weight)
        self._static_source = None

        self._status(f"Running static capture for {name}. Watch the live preview, then click Capture.")
        host = self._new_host()
        self.phase_tracker.setVisible(False)
        self.live_hint.setText(("Virtual Demo Mat: synthetic frames are being acquired and will be saved with this test.  " if self.demo_mat_enabled else "") + "Press  Capture  or  S / Space  when the subject is standing still.")
        self.stack.setCurrentWidget(self.live_view)
        self._set_state("Live", "success")
        self._live_name = "Static"
        self._publish_live("Static test · live · press Capture (S / Space) when the subject stands still", "success")

        self._launching = True
        try:
            result = static_module.run_static_capture(
                subject_name=name,
                subject_weight=weight,
                subject_height=height,
                parent_frame=host,
                serial_port=self._acquisition_source(),
                on_status=lambda msg: self._status(msg),
                on_complete=self._static_on_complete,
                on_abort=lambda: workers.on_ui(self._static_aborted),
                on_hardware_error=lambda reason=None: workers.on_ui(self._static_hardware_disconnected, reason),
                SAVE_DIR=self.base_directory,
                demographics=self._demographics(),
                run_analysis=False,          # v38: only the snapshot (image + ADC / voltage CSV) is saved
                # the camera picture is taken at the instant the mat frame is captured
                on_matrix=lambda _m: self._camera_still(self._cam_active, "Static", "Static capture"),
            )
        except Exception as e:
            result = None
            self._last_status = f"Could not start the static test: {e}"
        self._launching = False

        if result is None:
            self._launch_failed()
            return

        self._cam_active = self._camera_start("Static")
        self._active_static_run = result
        self._last_name = name
        for sc in self._capture_shortcuts:
            sc.setEnabled(True)
        host.focus_canvas()

    def _static_on_complete(self, file_path=None, Out=None):
        if self._launching:        # serial port failed inside run_static_capture
            return
        workers.on_ui(self._static_saved, file_path, Out)

    def _static_aborted(self):
        self._camera_discard(self._cam_active)
        self._cam_active = None
        self._reset_controls()
        if self._host is not None:
            self._host.clear()
            self._host = None
        self.stack.setCurrentWidget(self.idle)
        self._set_state("Idle", "neutral")
        self._status("Test stopped - no snapshot was saved.", "idle")

    def _static_hardware_disconnected(self, reason=None):
        self._camera_discard(self._cam_active)
        self._cam_active = None
        self._reset_controls()
        if self._host is not None:
            self._host.clear()
            self._host = None
        self.stack.setCurrentWidget(self.idle)
        self._set_state("Idle", "neutral")
        message = reason or "Arduino / pressure mat disconnected during the test. The test was stopped and no data was saved."
        self._status("Arduino / pressure mat disconnected - test discarded.", "warning")
        self._show_hardware_disconnect_warning(message)

    def _static_saved(self, file_path, out_folder):
        """v38: the snapshot is saved (heatmap image + ADC / voltage CSV) - nothing is processed here."""
        for sc in self._capture_shortcuts:
            sc.setEnabled(False)
        self.stop_button.setEnabled(False)
        self._active_static_run = None
        cam, self._cam_active = self._cam_active, None
        if self._host is not None:
            self._host.clear()
            self._host = None
        if file_path is None:
            self._camera_discard(cam)
            self._reset_controls()
            self._show_error("The snapshot could not be saved", self._last_status or "Unknown error.")
            self.app.set_status("The snapshot could not be saved.", "error")
            return
        folder = out_folder or os.path.dirname(file_path)
        self._session_dir = folder
        self._reset_controls()
        self.app.mark_sessions_dirty()
        self._camera_save(cam, folder)
        started, reason = self._process_after_test("static", folder)
        self._show_saved("static", folder, "Static test saved", processing=started)
        self._status(f"Static snapshot saved: {folder}", "success")
        self.app.sync_cloud_session(folder)
        self._after_saved("Static test saved", folder, started, reason, show=True,
                          hint="Process it in Data Processing to see the results.")

    def _show_saved(self, kind, folder, title, processing=False):
        self._last_result = (kind, folder)
        self._session_dir = folder
        self.stack.setCurrentWidget(self.saved_view)
        self._set_state("Saved", "success")
        self.saved_view.show_session(kind, folder, title, processing)

    # ---- v38.2: Settings -> General -> "Process each test right after it is saved"
    def _process_after_test(self, kind, folder):
        """Queue the session that was just saved in Data Processing when the switch is on. Its processed data is KEPT:
        the test is processed to have its results, and "temporary" (Settings -> Data Processing) would delete them
        again as soon as another session is looked at. Returns (started, reason why it could not start); (False, "")
        when the switch is off or there is nothing to process (Dynamic)."""
        if not app_settings.get("process_after_test", False) or kind not in PR.KINDS or not folder:
            return False, ""
        manager = getattr(self.app, "processing", None)
        if manager is None:
            return False, ""
        reason = manager.process(folder, kind, permanent=True)
        return not reason, reason

    def _after_saved(self, title, folder, started, reason, show, hint):
        """The toast after a test was saved. Processing started (v38.2): the app goes to Data Processing, which shows
        the session's progress bar and then its results - unless another test is running or another page is shown
        (then it is processed in the background and the toast offers Open)."""
        self._update_outputs()
        open_it = [("Open in Data Processing", lambda f=folder: self.app.show_processing(f))]
        if started:
            if show and not self.running and self.app.stack.currentWidget() is self:
                self.app.show_processing(folder)
                self.app.toast(title, "success", detail="Processing it now – its processed data is kept.")
            else:
                self.app.toast(title, "success", detail="Processing it in the background – its processed data is "
                                                        "kept.", actions=open_it)
        elif reason:
            self.app.toast(title, "warning", detail=f"It can't be processed right away: {reason}", duration=8000,
                           actions=open_it)
        else:
            self.app.toast(title, "success", detail=hint, actions=open_it)

    # ========================================================
    # SPOT MARCHING
    #
    #   Start -> Spot_Marching_Analysis/<timestamp>/ is created (ONE folder)
    #   1. static baseline: live preview, Capture / S / Space
    #   2. 3 s countdown -> 15 s eyes open -> 2 s -> 15 s eyes closed
    #   3. immediately: "Continue with the Postural test?"
    #      yes -> 3 s countdown -> Postural recording into <session>/Postural
    #   4. only now the videos are written (v38: nothing is processed - Data Processing does that)
    # ========================================================

    SPOT_DURATIONS = (15.0, 2.0, 15.0)

    def _start_spot_session(self, name, weight, height):
        self._configure_background_for("spot")
        self.SPOT_DURATIONS = (float(app_settings.get("spot_duration") or 15), 0.0, 0.0)
        stamp = datetime.now().strftime("%d-%m-%Y_%H-%M")
        root = os.path.join(self.base_directory, name, "Spot_Marching_Analysis")
        folder = os.path.join(root, stamp)
        if os.path.exists(folder):                     # two tests in the same minute
            folder = os.path.join(root, datetime.now().strftime("%d-%m-%Y_%H-%M-%S"))
        adc_threshold = RND.adc_threshold()        # one threshold for baseline, marching and Postural
        try:
            os.makedirs(folder, exist_ok=True)
            tag = f"{name}_{weight}kg"
            demo = self._demographics()
            S.write_session_info(os.path.join(folder, f"session_info_{tag}_{os.path.basename(folder)}.csv"),
                                 name, weight, height, os.path.basename(folder), age=demo["age"],
                                 gender=demo["gender"], shoe_size=demo["shoe_size"], test_type="Spot Marching",
                                 adc_threshold=adc_threshold, foot_joint_condition=demo.get("foot_joint_condition"))
        except OSError as e:
            self._reset_controls()
            self._show_error("Could not create the session folder", f"{folder}\n\n{e}")
            return
        self._set_busy(folder, "recording")
        self._spot = {"dir": folder, "name": name, "weight": weight, "height": height,
                      "postural_dir": os.path.join(folder, S.SPOT_POSTURAL_DIR),
                      "stage": "baseline", "recordings": [], "baseline_matrix": None,
                      "adc_threshold": adc_threshold}
        self._session_dir = folder
        self._launch_spot_baseline()

    def _launch_spot_baseline(self):
        import static_module
        sp = self._spot
        self._status(f"Spot Marching baseline: position {sp['name']} and press Capture / S / Space.")
        host = self._new_host()
        self.phase_tracker.setVisible(False)
        self.live_hint.setText(("Virtual Demo Mat: the baseline frame is synthetic data.  " if self.demo_mat_enabled else "")
                               + "Capture the static baseline (Capture, S or Space) while the subject stands still. "
                               "It is the reference foot area for the angle analysis.")
        self.stack.setCurrentWidget(self.live_view)
        self._set_state("Baseline", "success")
        self._live_name = "Spot Matching"
        self._publish_live("Spot Matching · baseline · press Capture (S / Space) while the subject stands still", "success")
        self._launching = True

        def keep_matrix(m):
            sp["baseline_matrix"] = m
            self._camera_still(sp.get("cam"), "Baseline", "Baseline (standing)")

        sp["cam"] = self._camera_start("Spot Marching")

        try:
            result = static_module.run_static_capture(
                subject_name=sp["name"], subject_weight=sp["weight"], subject_height=sp["height"],
                parent_frame=host, serial_port=self._acquisition_source(),
                on_status=lambda msg: self._status(msg),
                on_complete=self._spot_baseline_complete,
                on_abort=lambda: workers.on_ui(self._discard_spot_session, "Spot Marching stopped - nothing was saved."),
                on_hardware_error=lambda reason=None: workers.on_ui(self._spot_hardware_disconnected, reason),
                SAVE_DIR=self.base_directory, save_dir=sp["dir"], run_analysis=False, on_matrix=keep_matrix,
                adc_threshold=sp["adc_threshold"])
        except Exception as e:
            result = None
            self._last_status = f"Could not start the Spot Marching baseline: {e}"
        self._launching = False
        if result is None:
            self._discard_spot_files()
            self._launch_failed()
            return
        self._active_static_run = result
        self._last_name = sp["name"]
        for sc in self._capture_shortcuts:
            sc.setEnabled(True)
        host.focus_canvas()

    def _spot_baseline_complete(self, file_path=None, out_folder=None):
        if self._launching:
            return
        workers.on_ui(self._spot_baseline_saved, file_path)

    def _spot_baseline_saved(self, file_path):
        for sc in self._capture_shortcuts:
            sc.setEnabled(False)
        self._active_static_run = None
        sp = self._spot
        if sp is None:
            return
        if not file_path or not os.path.isfile(file_path):
            self._discard_spot_files()
            self._reset_controls()
            self._show_error("Baseline capture failed", self._last_status or "No baseline image was saved.")
            return
        # Draw the baseline with EXACTLY the renderer of the recorded frames (core/render.py),
        # so "area >= 85 % of the baseline area" compares like with like.
        try:
            import spot_marching_module
            spot_marching_module.render_baseline(sp["dir"], sp.get("baseline_matrix"), threshold=sp["adc_threshold"])
        except Exception as e:
            self._status(f"Baseline image could not be prepared: {e}", "warning")
        if self._host is not None:
            self._host.clear()
            self._host = None
        sp["stage"] = "countdown"
        self._pending = ("Spot Marching Recording", sp["name"], sp["weight"], sp["height"])
        self._start_countdown("Starting Spot Marching")
        self._status("Baseline saved. Spot Marching starts in 3 seconds…")

    def _launch_spot_recording(self):
        import posturography_module
        sp = self._spot
        sp["stage"] = "spot"
        p1, pz, p2 = self.SPOT_DURATIONS
        self._status(f"Spot Marching recording for {sp['name']}: {p1:g} s eyes open → {pz:g} s transition → "
                     f"{p2:g} s eyes closed.")
        host = self._new_host()
        self._live_name = "Spot Matching"
        self.phase_tracker.setVisible(True)
        self.phase_tracker.set_test("Spot Marching", "Transition")
        spot_buffer = float(app_settings.get("spot_start_buffer", 5) or 0)
        self.phase_tracker.set_phase("buffer" if spot_buffer > 0 else "eyes_open")
        self.live_hint.setText((f"Get ready: eyes-open recording begins in {spot_buffer:g} seconds. " if spot_buffer > 0 else "")
                               + ("Virtual Demo Mat: synthetic marching frames.  " if self.demo_mat_enabled else "")
                               + "March in place naturally for the indicated duration.")
        self.stack.setCurrentWidget(self.live_view)
        self._set_state("Recording", "danger")
        self._durations = self.SPOT_DURATIONS
        self._phase = "buffer" if spot_buffer > 0 else "eyes_open"
        self._phase_start = time.monotonic()
        self._phase_timer.start()
        self._launching = True
        self._last_name = sp["name"]
        try:
            result = posturography_module.run_posturography(
                subject_name=sp["name"], subject_weight=sp["weight"], subject_height=sp["height"], parent_frame=host,
                serial_port=self._acquisition_source(), on_status=lambda msg: self._status(msg),
                on_complete=None,
                on_abort=lambda: workers.on_ui(self._discard_spot_session, "Spot Marching discarded - nothing was saved."),
                on_hardware_error=lambda reason=None: workers.on_ui(self._spot_hardware_disconnected, reason),
                SAVE_DIR=self.base_directory, analysis_dir_name="Spot_Marching_Analysis",
                phase_durations=self.SPOT_DURATIONS, session_dir=sp["dir"], mode="spot_marching",
                defer_processing=True, on_recorded=lambda h: workers.on_ui(self._spot_recorded, h),
                write_session_info=False, adc_threshold=sp["adc_threshold"],
                start_buffer_seconds=float(app_settings.get("spot_start_buffer", 5) or 0))
        except Exception as e:
            result = None
            self._last_status = f"Could not start Spot Marching: {e}"
        self._launching = False
        if result is None:
            self._discard_spot_files()
            self._launch_failed()
            return
        self._active_postural_run = result
        if sp.get("cam") is not None and result.get("phase_info"):
            sp["cam"].follow(result["phase_info"], SPOT_CLIPS)       # one clip: the marching recording
        host.focus_canvas()

    def _spot_recorded(self, handle):
        """Spot Marching recording finished: ask about the Postural test right away (no processing yet)."""
        sp = self._spot
        if sp is None:
            return
        self._phase_timer.stop()
        self._active_postural_run = None
        if sp.get("cam") is not None:
            sp["cam"].end_recording()
        sp["recordings"].append(("Spot Marching", handle))
        if self._host is not None:
            self._host.clear()
            self._host = None
        self.stack.setCurrentWidget(self.idle)
        self.idle.set(icon="check-circle", title="Spot Marching recorded",
                      text="It is saved after the last test.")
        self._set_state("Recorded", "success")
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Spot Marching recorded")
        box.setText("Spot Marching is recorded. Continue with the Postural test?")
        box.setInformativeText("Yes: the Postural test starts after a 3-second countdown and is saved in the same "
                               "session. No: the Spot Marching session is saved now.")
        yes = box.addButton("Yes, Postural test", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("No", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(yes)
        box.exec()
        if box.clickedButton() is yes:
            sp["stage"] = "countdown_postural"
            self._pending = ("Spot Postural", sp["name"], sp["weight"], sp["height"])
            self.stop_button.setEnabled(True)
            self._start_countdown("Starting Postural test")
            self._status("Postural test starts in 3 seconds…")
        else:
            self._finish_spot_session()

    def _postural_recorded(self, handle):
        sp = self._spot
        if sp is None:
            return
        self._phase_timer.stop()
        self._active_postural_run = None
        if sp.get("cam_postural") is not None:
            sp["cam_postural"].end_recording()
        sp["recordings"].append(("Postural", handle))
        if self._host is not None:
            self._host.clear()
            self._host = None
        self._finish_spot_session()

    def _finish_spot_session(self):
        """All tests are done: write each recording's video and recording_meta.json in the background.

        v38: nothing is processed - no frames, COP / MAX pictures or Spot Marching analysis. The raw
        continuous_*.csv files are on disk already; Data Processing makes the rest on request.
        """
        sp = self._spot
        if sp is None:
            return
        sp["stage"] = "saving"
        self.processing = True
        self._processing_jobs += 1
        self.running = False
        self._controls_running(False)
        self._set_background_status(f"Saving the Spot Marching videos · {os.path.basename(sp['dir'])}", busy=True)
        self.stop_button.setEnabled(False)
        self._pending = None
        self.phase_tracker.set_phase("processing")
        self.processing_view.title.setText("Saving the session")
        self.processing_view.detail.setText("Writing the videos – nothing is processed while collecting.")
        self.processing_view.progress.setVisible(True)
        self.processing_view.progress.setRange(0, 0)
        self.processing_view.count.setText("")
        recordings = list(sp["recordings"])
        folder = sp["dir"]
        baseline_threshold = sp.get("adc_threshold")
        run_id = self._mode_run_id
        self._set_busy(folder, "saving")
        cam, cam_postural = sp.pop("cam", None), sp.pop("cam_postural", None)
        postural_dir = sp["postural_dir"]
        if cam is not None:
            cam.end_recording()
        if cam_postural is not None:
            cam_postural.end_recording()

        def work():
            results = {"spot_ok": False, "postural": None, "errors": []}
            for title, handle in recordings:
                try:
                    ok = handle["process"](lambda msg: workers.on_ui(self._status, msg))
                except Exception as e:
                    ok = False
                    results["errors"].append(f"{title}: {e}")
                if title == "Spot Marching":
                    results["spot_ok"] = bool(ok)
                else:
                    results["postural"] = bool(ok)
            try:                                       # v38.3: the baseline of the analysis / report (Settings)
                import spot_marching_module as SM
                with RND.overrides(white=PR.background_setting("spot")):
                    used = SM.choose_baseline(folder, threshold=baseline_threshold)
                results["baseline"] = used
                workers.on_ui(self._status, "Baseline for the analysis and the report: " + (
                    f"middle frame of the Postural test, eyes open (frame {used['frame'] + 1} of {used['frames']})"
                    if used["source"] == "postural_mid" else "the static capture at the start"))
            except Exception as e:
                results["errors"].append(f"Baseline: {e}")
            return results

        def done(results):
            self._processing_jobs = max(0, self._processing_jobs - 1)
            self.processing = bool(self._processing_jobs or self._postural_processing_jobs)
            self._set_busy(folder, None)
            newer_test_active = self.running or self._mode_run_id != run_id
            self._set_background_status("Background saving complete" if not self.processing else f"{self._processing_jobs + self._postural_processing_jobs} job(s) still running", busy=bool(self.processing), value=100 if not self.processing else None)
            if not newer_test_active:
                self._reset_controls()
                self._session_dir = folder
                self._set_state("Saved", "success")
            if self._spot is sp:
                self._spot = None
            self.app.mark_sessions_dirty()
            for err in results["errors"]:
                self._status(err, "error")
            if not results["spot_ok"]:
                self._camera_discard(cam)
                self._camera_discard(cam_postural)
                self._show_error("Spot Marching was not saved completely",
                                 "\n".join(results["errors"]) or self._last_status or "Not enough data was recorded.")
                return
            # the camera clips go where the mat recordings are: the session, and its Postural folder
            self._camera_save(cam, folder)
            if results["postural"] and os.path.isdir(postural_dir):
                self._camera_save(cam_postural, postural_dir, announce=False)
            else:
                self._camera_discard(cam_postural)
            started, reason = self._process_after_test("spot_marching", folder)
            if not newer_test_active:
                self._show_saved("spot_marching", folder, "Spot Marching session saved"
                                 + (" (with the Postural test)" if results["postural"] else ""), processing=started)
            self._status(f"Spot Marching session saved: {folder}", "success")
            self.app.sync_cloud_session(folder)
            self._after_saved("Spot Marching session saved", folder, started, reason, show=not newer_test_active,
                              hint="Process it in Data Processing to see the analysis.")

        def failed(err):
            done({"spot_ok": False, "postural": None, "errors": [str(err)]})

        self._session_dir = folder
        workers.run_task(work, on_done=done, on_error=failed, owner=self)

    def _discard_spot_files(self):
        sp = self._spot
        if sp:
            self._camera_discard(sp.pop("cam", None))
            self._camera_discard(sp.pop("cam_postural", None))
        if sp and sp.get("dir"):
            self._set_busy(sp["dir"], None)
        if sp and sp.get("dir") and os.path.isdir(sp["dir"]):
            import shutil
            shutil.rmtree(sp["dir"], ignore_errors=True)
            parent = os.path.dirname(sp["dir"])                 # Spot_Marching_Analysis
            for folder in (parent, os.path.dirname(parent)):    # ... and the patient folder, if now empty
                try:
                    if os.path.isdir(folder) and not os.listdir(folder):
                        os.rmdir(folder)
                except OSError:
                    break
        self._spot = None

    def _discard_spot_session(self, message):
        self._phase_timer.stop()
        self._discard_spot_files()
        self._reset_controls()
        if self._host is not None:
            self._host.clear()
            self._host = None
        self.stack.setCurrentWidget(self.idle)
        self._set_state("Idle", "neutral")
        self._status(message, "idle")
        self.app.mark_sessions_dirty()

    def _spot_hardware_disconnected(self, reason=None):
        self._phase_timer.stop()
        message = reason or "Arduino / pressure mat disconnected during the test. The test was stopped and no data was saved."
        self._discard_spot_files()
        self._reset_controls()
        if self._host is not None:
            self._host.clear()
            self._host = None
        self.stack.setCurrentWidget(self.idle)
        self._set_state("Idle", "neutral")
        self._status("Arduino / pressure mat disconnected - Spot Marching session discarded.", "warning")
        self._show_hardware_disconnect_warning(message)
        self.app.mark_sessions_dirty()

    def _spot_postural_discarded(self):
        """Stop -> Discard during the chained Postural test: keep and process the Spot Marching part."""
        self._phase_timer.stop()
        self._active_postural_run = None
        if self._host is not None:
            self._host.clear()
            self._host = None
        sp = self._spot
        if sp is not None:
            import shutil
            self._camera_discard(sp.pop("cam_postural", None))
            shutil.rmtree(sp["postural_dir"], ignore_errors=True)
        self._status("Postural recording discarded - saving the Spot Marching recording.")
        self._finish_spot_session()

    # ========================================================
    # POSTURAL
    # ========================================================

    def _launch_postural(self, name, weight, height, session_dir=None, chained=False):
        self._configure_background_for("postural")
        import posturography_module

        self._status(f"Running posturography test for {name}...")
        host = self._new_host()
        self._live_name = "Postural" if not chained else "Postural (after Spot Matching)"
        self.phase_tracker.setVisible(True)
        self.phase_tracker.set_test("Postural" if not chained else "Postural (after Spot Marching)", "Pause",
                                    preview=True)
        start_buffer = float(app_settings.get("postural_start_buffer", 10) or 0)
        self.phase_tracker.set_phase("preview")        # v38.3: live mat first, Start Postural begins the buffer
        self.live_hint.setText("Live mat: check that the subject stands correctly, then press Start Postural. "
                               + (f"A {start_buffer:g} s get-ready buffer follows (shown live, not recorded). "
                                  if start_buffer > 0 else ""))
        self.stack.setCurrentWidget(self.live_view)
        self._set_state("Live", "success")
        self._durations = _phase_durations()
        if chained:
            chained_duration = float(app_settings.get("spot_postural_duration") or 20)
            self._durations = (chained_duration, float(app_settings.get("postural_phase_pause") or 0), chained_duration)
        self._phase = "preview"
        self._phase_start = time.monotonic()
        self._phase_timer.start()
        if chained and self._spot is not None:
            self._spot["stage"] = "postural"

        self._launching = True
        self._last_name = name
        kwargs = dict(
            subject_name=name,
            subject_weight=weight,
            subject_height=height,
            parent_frame=host,
            serial_port=self._acquisition_source(),
            on_status=lambda msg: self._status(msg),
            on_complete=self._postural_on_complete,
            on_abort=lambda: workers.on_ui(self._postural_aborted),
            on_hardware_error=lambda reason=None: workers.on_ui(self._postural_hardware_disconnected, reason),
            test_completed_callback=lambda: workers.on_ui(self._postural_test_completed),
            SAVE_DIR=self.base_directory,
            session_dir=session_dir,
            demographics=self._demographics(),
            mode="postural",
            phase_durations=self._durations,
            start_buffer_seconds=float(app_settings.get("postural_start_buffer", 10) or 0),
            wait_for_start=True,                      # v38.3: live preview until Start Postural is pressed
        )
        if chained:
            if self._spot is not None:
                kwargs["adc_threshold"] = self._spot.get("adc_threshold")
            kwargs.update(on_complete=None,
                          on_abort=lambda: workers.on_ui(self._spot_postural_discarded),
                          on_hardware_error=lambda reason=None: workers.on_ui(self._spot_hardware_disconnected, reason),
                          test_completed_callback=None,
                          defer_processing=True,
                          on_recorded=lambda h: workers.on_ui(self._postural_recorded, h))
        try:
            result = posturography_module.run_posturography(**kwargs)
        except Exception as e:
            result = None
            self._last_status = f"Could not start the posturography test: {e}"
        self._launching = False

        if result is None:
            if chained and self._spot is not None:
                self._status(self._last_status or "The Postural test could not be started.", "error")
                self._finish_spot_session()
                return
            self._launch_failed()
            return

        self._active_postural_run = result
        self.start_postural_btn.setVisible(True)      # v38.3: the live mat is shown; the test starts on this button
        self._session_dir = result.get("files_folder")
        if self._session_dir:
            self._postural_run_ids[os.path.abspath(self._session_dir)] = self._mode_run_id
            if not chained:
                self._set_busy(self._session_dir, "recording")
        # cameras: one clip per recorded phase, on the clock of the mat frames (nothing in the preview / buffer)
        cam = self._camera_start("Postural")
        if cam is not None and result.get("phase_info"):
            cam.follow(result["phase_info"], POSTURAL_CLIPS)
        if chained and self._spot is not None:
            self._spot["cam_postural"] = cam
        else:
            self._cam_active = cam
            if cam is not None and self._session_dir:
                self._cam_by_dir[_norm(self._session_dir)] = cam
        host.focus_canvas()

    def _begin_postural(self):
        """v38.3 Start Postural: the subject stands correctly - the get-ready buffer (live mat, nothing recorded) and
        then the eyes-open recording begin. The same for a standalone Postural test and the one after Spot Marching."""
        active = self._active_postural_run
        if active is None or self._phase != "preview" or not active.get("begin") or not active["begin"]():
            return
        buffer = float(app_settings.get("postural_start_buffer", 10) or 0)
        self.start_postural_btn.setVisible(False)
        self._phase = "buffer" if buffer > 0 else "eyes_open"
        self._phase_start = time.monotonic()
        self.phase_tracker.set_phase(self._phase)
        self._set_state("Recording", "danger")
        self.live_hint.setText((f"Get ready: the live mat is shown for {buffer:g} s (not recorded), then the eyes-open "
                                "recording begins. " if buffer > 0 else "Eyes-open recording has started. ")
                               + "S / Space saves a manual snapshot during the test. Stop ends the test early.")
        self._status(f"Position confirmed - {buffer:g} s get-ready buffer, then the recording." if buffer > 0 else
                     "Position confirmed - the recording has started.")
        if self._host is not None:
            self._host.focus_canvas()

    # ---- v38.3: height in cm or in feet + inches (session files always store cm)
    def _height_unit_changed(self, unit):
        self._clear_error(self.height_edit)
        if unit == "ft":
            cm = S.parse_number(self.height_edit.text())
            if cm:
                feet, inches = S.cm_to_ft_in(cm)
                self.height_ft.setText(str(feet))
                self.height_in.setText(f"{inches:g}")
            self.height_stack.setCurrentIndex(1)
        else:
            cm = S.ft_in_to_cm(S.parse_number(self.height_ft.text()), S.parse_number(self.height_in.text()))
            if cm:
                self.height_edit.setText(f"{cm:g}")
            self.height_stack.setCurrentIndex(0)

    def set_height_unit(self, unit):
        """Settings -> Defaults -> Height unit changed: the subject form follows (not while a test runs)."""
        if unit in ("cm", "ft") and not self.running and unit != self.height_unit.value():
            self.height_unit.set_value(unit)
            self._height_unit_changed(unit)

    def _height_cm(self):
        """(height in cm or None, the edit to mark when it is not a height)."""
        if self.height_unit.value() == "ft":
            ft_text, in_text = self.height_ft.text().strip(), self.height_in.text().strip()
            feet, inches = S.parse_number(ft_text), S.parse_number(in_text)
            if (ft_text and feet is None) or (in_text and inches is None) or (inches or 0) >= 12:
                return None, self.height_in if feet is not None or not ft_text else self.height_ft
            return S.ft_in_to_cm(feet, inches), self.height_ft
        value = S.parse_number(self.height_edit.text())
        return (value if value else None), self.height_edit

    # ---- v38.3 Settings -> General -> Outputs
    def _update_outputs(self):
        """Keep <data folder>/All_Patients_Details.csv up to date after a test (background)."""
        if not app_settings.get("output_patients_csv", True):
            return
        from core import outputs
        workers.run_task(outputs.write_patients_csv, self.base_directory, owner=self,
                         on_error=lambda e: self.app.set_status(f"All_Patients_Details.csv was not updated: {e}",
                                                                "warning"))

    def _launch_failed(self):
        self._phase_timer.stop()
        self._camera_discard(self._cam_active)
        self._cam_active = None
        if self._host is not None:
            self._host.clear()
            self._host = None
        self._reset_controls()
        msg = self._last_status or "The test could not be started."
        self._show_error("Could not start the test",
                         f"{msg}\n\nCheck that the mat is plugged in and that the serial port "
                         f"({self._acquisition_source()}) is correct in Settings.")
        self.app.set_status(msg, "error")

    def _postural_on_complete(self, directory=None):
        if self._launching:        # serial port failed inside run_posturography
            return
        workers.on_ui(self._postural_finished, directory)

    def _drop_postural_camera(self):
        """The Postural test that is being recorded ends without data: delete what its cameras recorded."""
        cam, self._cam_active = self._cam_active, None
        self._camera_discard(cam)
        for key in [k for k, v in self._cam_by_dir.items() if v is cam]:
            self._cam_by_dir.pop(key, None)

    def _postural_aborted(self):
        self._phase_timer.stop()
        self._drop_postural_camera()
        if self._session_dir and _norm(self._session_dir) in self._busy_dirs:
            self._set_busy(self._session_dir, None)
        self._reset_controls()
        if self._host is not None:
            self._host.clear()
            self._host = None
        self.stack.setCurrentWidget(self.idle)
        self._set_state("Idle", "neutral")
        self._status("Test stopped - data discarded, nothing was saved.", "idle")

    def _postural_hardware_disconnected(self, reason=None):
        self._phase_timer.stop()
        self._drop_postural_camera()
        if self._session_dir and _norm(self._session_dir) in self._busy_dirs:
            self._set_busy(self._session_dir, None)
        self._reset_controls()
        if self._host is not None:
            self._host.clear()
            self._host = None
        self.stack.setCurrentWidget(self.idle)
        self._set_state("Idle", "neutral")
        message = reason or "Arduino / pressure mat disconnected during the test. The test was stopped and no data was saved."
        self._status("Arduino / pressure mat disconnected - test discarded.", "warning")
        self._show_hardware_disconnect_warning(message)

    def _postural_test_completed(self):
        # Acquisition has ended; allow the next test while the video is written
        # by posturography_module's background worker (v38: nothing is processed).
        if self._cam_active is not None:               # its clips are moved into the session by _postural_finished
            self._cam_active.end_recording()
            self._cam_active = None
        self._enter_processing("The video is being written in the background. You can start another test.")
        self.processing_view.title.setText("Saving the recording")
        self._postural_processing_pending = True
        self._postural_processing_jobs += 1
        self.running = False
        self._controls_running(False)
        self._set_background_status("Saving the Postural video in the background", busy=True)
        self.stop_button.setEnabled(False)
        self._status("Postural recording finished. The video is saved in the background.", "running")

    def _enter_processing(self, text):
        self.processing = True
        self.stop_button.setEnabled(False)
        self._phase_timer.stop()
        self.phase_tracker.set_phase("processing")
        self.processing_view.title.setText("Processing the recording")
        self.processing_view.detail.setText(text)
        self.processing_view.progress.setVisible(True)
        self.processing_view.progress.setRange(0, 0)
        self.processing_view.count.setText("")
        self.stack.setCurrentWidget(self.processing_view)
        self._set_state("Processing", "warning")
        self._publish_live("")
        if self._host is not None:
            self._host.clear()
            self._host = None
        self._proc_timer.start()

    def _postural_finished(self, directory):
        self._postural_processing_jobs = max(0, self._postural_processing_jobs - 1)
        self._postural_processing_pending = bool(self._postural_processing_jobs)
        self.processing = bool(self._processing_jobs or self._postural_processing_jobs)
        self._set_background_status("Background processing complete" if not self.processing else f"{self._processing_jobs + self._postural_processing_jobs} job(s) still running", busy=bool(self.processing), value=100 if not self.processing else None)
        self._proc_timer.stop()
        self._session_dir = directory
        if directory:
            self._set_busy(directory, None)
        newer_test_active = self.running or self._postural_run_ids.get(os.path.abspath(directory or ""), self._mode_run_id) != self._mode_run_id
        self.app.mark_sessions_dirty()
        saved = bool(directory and os.path.isdir(directory))
        cam = self._cam_by_dir.pop(_norm(directory), None) if directory else None
        if cam is self._cam_active:                    # Stop -> Save: the test ended here, not by itself
            self._cam_active = None
        if saved:
            self._camera_save(cam, directory)
            self.app.sync_cloud_session(directory)          # 1.1: Postural sessions are uploaded too
        else:
            self._camera_discard(cam)
        started, reason = self._process_after_test("postural", directory) if saved else (False, "")
        if not newer_test_active:
            self._reset_controls()
            self.app.set_status("Postural test saved.", "success")
            if saved:
                self._show_saved("postural", directory, "Postural test saved", processing=started)
        self._status(f"Postural test saved: {directory}", "success")
        if directory:
            self._after_saved("Postural test saved", directory, started, reason, show=not newer_test_active,
                              hint="Process it in Data Processing to see the results.")
        else:
            self.app.toast("Postural test saved", "success", detail="Process it in Data Processing to see the results.")

    def _open_last_session(self):
        """v38: a new session is not processed yet, so it opens in Data Processing."""
        if self._session_dir:
            self.app.show_processing(self._session_dir)

    # ========================================================
    # PHASE / PROCESSING PROGRESS
    # ========================================================

    def _track_phase(self, msg):
        lower = msg.lower()
        if not self._active_postural_run and not self._launching:
            if self.processing:
                first = msg.splitlines()[0]
                self.processing_view.detail.setText(first)
                self.app.set_background_status("Processing · " + first)
            return
        if lower.startswith("phase 1 complete"):
            self._phase, self._phase_start = "pause", time.monotonic()
            self.phase_tracker.set_phase("pause")
            self._set_state("Pause", "warning")
        elif lower.startswith("phase 2 started"):
            self._phase, self._phase_start = "eyes_closed", time.monotonic()
            self.phase_tracker.set_phase("eyes_closed")
            self._set_state("Recording", "danger")
        elif lower.startswith("test completely finished"):
            self._phase = "processing"
        if self.processing:
            self.processing_view.detail.setText(msg.splitlines()[0])

    def _phase_tick(self):
        if self._phase == "preview":                  # v38.3: live mat, waiting for Start Postural
            self.phase_tracker.set_progress(0.0, None)
            self._publish_live(f"{self._live_name or 'Postural'} · live mat · check the position, then press "
                               "Start Postural", "success")
            return
        if self._phase_start is None or self._phase not in ("buffer", "eyes_open", "pause", "eyes_closed"):
            return
        p1, pz, p2 = getattr(self, "_durations", None) or _phase_durations()
        spot_recording = bool(self._spot is not None and self._spot.get("stage") == "spot")
        name = self._live_name or ("Spot Matching" if spot_recording else "Postural")
        if self._phase == "buffer":
            buffer = float(app_settings.get("spot_start_buffer" if spot_recording else "postural_start_buffer", 10) or 0)
            elapsed = time.monotonic() - self._phase_start
            if elapsed >= buffer:
                self._phase = "eyes_open"
                self._phase_start = time.monotonic()
                self.phase_tracker.set_phase("eyes_open")
                self.live_hint.setText("Eyes-open recording has started. Follow the on-screen instructions."
                                       if not spot_recording else "Spot Matching recording has started. March in place naturally.")
                return
            self.phase_tracker.set_progress(elapsed / buffer if buffer else 1.0, max(0.0, buffer - elapsed))
            self._publish_live(f"{name} · get ready · recording starts in {self._seconds_left(buffer, elapsed)} s", "warning")
            return
        duration = {"eyes_open": p1, "pause": pz, "eyes_closed": p2}[self._phase]
        elapsed = time.monotonic() - self._phase_start
        self.phase_tracker.set_progress(elapsed / duration if duration else 1.0, max(0.0, duration - elapsed))
        left = self._seconds_left(duration, elapsed)
        if spot_recording:
            text, kind = f"{name} started · {left} s remaining", "danger"
        elif self._phase == "eyes_open":
            text, kind = f"{name} started · Eyes open · {left} s remaining", "danger"
        elif self._phase == "pause":
            text, kind = f"{name} · Pause · {left} s remaining", "warning"
        else:
            text, kind = f"{name} · Eyes closed · {left} s remaining", "danger"
        self._publish_live(text, kind)

    def _processing_tick(self):
        """Estimate COP/MAX progress by counting the frames written so far."""
        folder = self._session_dir
        if not folder or not os.path.isdir(folder):
            return
        total = done = 0
        for eye in ("open", "closed"):
            frames = S.find_postural_subfolder(folder, "frames", eye)
            cop = S.find_postural_subfolder(folder, "cop", eye)
            total += len(S.list_images(frames))
            done += len(S.list_images(cop))
        bar = self.processing_view.progress
        if total > 0 and done > 0 and done < total:
            bar.setRange(0, total)
            bar.setValue(min(done, total))
            self.processing_view.count.setText(f"COP / MAX frames  {done} / {total}")
