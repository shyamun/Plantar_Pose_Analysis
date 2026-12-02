"""
ui/settings_dialog.py

All preferences in one place. Nothing changes until Save is pressed;
Cancel / Esc discards the edits.

    Appearance    theme, accent colour, graph background
    Units         kPa / g/cm2
    Pressure mat  serial port (+ Scan), Demo Mat, ADC threshold
    Folders       data folder, reports folder
    PDF reports   specification window on/off, open PDF when ready
    Data Processing (v38)  save processed data permanently, storage of the data folder,
                  delete the processed data of every session
    v38.3         General -> Outputs (All_Patients_Details.csv); Spot Matching -> stance / swing threshold and the
                  baseline image (static capture or the Postural middle frame); Defaults -> height unit
    v38.2         General -> After a test: "Process each test right after it is saved";
                  Data Processing: a batch / a delete shows "Processing session 3 of 12" /
                  "Deleting processed data – session 3 of 12" with ONE progress bar for all of it
    v38.10        Data Processing -> "Delete 1st 5 seconds": the first 5 s of the eyes-open Postural video of every
                  session without processed data, once per video (mark CSV) - progress bar + stats (core/eyes_open_cut.py)
"""

import os
import json

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (
    QDoubleSpinBox, QSpinBox, QProgressBar,
    QAbstractButton, QButtonGroup, QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout,
    QLineEdit, QMessageBox, QScrollArea, QVBoxLayout, QWidget, QTabWidget, QFormLayout, QListWidget, QColorDialog,
    QGridLayout, QTableWidget, QTableWidgetItem, QAbstractItemView,
)

import app_settings
from ui import theme
from ui.widgets import Card, SegmentedControl, ToggleSwitch, WheelGuard, button, label


class ThemeSwatch(QAbstractButton):
    def __init__(self, key, parent=None):
        super().__init__(parent)
        self.key = key
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(QSize(104, 88))
        self.setToolTip(theme.THEMES[key].name)

    def paintEvent(self, e):
        t = theme.THEMES[self.key]
        m = theme.manager()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(3, 3, self.width() - 6, 58)
        p.setPen(QPen(QColor(m.accent if self.isChecked() else m.t.border2), 2.2 if self.isChecked() else 1))
        p.setBrush(QColor(t.bg))
        p.drawRoundedRect(r, 9, 9)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(t.sidebar))
        p.drawRoundedRect(QRectF(r.left() + 5, r.top() + 5, 20, r.height() - 10), 4, 4)
        p.setBrush(QColor(t.card))
        p.drawRoundedRect(QRectF(r.left() + 30, r.top() + 5, r.width() - 36, 22), 4, 4)
        p.drawRoundedRect(QRectF(r.left() + 30, r.top() + 31, r.width() - 36, 17), 4, 4)
        p.setBrush(QColor(m.accent))
        p.drawRoundedRect(QRectF(r.left() + 35, r.top() + 11, 26, 6), 3, 3)
        p.setBrush(QColor(t.text2))
        p.drawRoundedRect(QRectF(r.left() + 35, r.top() + 36, 36, 4), 2, 2)
        p.setPen(QColor(m.t.text if self.isChecked() else m.t.text2))
        f = p.font()
        if self.isChecked():
            f.setWeight(f.Weight.DemiBold)
        p.setFont(f)
        p.drawText(QRectF(0, 64, self.width(), 22), Qt.AlignmentFlag.AlignCenter,
                   f"{t.name}  ·  {'dark' if t.dark else 'light'}")
        p.end()


class AccentChip(QAbstractButton):
    def __init__(self, name, parent=None):
        super().__init__(parent)
        self.name = name
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(34, 34)
        self.setToolTip(name)

    def paintEvent(self, e):
        color = QColor(theme.ACCENTS[self.name][0])
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.isChecked():
            p.setPen(QPen(color, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(QRectF(2, 2, 30, 30))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawEllipse(QRectF(7, 7, 20, 20))
        if self.isChecked():
            pen = QPen(QColor(theme.on_color(self.name and theme.ACCENTS[self.name][0])), 2.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawPolyline([QRectF(12, 17, 0, 0).topLeft(), QRectF(15.5, 20.5, 0, 0).topLeft(),
                            QRectF(22, 13.5, 0, 0).topLeft()])
        p.end()


class SettingsDialog(QDialog):

    def __init__(self, app):
        super().__init__(app)
        self.app = app
        cur = app.settings
        self.setWindowTitle("Settings")
        self.setModal(True)
        self.resize(720, 760)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        outer.addWidget(scroll, 1)
        body = QWidget()
        body.setObjectName("Transparent")
        scroll.setWidget(body)
        bl = QVBoxLayout(body)
        bl.setContentsMargins(24, 22, 24, 18)
        bl.setSpacing(14)

        head = QVBoxLayout()
        head.setSpacing(2)
        head.addWidget(label("Settings", "h1"))
        head.addWidget(label("Changes apply when you press Save.", "secondary"))
        bl.addLayout(head)
        tabs = QTabWidget()
        bl.addWidget(tabs, 1)
        self.tab_layouts = {}
        for tab_name in ("General", "Cameras & Pose", "Static & Postural", "Spot Matching", "Dynamic", "Data Processing",
                         "Report", "Defaults", "Predictor", "Cloud Storage"):
            page = QWidget()
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(10, 12, 10, 12)
            page_layout.setSpacing(12)
            tabs.addTab(page, tab_name)
            self.tab_layouts[tab_name] = page_layout
        general = self.tab_layouts["General"]
        self._build_camera_tab(self.tab_layouts["Cameras & Pose"], cur)
        staticpost = self.tab_layouts["Static & Postural"]
        spotlayout = self.tab_layouts["Spot Matching"]
        dynamiclayout = self.tab_layouts["Dynamic"]
        defaults_layout = self.tab_layouts["Defaults"]
        self._build_predictor_tab(self.tab_layouts["Predictor"], cur)
        self._build_cloud_storage_tab(self.tab_layouts["Cloud Storage"], cur)

        # ---------------- appearance ----------------
        appearance = Card("Appearance", icon="palette", padding=16, spacing=10)
        appearance.add(label("Theme", "secondary"))
        trow = QHBoxLayout()
        trow.setSpacing(8)
        self.theme_group = QButtonGroup(self)
        current_theme = theme.normalize_theme_key(cur.get("theme"))
        self.theme_swatches = {}
        for key in theme.THEMES:
            sw = ThemeSwatch(key)
            sw.setChecked(key == current_theme)
            self.theme_group.addButton(sw)
            self.theme_swatches[key] = sw
            trow.addWidget(sw)
        trow.addStretch(1)
        appearance.add_layout(trow)

        appearance.add(label("Accent colour  (buttons, highlights and plotted lines)", "secondary"))
        arow = QHBoxLayout()
        arow.setSpacing(2)
        self.accent_group = QButtonGroup(self)
        self.accent_chips = {}
        for name in theme.ACCENTS:
            chip = AccentChip(name)
            chip.setChecked(name == cur.get("accent"))
            chip.toggled.connect(lambda _on: [s.update() for s in self.theme_swatches.values()])
            self.accent_group.addButton(chip)
            self.accent_chips[name] = chip
            arow.addWidget(chip)
        arow.addStretch(1)
        appearance.add_layout(arow)

        grow = QHBoxLayout()
        grow.addWidget(label("Graph background", "secondary"))
        grow.addStretch(1)
        self.graph_bg = SegmentedControl([("white", "White"), ("theme", "Follow theme")],
                                         "white" if cur.get("plots_white", True) else "theme")
        grow.addWidget(self.graph_bg)
        appearance.add_layout(grow)
        general.addWidget(appearance)

        # ---------------- units ----------------
        units = Card("Units", icon="gauge", padding=16, spacing=8)
        urow = QHBoxLayout()
        urow.addWidget(label("Pressure", "secondary"))
        urow.addStretch(1)
        self.unit = SegmentedControl([(u, app_settings.pressure_unit_label(u)) for u in app_settings.PRESSURE_UNITS],
                                     cur.get("pressure_unit", "N/m2"))
        urow.addWidget(self.unit)
        units.add_layout(urow)
        units.add(label("Used by the pressure plots, Static Info tables, hover read-outs and reports.", "caption"))
        general.addWidget(units)
        length_row = QHBoxLayout()
        length_row.addWidget(label("Length", "secondary")); length_row.addStretch(1)
        self.length_unit = SegmentedControl([("cm", "Centimetres"), ("in", "Inches")], cur.get("length_unit", "cm"))
        length_row.addWidget(self.length_unit); units.add_layout(length_row)

        # ---------------- hardware ----------------
        hw = Card("Pressure mat", icon="usb", padding=16, spacing=8)
        prow = QHBoxLayout()
        prow.setSpacing(8)
        prow.addWidget(label("Serial port", "secondary"))
        self.port = QComboBox()
        self.port.setEditable(True)
        self.port.setMinimumWidth(260)
        saved_port = str(cur.get("serial_port", "COM6"))
        # Older builds stored DEMO in serial_port. Migrate that state to the
        # new explicit toggle while keeping a real/default COM port in the list.
        legacy_demo = saved_port.strip().upper() == "DEMO"
        if legacy_demo:
            saved_port = "COM6"
        self.port.setCurrentText(saved_port)
        self.port.currentIndexChanged.connect(self._port_changed)
        prow.addWidget(self.port, 1)
        scan = button("  Scan", icon="refresh", icon_size=14)
        scan.clicked.connect(self._scan_ports)
        prow.addWidget(scan)
        hw.add_layout(prow)
        self.port_hint = label("", "caption", wrap=True)
        hw.add(self.port_hint)

        demo_row = QHBoxLayout()
        demo_row.addWidget(label("Use Demo Mat", "secondary"))
        demo_row.addStretch(1)
        self.demo_mat = ToggleSwitch("Enabled", bool(cur.get("demo_mat_enabled", False) or legacy_demo))
        demo_row.addWidget(self.demo_mat)
        hw.add_layout(demo_row)
        hw.add(label("Demo Mat is a virtual pressure mat built into the application. When enabled, the selected COM port is ignored and synthetic 16×16 sensor frames are collected through the normal acquisition pipeline. During Spot Marching it simulates alternating left/right steps; Postural mode simulates standing still.", "caption", wrap=True))

        general.addWidget(hw)

        # ---------------- Plantar Pose Analysis: live view while no test runs ----------------
        live = Card("Live view", icon="eye", padding=16, spacing=6)
        self.live_mat = ToggleSwitch("Mat live data - show the pressure mat even when no test is running",
                                     bool(cur.get("live_mat_idle", True)))
        live.add(self.live_mat)
        live.add(label("On: the Data Collection page shows the live pressure heatmap from the moment the app opens "
                       "(\"Pressure mat not connected\" when it is unplugged - it reconnects by itself). The COM port "
                       "then stays open: close this app, or switch this off, before uploading to the Arduino or "
                       "using the port in another program. Off: the heatmap appears only while a test runs, as in "
                       "Plantar Analysis.", "caption", wrap=True))
        self.live_camera = ToggleSwitch("Camera live data - show the front and side cameras even when no test is "
                                        "running", bool(cur.get("live_camera_idle", True)))
        live.add(self.live_camera)
        live.add(label("On: the camera panels are live from the start (\"Camera not connected\" when a camera is "
                       "missing). Off: the cameras switch on with a test and off after it. Either way a test records "
                       "them - Cameras & Pose chooses the cameras.", "caption", wrap=True))
        general.addWidget(live)

        # ---------------- v38.2: processing after a test ----------------
        after = Card("After a test", icon="layers", padding=16, spacing=6)
        self.process_after = ToggleSwitch("Process each test right after it is saved",
                                          bool(cur.get("process_after_test", False)))
        after.add(self.process_after)
        after.add(label("On: when a Static, Postural or Spot Marching test has been saved, it is processed straight "
                        "away (frames, COP / MAX pictures and the analysis) and opens in Data Processing, which shows "
                        "the progress and then the results. Its processed data is kept, whatever Data Processing → "
                        "Save processed data permanently says – a Spot Marching session with its Postural test then "
                        "takes 200–400 MB instead of a few MB.", "caption", wrap=True))
        after.add(label("Off: a test saves only the session details, the raw recording, the video and the static "
                        "image – process it later in Data Processing. Dynamic tests are analysed when they are saved "
                        "either way.", "caption", wrap=True))
        general.addWidget(after)

        # ---------------- spot marching ----------------
        spot = Card("Spot Matching", icon="activity", padding=16, spacing=8)
        srow = QHBoxLayout()
        srow.addWidget(label("Angle area threshold", "secondary"))
        srow.addStretch(1)
        self.spot_ratio = QDoubleSpinBox()
        self.spot_ratio.setRange(50.0, 100.0)
        self.spot_ratio.setSingleStep(1.0)
        self.spot_ratio.setDecimals(0)
        self.spot_ratio.setSuffix(" % of baseline")
        self.spot_ratio.setValue(round(float(cur.get("spot_valid_ratio", 0.85)) * 100.0))
        self.spot_ratio.setFixedWidth(170)
        srow.addWidget(self.spot_ratio)
        spot.add_layout(srow)
        spot.add(label("A foot's progression angle is calculated in a frame only when that foot's contact area "
                       "is at least this share of its own static-baseline area (left and right independently). "
                       "Applies to new sessions; an older session can be re-analysed from its Angle Data tab.",
                       "caption", wrap=True))
        # v38.3: stance / swing threshold - its own percentage of the baseline area (the angle rule stays at 85 %)
        strow = QHBoxLayout()
        strow.addWidget(label("Stance / swing threshold", "secondary"))
        strow.addStretch(1)
        self.spot_stance = QDoubleSpinBox()
        self.spot_stance.setRange(1.0, 50.0)
        self.spot_stance.setSingleStep(1.0)
        self.spot_stance.setDecimals(0)
        self.spot_stance.setSuffix(" % of baseline")
        self.spot_stance.setValue(round(float(cur.get("spot_stance_ratio", 0.05)) * 100.0))
        self.spot_stance.setFixedWidth(170)
        strow.addWidget(self.spot_stance)
        spot.add_layout(strow)
        spot.add(label("A foot is in stance in a frame when its contact area is at least this share of its own baseline "
                       "area, and in swing below it. Used for the stance / swing durations (Angle Data, report). "
                       "Applies when a session is processed.", "caption", wrap=True))
        # v38.3: which picture is the baseline (analysis + first picture of the report)
        brow = QHBoxLayout()
        brow.addWidget(label("Baseline image", "secondary"))
        brow.addStretch(1)
        self.spot_baseline = SegmentedControl([("static", "Static capture"), ("postural_mid", "Postural middle frame")],
                                              cur.get("spot_baseline_source", "static"))
        brow.addWidget(self.spot_baseline)
        spot.add_layout(brow)
        spot.add(label("Static capture: the static image taken at the start of the test. Postural middle frame: the "
                       "middle frame of the eyes-open recording of the Postural test after Spot Marching. The baseline "
                       "is the reference of the 85 % and stance rules and the first picture of the report. Without a "
                       "Postural test the static capture is used. Applies to sessions recorded from now on.",
                       "caption", wrap=True))
        spotlayout.addWidget(spot)

        # ---------------- folders ----------------
        folders = Card("Folders", icon="folder", padding=16, spacing=8)
        folders.add(label("Data folder – new sessions are saved here, Data Retrieval reads from here.", "secondary"))
        drow = QHBoxLayout()
        self.data_dir = QLineEdit(cur.get("base_directory", ""))
        drow.addWidget(self.data_dir, 1)
        b1 = button("Browse…")
        b1.clicked.connect(lambda: self._browse(self.data_dir, "Choose data folder"))
        drow.addWidget(b1)
        folders.add_layout(drow)
        folders.add(label("Reports folder – where PDF reports are written.", "secondary"))
        rrow = QHBoxLayout()
        self.reports_dir = QLineEdit(cur.get("reports_directory", ""))
        self.reports_dir.setPlaceholderText("Automatic:  " + app_settings.reports_directory(dict(cur, reports_directory="")))
        rrow.addWidget(self.reports_dir, 1)
        b2 = button("Browse…")
        b2.clicked.connect(lambda: self._browse(self.reports_dir, "Choose reports folder"))
        rrow.addWidget(b2)
        folders.add_layout(rrow)
        folders.add(label("Leave empty to use a PDF_Reports folder next to the data folder.", "caption"))
        general.addWidget(folders)

        # ---------------- v38.3: outputs ----------------
        outputs = Card("Outputs", icon="file", padding=16, spacing=6)
        self.patients_csv = ToggleSwitch("Patients' details CSV", bool(cur.get("output_patients_csv", True)))
        outputs.add(self.patients_csv)
        outputs.add(label("All_Patients_Details.csv in the data folder above: one row per session with the patient's "
                          "name, age, gender, height, weight, BMI, shoe size, foot / joint condition, the test, its "
                          "date and folder. Updated after every test.", "caption", wrap=True))
        orow = QHBoxLayout()
        self.patients_csv_now = button("  Create it now", icon="file", size="sm", icon_size=13,
                                       tooltip="Write All_Patients_Details.csv for the data folder above now")
        self.patients_csv_now.clicked.connect(self._export_patients_now)
        orow.addWidget(self.patients_csv_now)
        orow.addStretch(1)
        outputs.add_layout(orow)
        general.addWidget(outputs)

        # ---------------- reports ----------------
        reports = Card("PDF reports", icon="printer", padding=16, spacing=6)
        self.spec_window = ToggleSwitch("Print report opens a specification window",
                                        bool(cur.get("report_window_enabled", True)))
        reports.add(self.spec_window)
        reports.add(label("On: choose which sections to include before creating the PDF.   "
                          "Off: create the standard complete report directly.", "caption", wrap=True))
        self.open_after = ToggleSwitch("Open the PDF when it's ready", bool(cur.get("open_pdf_after_create", True)))
        reports.add(self.open_after)
        general.addWidget(reports)

        # ---------------- saved images ----------------
        images = Card("Saved images", icon="image", padding=16, spacing=6)
        self.remove_bg = ToggleSwitch("Remove background", bool(cur.get("remove_background", False)))
        images.add(self.remove_bg)
        threshold_row = QHBoxLayout(); threshold_row.addWidget(label("Background threshold", "secondary")); threshold_row.addStretch(1)
        self.global_bg_threshold = QSpinBox(); self.global_bg_threshold.setRange(0, 255); self.global_bg_threshold.setValue(int(cur.get("remove_background_threshold", 50))); threshold_row.addWidget(self.global_bg_threshold); images.add_layout(threshold_row)
        images.add(label("Global switch overrides every test. If off, each test's own switch is checked.", "caption", wrap=True))
        images.add(label("On: low-intensity heatmap background pixels below the configured image threshold are shown white in newly saved images. This is a visual mask, but image-based analyses may be affected if the threshold hides low-pressure contact pixels. Existing files are not changed.", "caption", wrap=True))
        general.addWidget(images)

        # Per-test background controls, durations and plot styling.
        self.test_controls = {}
        def add_test_controls(layout, key, title, defaults, show_plot=True):
            card = Card(title, icon="sliders-horizontal", padding=16, spacing=8)
            enabled = ToggleSwitch("Remove background for this test", bool(cur.get(f"{key}_remove_background", False)))
            card.add(enabled)
            row = QHBoxLayout(); row.addWidget(label("Background threshold", "secondary")); row.addStretch(1)
            thr = QSpinBox(); thr.setRange(0,255); thr.setValue(int(cur.get(f"{key}_remove_background_threshold",50))); row.addWidget(thr); card.add_layout(row)
            if show_plot:
                row2 = QHBoxLayout(); row2.addWidget(label("COP / spot point colour", "secondary")); row2.addStretch(1)
                point = QLineEdit(str(cur.get(defaults[0], "#ff4b4b"))); point.setMaximumWidth(120); row2.addWidget(point)
                pick1 = button("Choose…", size="sm"); pick1.clicked.connect(lambda _=False, e=point: self._choose_color(e)); row2.addWidget(pick1); card.add_layout(row2)
                row3 = QHBoxLayout(); row3.addWidget(label("COP / spot line colour", "secondary")); row3.addStretch(1)
                line = QLineEdit(str(cur.get(defaults[1], "#00d4ff"))); line.setMaximumWidth(120); row3.addWidget(line)
                pick2 = button("Choose…", size="sm"); pick2.clicked.connect(lambda _=False, e=line: self._choose_color(e)); row3.addWidget(pick2); card.add_layout(row3)
            else:
                shared = self.test_controls["static"]
                point, line = shared[2], shared[3]
                defaults = shared[4]
                card.add(label("COP colours are shared with Static settings.", "caption", wrap=True))
            layout.addWidget(card)
            self.test_controls[key] = (enabled,thr,point,line,defaults)
        add_test_controls(staticpost,"static","Static settings",("cop_point_color","cop_line_color"))
        add_test_controls(staticpost,"postural","Postural settings",("cop_point_color","cop_line_color"), show_plot=False)
        prow = QHBoxLayout(); prow.addWidget(label("Eyes-open duration (s)","secondary")); self.post_open=QSpinBox(); self.post_open.setRange(1,600); self.post_open.setValue(int(cur.get("postural_phase_open",10))); prow.addWidget(self.post_open)
        prow.addWidget(label("Transition (s)","secondary")); self.post_pause=QSpinBox(); self.post_pause.setRange(0,60); self.post_pause.setValue(int(cur.get("postural_phase_pause",2))); prow.addWidget(self.post_pause)
        prow.addWidget(label("Eyes-closed duration (s)","secondary")); self.post_closed=QSpinBox(); self.post_closed.setRange(1,600); self.post_closed.setValue(int(cur.get("postural_phase_closed",10))); prow.addWidget(self.post_closed); staticpost.addLayout(prow)
        pbuffer = QHBoxLayout(); pbuffer.addWidget(label("Open-eyes start buffer (s)", "secondary")); pbuffer.addStretch(1)
        self.postural_start_buffer = QSpinBox(); self.postural_start_buffer.setRange(0,60); self.postural_start_buffer.setSuffix(" s"); self.postural_start_buffer.setValue(int(cur.get("postural_start_buffer", 10))); self.postural_start_buffer.setToolTip("After Start Postural the live mat is shown for this long (nothing is recorded), then the eyes-open recording begins. The same for the Postural test after Spot Marching.")
        pbuffer.addWidget(self.postural_start_buffer); staticpost.addLayout(pbuffer)
        add_test_controls(spotlayout,"spot","Spot Matching settings",("spot_point_color","spot_line_color"))
        srow=QHBoxLayout(); srow.addWidget(label("Spot Matching duration (s)","secondary")); self.spot_duration=QSpinBox(); self.spot_duration.setRange(1,600); self.spot_duration.setValue(int(cur.get("spot_duration",15))); srow.addWidget(self.spot_duration)
        srow.addWidget(label("Postural duration after Spot Matching (s)","secondary")); self.spot_postural_duration=QSpinBox(); self.spot_postural_duration.setRange(1,600); self.spot_postural_duration.setValue(int(cur.get("spot_postural_duration",20))); srow.addWidget(self.spot_postural_duration); spotlayout.addLayout(srow)
        sbuffer = QHBoxLayout(); sbuffer.addWidget(label("Open-eyes start buffer (s)", "secondary")); sbuffer.addStretch(1)
        self.spot_start_buffer = QSpinBox(); self.spot_start_buffer.setRange(0,60); self.spot_start_buffer.setSuffix(" s"); self.spot_start_buffer.setValue(int(cur.get("spot_start_buffer", 5))); self.spot_start_buffer.setToolTip("The live mat is shown for this long before Spot Matching starts recording (nothing of it is recorded).")
        sbuffer.addWidget(self.spot_start_buffer); spotlayout.addLayout(sbuffer)
        add_test_controls(dynamiclayout,"dynamic","Dynamic settings",("dynamic_point_color","dynamic_line_color"))
        drow=QHBoxLayout(); drow.addWidget(label("Mat width (cm)","secondary")); self.dynamic_width=QSpinBox(); self.dynamic_width.setRange(10,300); self.dynamic_width.setValue(int(cur.get("dynamic_mat_width_cm",45))); drow.addWidget(self.dynamic_width)
        drow.addWidget(label("Mat length (cm)","secondary")); self.dynamic_length=QSpinBox(); self.dynamic_length.setRange(30,600); self.dynamic_length.setValue(int(cur.get("dynamic_mat_length_cm",135))); drow.addWidget(self.dynamic_length); dynamiclayout.addLayout(drow)
        dynamiclayout.addWidget(label("Dynamic recording has no fixed duration: it runs until the walk reaches the far end of the mat (or until you press Stop).", "caption", wrap=True))
        addrow=QHBoxLayout(); addrow.addWidget(label("Gaussian sigma", "secondary")); self.gaussian_sigma=QDoubleSpinBox(); self.gaussian_sigma.setRange(0,10); self.gaussian_sigma.setSingleStep(0.1); self.gaussian_sigma.setValue(float(cur.get("gaussian_sigma",0.6))); addrow.addWidget(self.gaussian_sigma); addrow.addStretch(1); dynamiclayout.addLayout(addrow)
        # v37: the Demo Mat walker picks one value of every list at random for each Dynamic test
        demo_card = Card("Demo Mat walker (Dynamic)", icon="zap", padding=16, spacing=8)
        demo_card.add(label("Every Dynamic test on the Demo Mat picks one value of each list at random and walks "
                            "4 footprints with them. The picked values are saved with the session and shown next to "
                            "the measured ones (Data Retrieval → Dynamic → Info). Separate the values with commas.",
                            "caption", wrap=True))
        self.demo_lists = {}
        for key, text, unit in (("dynamic_demo_foot_angles", "Foot angle, each foot (+ toe-out)", "°"),
                                ("dynamic_demo_strides", "Left → left and right → right (stride)", "cm"),
                                ("dynamic_demo_step_widths", "Left ↔ right distance across (step width)", "cm"),
                                ("dynamic_demo_speeds", "Walking speed", "m/s"),
                                ("dynamic_demo_foot_lengths", "Foot length", "cm")):
            r = QHBoxLayout()
            r.addWidget(label(f"{text} ({unit})", "secondary"))
            r.addStretch(1)
            values = cur.get(key, app_settings.DEFAULTS.get(key)) or app_settings.DEFAULTS.get(key)
            edit = QLineEdit(", ".join(f"{float(v):g}" for v in values))
            edit.setMinimumWidth(240)
            r.addWidget(edit)
            demo_card.add_layout(r)
            self.demo_lists[key] = edit
        arch_row = QHBoxLayout()
        arch_row.addWidget(label("Foot index (arch)", "secondary"))
        arch_row.addStretch(1)
        chosen_arches = cur.get("dynamic_demo_arches") or app_settings.DEFAULTS["dynamic_demo_arches"]
        self.demo_arches = {}
        for arch in ("Flat foot", "Mid arch", "High arch"):
            t = ToggleSwitch(arch, arch in chosen_arches)
            arch_row.addWidget(t)
            self.demo_arches[arch] = t
        demo_card.add_layout(arch_row)
        demo_card.add(label("A combination that cannot be walked on the mat (the 4 footprints do not fit, or two "
                            "footprints would touch) is drawn again.", "caption", wrap=True))
        dynamiclayout.addWidget(demo_card)
        # Defaults tab: global processing defaults and editable condition list.
        dcard=Card("Processing defaults",icon="sliders-horizontal",padding=16,spacing=8)
        dr=QHBoxLayout(); dr.addWidget(label("ADC threshold", "secondary")); self.default_adc=QSpinBox(); self.default_adc.setRange(0,1023); self.default_adc.setValue(int(cur.get("adc_threshold",50))); dr.addWidget(self.default_adc)
        dr.addWidget(label("Background threshold", "secondary")); self.default_bg=QSpinBox(); self.default_bg.setRange(0,255); self.default_bg.setValue(int(cur.get("remove_background_threshold",50))); dr.addWidget(self.default_bg); dcard.add_layout(dr)
        self.default_bg.valueChanged.connect(self.global_bg_threshold.setValue)
        self.global_bg_threshold.valueChanged.connect(self.default_bg.setValue)
        # Defaults are mirrored with the test-specific controls so editing either tab changes the same saved value.
        dmat=QHBoxLayout(); dmat.addWidget(label("Dynamic mat width (cm)","secondary")); self.default_width=QSpinBox(); self.default_width.setRange(10,300); self.default_width.setValue(int(cur.get("dynamic_mat_width_cm",45))); dmat.addWidget(self.default_width)
        dmat.addWidget(label("Dynamic mat length (cm)","secondary")); self.default_length=QSpinBox(); self.default_length.setRange(30,600); self.default_length.setValue(int(cur.get("dynamic_mat_length_cm",135))); dmat.addWidget(self.default_length); dcard.add_layout(dmat)
        self.default_width.valueChanged.connect(self.dynamic_width.setValue); self.dynamic_width.valueChanged.connect(self.default_width.setValue)
        self.default_length.valueChanged.connect(self.dynamic_length.setValue); self.dynamic_length.valueChanged.connect(self.default_length.setValue)
        df=QHBoxLayout(); df.addWidget(label("Gaussian sigma","secondary")); self.default_sigma=QDoubleSpinBox(); self.default_sigma.setRange(0,10); self.default_sigma.setSingleStep(0.1); self.default_sigma.setValue(float(cur.get("gaussian_sigma",0.6))); df.addWidget(self.default_sigma); df.addStretch(1); dcard.add_layout(df)
        self.default_sigma.valueChanged.connect(self.gaussian_sigma.setValue); self.gaussian_sigma.valueChanged.connect(self.default_sigma.setValue)
        dtime=QHBoxLayout(); dtime.addWidget(label("Postural open (s)","secondary")); self.default_post_open=QSpinBox(); self.default_post_open.setRange(1,600); self.default_post_open.setValue(int(cur.get("postural_phase_open",10))); dtime.addWidget(self.default_post_open)
        dtime.addWidget(label("Postural pause (s)","secondary")); self.default_post_pause=QSpinBox(); self.default_post_pause.setRange(0,60); self.default_post_pause.setValue(int(cur.get("postural_phase_pause",2))); dtime.addWidget(self.default_post_pause)
        dtime.addWidget(label("Postural closed (s)","secondary")); self.default_post_closed=QSpinBox(); self.default_post_closed.setRange(1,600); self.default_post_closed.setValue(int(cur.get("postural_phase_closed",10))); dtime.addWidget(self.default_post_closed); dcard.add_layout(dtime)
        self.default_post_open.valueChanged.connect(self.post_open.setValue); self.post_open.valueChanged.connect(self.default_post_open.setValue)
        self.default_post_pause.valueChanged.connect(self.post_pause.setValue); self.post_pause.valueChanged.connect(self.default_post_pause.setValue)
        self.default_post_closed.valueChanged.connect(self.post_closed.setValue); self.post_closed.valueChanged.connect(self.default_post_closed.setValue)
        dbuffer=QHBoxLayout(); dbuffer.addWidget(label("Postural start buffer (s)","secondary")); self.default_postural_buffer=QSpinBox(); self.default_postural_buffer.setRange(0,60); self.default_postural_buffer.setSuffix(" s"); self.default_postural_buffer.setValue(int(cur.get("postural_start_buffer",5))); dbuffer.addWidget(self.default_postural_buffer)
        dbuffer.addWidget(label("Spot Matching start buffer (s)","secondary")); self.default_spot_buffer=QSpinBox(); self.default_spot_buffer.setRange(0,60); self.default_spot_buffer.setSuffix(" s"); self.default_spot_buffer.setValue(int(cur.get("spot_start_buffer",5))); dbuffer.addWidget(self.default_spot_buffer); dcard.add_layout(dbuffer)
        self.default_postural_buffer.valueChanged.connect(self.postural_start_buffer.setValue); self.postural_start_buffer.valueChanged.connect(self.default_postural_buffer.setValue)
        self.default_spot_buffer.valueChanged.connect(self.spot_start_buffer.setValue); self.spot_start_buffer.valueChanged.connect(self.default_spot_buffer.setValue)
        dtime2=QHBoxLayout(); dtime2.addWidget(label("Spot Matching (s)","secondary")); self.default_spot_duration=QSpinBox(); self.default_spot_duration.setRange(1,600); self.default_spot_duration.setValue(int(cur.get("spot_duration",15))); dtime2.addWidget(self.default_spot_duration)
        dtime2.addWidget(label("Postural after Spot (s)","secondary")); self.default_spot_postural=QSpinBox(); self.default_spot_postural.setRange(1,600); self.default_spot_postural.setValue(int(cur.get("spot_postural_duration",20))); dtime2.addWidget(self.default_spot_postural)
        dcard.add_layout(dtime2)
        self.default_spot_duration.valueChanged.connect(self.spot_duration.setValue); self.spot_duration.valueChanged.connect(self.default_spot_duration.setValue)
        self.default_spot_postural.valueChanged.connect(self.spot_postural_duration.setValue); self.spot_postural_duration.valueChanged.connect(self.default_spot_postural.setValue)
        disorders_card=Card("Condition / disorder editor",icon="list",padding=16,spacing=8)
        self.disorder_list=QListWidget(); self.disorder_list.addItems([str(x) for x in (cur.get("disorders") or app_settings.DEFAULTS["disorders"])]); self.disorder_list.setMinimumHeight(150); disorders_card.add(self.disorder_list)
        er=QHBoxLayout(); self.new_disorder=QLineEdit(); self.new_disorder.setPlaceholderText("Add condition, e.g. ACL injury"); er.addWidget(self.new_disorder,1)
        addbtn=button("Add",size="sm"); addbtn.clicked.connect(self._add_disorder); er.addWidget(addbtn)
        rembtn=button("Remove selected",size="sm",variant="danger"); rembtn.clicked.connect(lambda: self.disorder_list.takeItem(self.disorder_list.currentRow()) if self.disorder_list.currentRow()>=0 else None); er.addWidget(rembtn); disorders_card.add_layout(er)
        # v38.3: how the height is typed in Data Collection (session files always store cm)
        subject_card = Card("Subject details", icon="user", padding=16, spacing=8)
        hrow = QHBoxLayout()
        hrow.addWidget(label("Height unit", "secondary"))
        hrow.addStretch(1)
        self.height_unit = SegmentedControl([("cm", "Centimetres"), ("ft", "Feet + inches")],
                                            cur.get("height_unit", "cm"))
        hrow.addWidget(self.height_unit)
        subject_card.add_layout(hrow)
        subject_card.add(label("The unit the height box starts with in every test (it can be switched there). Feet + "
                               "inches is typed as 5′ 7″; the session files always store the height in cm.",
                               "caption", wrap=True))
        defaults_layout.addWidget(subject_card); defaults_layout.addWidget(dcard); defaults_layout.addWidget(disorders_card)
        self._build_processing_tab(self.tab_layouts["Data Processing"], cur)
        self._build_report_tab(self.tab_layouts["Report"], cur)
        for layout in (general,staticpost,spotlayout,dynamiclayout,defaults_layout): layout.addStretch(1)

        if app.collection.is_running():
            warn = label("A test is running – port / folder / ADC threshold changes apply to the next test.", "warning")
            bl.addWidget(warn)
        bl.addStretch(1)

        footer = QFrame()
        footer.setObjectName("DialogFooter")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(24, 12, 24, 12)
        fl.addWidget(label(f"Saved in {app_settings.SETTINGS_PATH}", "caption"))
        fl.addStretch(1)
        cancel = button("Cancel")
        cancel.clicked.connect(self.reject)
        save = button("  Save", icon="check", variant="primary", icon_size=15)
        save.setDefault(True)
        save.clicked.connect(self._save)
        fl.addWidget(cancel)
        fl.addWidget(save)
        outer.addWidget(footer)

        # Scrolling over any input (number box, drop-down, slider, tab bar) scrolls the page and never
        # changes a value.
        self._wheel_guard = WheelGuard(self).attach(self)

        # wide enough for the widest tab, so no tab needs a horizontal scroll bar (v38)
        self.resize(max(720, body.minimumSizeHint().width() + 40), 760)

        self._scan_ports(keep=True)

    # ---------------- v38: Data Processing ----------------
    # ---------------- Plantar Pose Analysis: Cameras & Pose ----------------
    CAMERA_CHOICES = (("PC camera 0 (built-in webcam)", "webcam:0"), ("PC camera 1", "webcam:1"),
                      ("PC camera 2", "webcam:2"), ("Test pattern (no camera)", "demo:{view}"), ("Not used", "none"))

    def _source_combo(self, view, spec):
        combo = QComboBox()
        combo.setEditable(True)
        combo.setMinimumWidth(300)
        for text, value in self.CAMERA_CHOICES:
            combo.addItem(text, value.format(view=view))
        spec = str(spec or "none").strip()
        index = combo.findData(spec)
        if index < 0 and spec.lower().startswith("demo"):
            index = combo.findData("demo:" + view)
        if index >= 0:
            combo.setCurrentIndex(index)
        else:
            combo.setEditText(spec[4:] if spec.lower().startswith("url:") else spec)
        combo.setToolTip("A PC camera, the test pattern, or the address of a network camera - for the Raspberry Pi "
                         "cameras type their stream address, e.g. http://raspberrypi.local:8000/stream.mjpg")
        return combo

    @staticmethod
    def _source_value(combo):
        text = combo.currentText().strip()
        index = combo.findText(text)
        if index >= 0 and combo.itemData(index):
            return str(combo.itemData(index))
        low = text.lower()
        if not text or low in ("none", "off", "not used"):
            return "none"
        if low.startswith(("webcam:", "url:", "demo")):
            return text
        if low.isdigit():
            return "webcam:" + low
        return "url:" + text

    def _build_camera_tab(self, layout, cur):
        cams = Card("Cameras", icon="camera", padding=16, spacing=8)
        self.camera_enabled = ToggleSwitch("Use cameras - record the front and side views with every test",
                                           bool(cur.get("camera_enabled", True)))
        cams.add(self.camera_enabled)
        cams.add(label("Off: no camera is opened and nothing is recorded - the app works like Plantar Analysis.",
                       "caption", wrap=True))
        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)
        self.camera_front = self._source_combo("front", cur.get("camera_front_source", "webcam:0"))
        self.camera_side = self._source_combo("side", cur.get("camera_side_source", "webcam:0"))
        form.addRow(label("Front view", "secondary"), self.camera_front)
        form.addRow(label("Side view", "secondary"), self.camera_side)
        self.camera_resolution = SegmentedControl([(r, r.replace("x", " × ")) for r in app_settings.CAMERA_RESOLUTIONS],
                                                  cur.get("camera_resolution", "1280x720"))
        form.addRow(label("Resolution", "secondary"), self.camera_resolution)
        self.camera_fps = QSpinBox()
        self.camera_fps.setRange(5, 60)
        self.camera_fps.setSuffix(" pictures / s")
        self.camera_fps.setValue(int(cur.get("camera_fps", 30) or 30))
        form.addRow(label("Frame rate", "secondary"), self.camera_fps)
        cams.add_layout(form)
        cams.add(label("Both views may use the same camera (one PC webcam for now): it is then opened once and "
                       "recorded once, and the test saves its clip as front_<test>.mp4 and side_<test>.mp4 (two "
                       "copies), which OpenPose analyses once. When the Raspberry Pi cameras are ready, type their "
                       "stream addresses here (http://… or rtsp://…). A clip is about 20-35 MB per minute per camera "
                       "at 1280 × 720 (one camera for both views: twice that, for the two copies).", "caption",
                       wrap=True))
        layout.addWidget(cams)

        pose = Card("Pose analysis (OpenPose)", icon="posture", padding=16, spacing=8)
        self.pose_after = ToggleSwitch("Analyse the clips right after a test is saved",
                                       bool(cur.get("pose_after_test", True)))
        pose.add(self.pose_after)
        pose.add(label("The analysis runs in the background, one clip at a time, and waits while a test is being "
                       "recorded. Off: analyse clips yourself in Pose Analysis (Ctrl+4).", "caption", wrap=True))
        srow = QHBoxLayout()
        srow.addWidget(label("Speed", "secondary"))
        srow.addStretch(1)
        self.pose_speed = SegmentedControl([("fast", "Fast"), ("balanced", "Balanced"), ("accurate", "Most accurate")],
                                           cur.get("pose_speed", "balanced"))
        srow.addWidget(self.pose_speed)
        pose.add_layout(srow)
        pose.add(label("Fast: 10 frames a second of video are analysed, small network input - quickest, a little "
                       "less steady. Balanced: 15 a second. Most accurate: every frame at full network size. All "
                       "three find the person once and then give the network only a box around them, which is "
                       "several times faster than the whole picture with the same angles. Frames in between get "
                       "smoothly filled-in joints.", "caption", wrap=True))
        try:
            from pose import models as PM
            ready = PM.models_present("BODY_25")
        except Exception:
            ready = False
        pose.add(label("OpenPose model: installed." if ready else
                       "OpenPose model: not installed yet - Create Desktop Shortcut.bat or Pose Analysis → Get the "
                       "model fetches it (105 MB).", "caption", wrap=True))
        self.pose_skeleton = ToggleSwitch("Save the skeleton videos after each analysis",
                                          bool(cur.get("pose_auto_skeleton", True)))
        pose.add(self.pose_skeleton)
        pose.add(label("On: front_skeleton_<test>.mp4 and side_skeleton_<test>.mp4 are written next to the clips as "
                       "soon as they are analysed (and go to Google Drive with the session). Off: Pose Analysis → "
                       "Export skeleton video writes them.", "caption", wrap=True))
        layout.addWidget(pose)

        from pose import analysis as PA
        shown = Card("Shown in Pose Analysis", icon="sliders-horizontal", padding=16, spacing=8)
        shown.add(label("Every parameter is always saved in the CSV files of each clip (pose/<clip>_angles.csv: every "
                        "frame, pose/<clip>_summary.csv: the clip's values, pose/pose_summary.csv: all clips with "
                        "the eyes closed / eyes open ratio). These switches only choose what Pose Analysis and the "
                        "skeleton videos show.", "caption", wrap=True))
        grid = QGridLayout()
        grid.setHorizontalSpacing(18)
        grid.setVerticalSpacing(6)
        self.pose_show = {}
        for i, (key, title, _views, default) in enumerate(PA.GROUPS):
            sw = ToggleSwitch(title, bool(cur.get("pose_show_" + key, default)))
            self.pose_show[key] = sw
            grid.addWidget(sw, i // 2, i % 2)
        shown.add_layout(grid)
        shown.add(label("Signs: ankle turn + = toe outward, − = inward (front camera); ankle up / down + = toes up, "
                        "− = toes down (side camera); tilts + = right side higher; trunk + = toward the right "
                        "(front) or forward (side). Knee alignment is off by default: the knee angle stays as it was.",
                        "caption", wrap=True))
        layout.addWidget(shown)
        layout.addStretch(1)

    def _build_report_tab(self, layout, cur):
        """v38.5 Settings -> Report: the Foot Metrics contact area and the background of the report pictures."""
        area = Card("Foot Metrics – contact area", icon="ruler", padding=16, spacing=8)
        row = QHBoxLayout()
        row.addWidget(label("Area threshold", "secondary"))
        row.addStretch(1)
        self.report_contact_thr = QSpinBox()
        self.report_contact_thr.setRange(1, 1023)
        self.report_contact_thr.setSuffix(" ADC")
        self.report_contact_thr.setValue(int(cur.get("report_contact_threshold", 100) or 100))
        self.report_contact_thr.setFixedWidth(130)
        row.addWidget(self.report_contact_thr)
        area.add_layout(row)
        area.add(label("When a report is printed, Contact area counts only the ACTIVE (coloured) pixels of ONE frame whose "
                       "ADC – per pixel, after the smoothing, as the Mid-Frame Overview reads it out – is at or above this "
                       "value: 1 ADC = the whole footprint as drawn, higher values shrink it. The frame: the middle frame "
                       "of the Postural eyes-open recording (Postural: of each recording; Spot Marching: of its Postural "
                       "test, else the baseline; Static: the snapshot). The foot type (arch index) is measured on this "
                       "same footprint. Separate from the picture background below; the Print report dialog shows it too "
                       "and remembers a change there.", "caption", wrap=True))
        layout.addWidget(area)
        pics = Card("Pictures", icon="image", padding=16, spacing=8)
        self.report_remove_bg = ToggleSwitch("Remove the background of the report pictures",
                                             bool(cur.get("report_remove_background", True)))
        pics.add(self.report_remove_bg)
        row = QHBoxLayout()
        row.addWidget(label("Background threshold", "secondary"))
        row.addStretch(1)
        self.report_bg_thr = QSpinBox()
        self.report_bg_thr.setRange(1, 1023)
        self.report_bg_thr.setSuffix(" ADC")
        self.report_bg_thr.setValue(int(cur.get("report_background_threshold", 100) or 100))
        self.report_bg_thr.setFixedWidth(130)
        self.report_bg_thr.setEnabled(self.report_remove_bg.isChecked())
        self.report_remove_bg.toggled.connect(self.report_bg_thr.setEnabled)
        row.addWidget(self.report_bg_thr)
        pics.add_layout(row)
        pics.add(label("Every heat-map picture in the report is printed with each pixel whose ADC – per pixel, after the "
                       "smoothing, as the Mid-Frame Overview reads it out – is below this value painted white; COP "
                       "points, angle lines and labels are kept. The pictures on disk are not changed. The Print report "
                       "dialog starts with these values.", "caption", wrap=True))
        layout.addWidget(pics)
        layout.addStretch(1)

    def _build_cloud_storage_tab(self, layout, cur):
        """Settings -> Cloud Storage: Google Drive with the user's own Google account (ui/cloud_settings.py).
        Replaces the v38.18 tab (per-user OAuth JSON, plain-text token): see CHANGES_PlantarPoseAnalysis_v1.1.md."""
        from ui.cloud_settings import CloudStoragePanel
        self.cloud_panel = CloudStoragePanel(self.app)
        layout.addWidget(self.cloud_panel)

    def _build_processing_tab(self, layout, cur):
        pcard = Card("Processed data", icon="database", padding=16, spacing=8)
        self.keep_processed = ToggleSwitch("Save processed data permanently",
                                           bool(cur.get("save_processed_permanently", False)))
        pcard.add(self.keep_processed)
        pcard.add(label("On: Process (Data Processing page) saves the frames, COP / MAX pictures and the analysis in "
                        "the session folder. They stay until you delete them there.", "caption", wrap=True))
        pcard.add(label("Off: they are made to be looked at in Data Processing and deleted again when you select "
                        "another session there or close the app. \"Keep permanently\" keeps one session anyway.",
                        "caption", wrap=True))
        pcard.add(label("Switching on also keeps what is processed right now; switching off deletes nothing.",
                        "caption", wrap=True))
        layout.addWidget(pcard)

        ccard = Card("While collecting", icon="activity", padding=16, spacing=6)
        ccard.add(label("A test saves only what can't be made again: every raw matrix (continuous_*.csv), the video, "
                        "the static image and the session details – a Spot Marching session with its Postural test "
                        "takes a few MB instead of 200–400 MB. Settings → General → Process each test right after "
                        "it is saved processes every new test straight away (its processed data is kept).",
                        "caption", wrap=True))
        layout.addWidget(ccard)

        scard = Card("Storage", icon="folder", padding=16, spacing=8)
        self.storage_label = label("Measuring the data folder…", "secondary", wrap=True)
        scard.add(self.storage_label)
        self.storage_progress = QProgressBar()
        self.storage_progress.setTextVisible(False)
        self.storage_progress.setVisible(False)
        scard.add(self.storage_progress)
        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.delete_all_btn = button("  Delete processed data of all sessions…", icon="trash", variant="danger",
                                     icon_size=14)
        self.delete_all_btn.clicked.connect(self._delete_all_processed)
        self.delete_multi_btn = button("  Delete multiple…", icon="trash", variant="danger", icon_size=14,
                                       tooltip="Choose the subjects / sessions whose processed data is deleted")
        self.delete_multi_btn.clicked.connect(lambda: self._pick_sessions("delete"))
        self.process_all_btn = button("  Process all sessions…", icon="play", variant="primary", icon_size=14,
                                      tooltip="Process every session that is not processed yet (kept permanently)")
        self.process_all_btn.clicked.connect(self._process_all)
        self.process_multi_btn = button("  Process multiple…", icon="play", icon_size=14,
                                        tooltip="Choose the subjects / sessions to process (kept permanently)")
        self.process_multi_btn.clicked.connect(lambda: self._pick_sessions("process"))
        # v38.10: the first 5 s of the eyes-open Postural video (core/eyes_open_cut.py)
        self.cut_btn = button("  Delete 1st 5 seconds…", icon="video", variant="danger", icon_size=14,
                              tooltip="Cut the first 5 s of the eyes-open Postural video of every session whose "
                                      "processed data is deleted – once per video (a mark is saved next to it)")
        self.cut_btn.clicked.connect(self._cut_first_seconds)
        grid.addWidget(self.delete_all_btn, 0, 0)
        grid.addWidget(self.delete_multi_btn, 0, 1)
        grid.addWidget(self.cut_btn, 1, 0)
        grid.addWidget(self.process_all_btn, 2, 0)
        grid.addWidget(self.process_multi_btn, 2, 1)
        grid.setColumnStretch(2, 1)
        for b in (self.delete_all_btn, self.delete_multi_btn, self.process_all_btn, self.process_multi_btn):
            b.setEnabled(False)
        self.cut_btn.setEnabled(getattr(self.app, "processing", None) is not None)
        scard.add_layout(grid)
        # v38.2: a batch (process all / multiple) or a delete in progress - "Processing session 3 of 12" /
        # "Deleting processed data – session 3 of 12" with ONE bar for all of it (+ Cancel for a batch)
        self.batch_row, brow, self.batch_label, self.batch_bar, self.batch_detail = self._progress_row()
        self.batch_cancel = button("  Cancel the rest", icon="x", size="sm", icon_size=13,
                                   tooltip="Stop the batch: the session being processed is stopped, the waiting ones "
                                           "are dropped. Sessions already processed stay processed.")
        self.batch_cancel.clicked.connect(self._cancel_batch)
        brow.addWidget(self.batch_cancel)
        scard.add(self.batch_row)
        self.delete_row, _row, self.delete_label, self.delete_bar, _detail = self._progress_row()
        scard.add(self.delete_row)
        # v38.10: Delete 1st 5 seconds - "Cutting the first 5 s – video 3 of 12", ONE bar, Stop; then the stats
        self.cut_row, crow, self.cut_label, self.cut_bar, self.cut_detail = self._progress_row()
        self.cut_cancel = button("  Stop", icon="x", size="sm", icon_size=13,
                                 tooltip="Stop cutting: the video being cut is left as it was, the rest are not cut. "
                                         "Videos already cut stay cut.")
        self.cut_cancel.clicked.connect(self._cancel_cut)
        crow.addWidget(self.cut_cancel)
        scard.add(self.cut_row)
        self._cut_surveying = False
        self._cut_was_running = False
        scard.add(label("Raw recordings, videos and static images are never deleted, so every session can be "
                        "processed again. Skipped: sessions whose pictures can't be made again (no raw recording, "
                        "e.g. recorded before v26) and sessions being recorded or processed right now.",
                        "caption", wrap=True))
        scard.add(label("Delete 1st 5 seconds: cuts the first 5 s of the eyes-open video of every Postural test "
                        "(Postural sessions and the Postural test of Spot Marching sessions) whose processed data is "
                        "deleted. Only that video changes – the raw recording, the eyes-closed video and the session "
                        "details stay. Each cut video gets a mark next to it (video_EyesOpen_first_5s_removed.csv) and "
                        "is never cut again; sessions with processed data are skipped until it is deleted.",
                        "caption", wrap=True))
        scard.add(label("Process all / multiple: the sessions are processed one after the other in the background "
                        "and their processed data is KEPT (whatever the switch above says) – you can close Settings and "
                        "keep working; the bar above and the status bar show how far it is. A session you open in "
                        "Data Processing goes "
                        "first. Processing stops by itself before the disk is full.", "caption", wrap=True))
        layout.addWidget(scard)
        manager = getattr(self.app, "processing", None)
        if manager is not None:
            manager.batch_changed.connect(self._show_batch)
            manager.activity.connect(self._on_activity)
            manager.progress.connect(self._on_job_progress)
            manager.cut_changed.connect(self._show_cut)
        self._show_batch()
        self._show_cut()
        layout.addStretch(1)
        self._storage = None
        self._storage_task = None
        self._measure_storage()

    @staticmethod
    def _progress_row():
        """(row, top line layout, text, bar, caption): a line of text over a progress bar (v38.2: batch / delete)."""
        row = QWidget()
        row.setObjectName("Transparent")
        col = QVBoxLayout(row)
        col.setContentsMargins(0, 4, 0, 0)
        col.setSpacing(6)
        top = QHBoxLayout()
        top.setSpacing(8)
        text = label("", "secondary", wrap=True)
        top.addWidget(text, 1)
        col.addLayout(top)
        bar = QProgressBar()
        bar.setTextVisible(False)
        col.addWidget(bar)
        caption = label("", "caption", wrap=True)
        caption.setVisible(False)
        col.addWidget(caption)
        row.setVisible(False)
        return row, top, text, bar, caption

    def _measure_storage(self):
        from core import processing as PR
        from ui import workers

        def shown(summary):
            self._storage = summary
            if not summary["sessions"]:
                self.storage_label.setText("No sessions in the data folder yet.")
            else:
                text = (f"{summary['sessions']} sessions · processed data {PR.human_size(summary['processed_bytes'])} in "
                        f"{summary['processed_sessions']} session(s) · kept files {PR.human_size(summary['kept_bytes'])}\n"
                        f"Can be deleted now: {summary['deletable']} session(s), "
                        f"{PR.human_size(summary['deletable_bytes'])}")
                waiting = summary.get("to_process", 0)
                text += (f"\nNot processed yet: {waiting} session(s) – about "
                         f"{PR.human_size(summary.get('to_process_bytes', 0))} when processed" if waiting else
                         "\nEvery session that can be processed is processed.")
                free = PR.free_space(self.app.settings.get("base_directory"))
                if free is not None:
                    text += f" · {PR.human_size(free)} free on the drive"
                self.storage_label.setText(text)
            has_manager = getattr(self.app, "processing", None) is not None
            can_delete = bool(summary["deletable"]) and has_manager
            can_process = bool(summary.get("to_process") or summary.get("to_keep")) and has_manager
            self.delete_all_btn.setEnabled(can_delete)
            self.delete_multi_btn.setEnabled(can_delete)
            self.process_all_btn.setEnabled(can_process)
            self.process_multi_btn.setEnabled(can_process)

        def failed(err):
            self.storage_label.setText(f"Could not measure the data folder: {err}")

        try:
            self._storage_task = workers.run_task(PR.storage_summary, self.app.settings.get("base_directory"),
                                                  on_done=shown, on_error=failed, owner=self)
        except Exception as exc:
            failed(exc)

    def _delete_all_processed(self):
        manager = getattr(self.app, "processing", None)
        summary = self._storage or {}
        if manager is None or not summary.get("deletable"):
            return
        from core import processing as PR
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle("Delete processed data")
        box.setText(f"Delete the processed data of {summary['deletable']} session(s) "
                    f"(about {PR.human_size(summary['deletable_bytes'])})?")
        box.setInformativeText("The frames, COP / MAX pictures and analyses are deleted. Raw recordings, videos and "
                               "static images stay – every session can be processed again in Data Processing.")
        go = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is not go:
            return
        self._run_delete(None)

    def _run_delete(self, entries):
        """Delete the processed data of `entries` (survey entries; None = every session) in the background - v38.2:
        "Deleting processed data – session 3 of 12" (only sessions that have processed data count) with one bar."""
        from core import processing as PR
        from ui import workers
        from ui.processing_manager import delete_line
        manager = getattr(self.app, "processing", None)
        if manager is None:
            return
        app = self.app
        for b in (self.delete_all_btn, self.delete_multi_btn):
            b.setEnabled(False)
        self.delete_label.setText("Finding the sessions with processed data…")
        self.delete_bar.setRange(0, 0)
        self.delete_row.setVisible(True)

        def progress(done, total):
            if workers.alive(self):
                self.delete_label.setText(delete_line(done, total))
                self.delete_bar.setRange(0, max(total, 1))
                self.delete_bar.setValue(min(done, total))

        def done(count, freed, skipped):
            detail = f"{count} session(s), {PR.human_size(freed)} freed"
            if skipped:
                detail += f" · {len(skipped)} skipped: " + "; ".join(
                    f"{getattr(ref, 'patient', '')} {getattr(ref, 'label', '')} – {why}" for ref, why in skipped[:2])
            app.toast("Processed data deleted", "success" if not skipped else "warning", detail=detail, duration=9000)
            app.set_status(f"Deleted the processed data of {count} session(s) ({PR.human_size(freed)} freed).", "success")
            if workers.alive(self):
                self.delete_row.setVisible(False)
                self._measure_storage()

        manager.delete_sessions(entries, on_progress=progress, on_done=done)

    # ---------------- v38: process all / multiple, delete multiple
    def _pick_sessions(self, action):
        """Delete multiple… / Process multiple…: choose subjects or sessions in a list."""
        from ui.session_picker import SessionPicker
        manager = getattr(self.app, "processing", None)
        if manager is None:
            return
        picker = SessionPicker(self, self.app.settings.get("base_directory"), action)
        if picker.exec() != QDialog.DialogCode.Accepted:
            return
        chosen = picker.selected()
        if not chosen:
            return
        if action == "delete":
            self._run_delete(chosen)
        else:
            self._start_batch(chosen)

    def _process_all(self):
        """Process all sessions…: every session that is not processed yet (after a confirmation)."""
        from core import processing as PR
        from ui import workers
        manager = getattr(self.app, "processing", None)
        if manager is None:
            return
        base = self.app.settings.get("base_directory")
        self.process_all_btn.setEnabled(False)
        self.storage_progress.setVisible(True)
        self.storage_progress.setRange(0, 0)
        self.storage_label.setText("Looking for sessions that are not processed yet…")

        def ready(entries):
            self.storage_progress.setVisible(False)
            self._measure_storage()
            todo = [e for e in entries if e["eligible"]]
            new = [e for e in todo if e["status"].state != "processed"]
            keep = len(todo) - len(new)
            if not todo:
                QMessageBox.information(self, "Process all sessions", "Every session that can be processed is "
                                        "processed already.")
                return
            size = sum(e["bytes"] for e in new)
            free = PR.free_space(base)
            kinds = {}
            for e in new:
                kinds[e["ref"].kind] = kinds.get(e["ref"].kind, 0) + 1
            names = {"static": "Static", "postural": "Postural", "spot_marching": "Spot Marching"}
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Process all sessions")
            box.setText(f"Process {len(new)} session{'s' if len(new) != 1 else ''}?" if new else
                        f"Keep the temporary processed data of {keep} session{'s' if keep != 1 else ''}?")
            info = []
            if new:
                info.append(" · ".join(f"{n} {names[k]}" for k, n in kinds.items())
                            + f" – about {PR.human_size(size)} of disk space"
                            + (f" ({PR.human_size(free)} free)." if free is not None else "."))
            if keep and new:
                info.append(f"{keep} session(s) with temporary processed data are simply kept.")
            info.append("Their processed data is kept permanently. One session after the other, in the background – "
                        "you can keep working and cancel any time (here or from the status bar).")
            if free is not None and size + 500 * 1024 * 1024 > free:
                info.append("Warning: that is more than the free space – processing stops by itself before the disk "
                            "is full.")
            box.setInformativeText("\n\n".join(info))
            go = box.addButton("Process" if new else "Keep", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(go)
            box.exec()
            if box.clickedButton() is go:
                self._start_batch(todo)

        def failed(err):
            self.storage_progress.setVisible(False)
            self.process_all_btn.setEnabled(True)
            self.storage_label.setText(f"Could not read the data folder: {err}")

        workers.run_task(PR.survey, base, "process", on_done=ready, on_error=failed, owner=self)

    def _start_batch(self, entries):
        manager = getattr(self.app, "processing", None)
        if manager is None:
            return
        result = manager.process_many(entries)
        parts = []
        if result["queued"]:
            parts.append(f"{result['queued']} session(s) queued")
        if result["kept"]:
            parts.append(f"{result['kept']} kept")
        if result["skipped"]:
            parts.append(f"{len(result['skipped'])} skipped")
        detail = " · ".join(parts) or "Nothing to do."
        if result["skipped"]:
            ref, why = result["skipped"][0]
            detail += f"\n{ref.patient} {ref.label}: {why}"
        self.app.toast("Batch processing started" if result["queued"] else "Batch processing",
                       "success" if result["queued"] or result["kept"] else "info", detail=detail, duration=6000)
        self._show_batch()
        self._measure_storage()

    def _on_activity(self, _text):
        self._show_batch()

    def _on_job_progress(self, _key, _done, _total, _text):
        if getattr(self, "_batch_running", False):         # the batch bar follows the session being processed
            self._show_batch()

    def done(self, result):
        """Accept / reject: stop listening to the processing manager."""
        manager = getattr(self.app, "processing", None)
        if manager is not None:
            for signal, slot in ((manager.batch_changed, self._show_batch), (manager.activity, self._on_activity),
                                 (manager.progress, self._on_job_progress), (manager.cut_changed, self._show_cut)):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        super().done(result)

    def _show_batch(self):
        """The batch under the buttons (v38.2): "Processing session 3 of 12", ONE bar for the whole batch, what is
        being processed now, Cancel - or what the last batch came to."""
        from ui import workers
        from ui.processing_manager import batch_line
        if not workers.alive(self):
            return
        manager = getattr(self.app, "processing", None)
        info = manager.batch_status() if manager is not None else None
        running = bool(info is not None and not info["finished"])
        if getattr(self, "_batch_running", False) and not running:
            self._measure_storage()                 # the batch ended: the numbers / buttons change
        self._batch_running = running
        if info is None or (info["finished"] and not info["total"]):
            self.batch_row.setVisible(False)
            return
        view = batch_line(info)
        self.batch_label.setText(view["text"])
        self.batch_detail.setText(view["detail"])
        self.batch_detail.setVisible(bool(view["detail"]))
        self.batch_bar.setRange(0, view["maximum"])
        self.batch_bar.setValue(view["value"])
        self.batch_bar.setVisible(view["running"])
        self.batch_cancel.setVisible(view["running"])
        self.batch_row.setVisible(True)

    def _cancel_batch(self):
        manager = getattr(self.app, "processing", None)
        if manager is not None:
            manager.cancel_batch()

    # ---------------- v38.10: Delete 1st 5 seconds (core/eyes_open_cut.py)
    def _cut_first_seconds(self):
        """Delete 1st 5 seconds…: find the eyes-open Postural videos (bar), say what will happen and what is skipped,
        then cut them in the background (ProcessingManager.cut_first_seconds) - the row below shows how far it is."""
        from core import eyes_open_cut as CUT
        from ui import workers
        manager = getattr(self.app, "processing", None)
        if manager is None or self._cut_surveying:
            return
        status = manager.cut_status()
        if status is not None and status["running"]:
            return
        if not CUT.ffmpeg_exe():
            QMessageBox.warning(self, "Delete 1st 5 seconds", CUT.FFMPEG_MISSING)
            return
        self._cut_surveying = True
        self.cut_btn.setEnabled(False)
        self.cut_label.setText("Looking for the eyes-open Postural videos…")
        self.cut_detail.setVisible(False)
        self.cut_bar.setRange(0, 0)
        self.cut_bar.setVisible(True)
        self.cut_cancel.setVisible(False)
        self.cut_row.setVisible(True)

        def looked(done, total, _text=""):
            if workers.alive(self):
                self.cut_label.setText(f"Looking for the eyes-open Postural videos… session {done} of {total}")
                self.cut_bar.setRange(0, max(total, 1))
                self.cut_bar.setValue(min(done, total))

        def ready(plans):
            self._cut_surveying = False
            self._show_cut()
            self._confirm_cut(plans)

        def failed(err):
            self._cut_surveying = False
            self._show_cut()
            QMessageBox.warning(self, "Delete 1st 5 seconds", f"Could not read the data folder:\n{err}")

        workers.run_task(CUT.survey, self.app.settings.get("base_directory"), on_done=ready, on_error=failed,
                         on_progress=looked, owner=self)

    def _confirm_cut(self, plans):
        """The stats before the cut: how many videos are cut (of which kind, how long) and what is skipped, why."""
        from core import eyes_open_cut as CUT
        manager = getattr(self.app, "processing", None)
        if manager is None:
            return
        counts = CUT.plan_counts(plans)
        todo = counts[CUT.TODO]
        skipped = CUT.skipped_text(counts)
        box = QMessageBox(self)
        box.setWindowTitle("Delete 1st 5 seconds")
        if plans:
            box.setDetailedText(CUT.plan_details(plans))
        if not todo:
            box.setIcon(QMessageBox.Icon.Information)
            box.setText("There is no eyes-open video to cut.")
            if not plans:
                box.setInformativeText("The data folder has no Postural or Spot Marching sessions.")
            else:
                text = f"Looked at {len(plans)} session(s) – not cut: {skipped}."
                if counts[CUT.PROCESSED]:
                    text += ("\n\nSessions with processed data are only cut once their processed data is deleted "
                             "(Delete processed data).")
                box.setInformativeText(text)
            box.addButton(QMessageBox.StandardButton.Ok)
            box.exec()
            return
        videos = f"{todo} eyes-open video{'s' if todo != 1 else ''}"
        kinds = []
        if counts["postural"]:
            kinds.append(f"{counts['postural']} Postural session{'s' if counts['postural'] != 1 else ''}")
        if counts["spot_marching"]:
            n = counts["spot_marching"]
            kinds.append(f"{n} Postural tests of Spot Marching sessions" if n != 1 else
                         "1 Postural test of a Spot Marching session")
        info = [" · ".join(kinds) + f" – {counts['seconds']:.0f} s of video, the first "
                f"{CUT.CUT_SECONDS:g} s of each are removed ({todo * CUT.CUT_SECONDS:g} s in all).",
                "Only the eyes-open video changes: the raw recording, the eyes-closed video and the session details "
                f"stay. Each cut video gets a mark next to it ({CUT.MARK}), so it is never cut twice."]
        if skipped:
            info.append(f"Not cut: {skipped} (Show Details… lists every session).")
        info.append("A cut can't be undone. It runs in the background – you can close Settings meanwhile.")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(f"Delete the first {CUT.CUT_SECONDS:g} s of {videos}?")
        box.setInformativeText("\n\n".join(info))
        go = box.addButton(f"Cut {todo} video{'s' if todo != 1 else ''}", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        if box.clickedButton() is not go:
            return
        reason = manager.cut_first_seconds(plans)
        if reason:
            self.app.toast(reason, "warning", duration=4000)
        self._show_cut()

    def _cancel_cut(self):
        manager = getattr(self.app, "processing", None)
        if manager is not None:
            manager.cancel_cut()

    def _show_cut(self):
        """The Delete 1st 5 seconds row: "Cutting the first 5 s – video 3 of 12" with ONE bar for every video (the one
        being cut fills its share), what is being cut now, time left, Stop - or the stats of the last run."""
        from core import eyes_open_cut as CUT
        from ui import workers
        if not workers.alive(self) or self._cut_surveying:
            return
        manager = getattr(self.app, "processing", None)
        status = manager.cut_status() if manager is not None else None
        running = bool(status is not None and status["running"])
        self.cut_btn.setEnabled(manager is not None and not running)
        if self._cut_was_running and not running:
            self._measure_storage()                     # the videos are smaller now
        self._cut_was_running = running
        if status is None:
            self.cut_row.setVisible(False)
            return
        if running:
            total, handled, part = status["total"], status["handled"], status["part"]
            text = CUT.progress_line(handled, total)
            if status["cancelling"]:
                text += " · stopping…"
            self.cut_label.setText(text)
            self.cut_bar.setRange(0, max(1, total) * 1000)
            self.cut_bar.setValue(min(total * 1000, int((handled + part) * 1000)))
            self.cut_bar.setVisible(True)
            detail = f"Now: {status['current']} · {int(100 * part)} %" if status["current"] else ""
            done = handled + part
            left = status["elapsed"] / done * (total - done) if 0.05 <= done < total else 0.0
            if left >= 1.0:
                detail += f"{' · ' if detail else ''}about {CUT.clock(left)} left"
            self.cut_detail.setText(detail)
            self.cut_detail.setVisible(bool(detail))
            self.cut_cancel.setVisible(not status["cancelling"])
        else:
            head, lines = CUT.summary_lines(status["summary"] or {})
            self.cut_label.setText(f"Last Delete 1st 5 seconds: {head}")
            self.cut_detail.setText("\n".join(lines))
            self.cut_detail.setVisible(bool(lines))
            self.cut_bar.setVisible(False)
            self.cut_cancel.setVisible(False)
        self.cut_row.setVisible(True)

    def reject(self):
        if getattr(self, "_storage_task", None) is not None:
            self._storage_task.cancel_task()
        if getattr(self, "_session_stop", None) is not None:
            self._session_stop.set()                          # v38.16: the batch stops after the current session
        super().reject()

    def _export_patients_now(self):
        """v38.3 Outputs -> Create it now: All_Patients_Details.csv for the data folder typed above."""
        from core import outputs
        from ui import workers
        folder = app_settings.resolve_directory(self.data_dir.text().strip())
        app = self.app
        self.patients_csv_now.setEnabled(False)

        def done(result):
            path, n = result
            from PySide6.QtCore import QUrl
            from PySide6.QtGui import QDesktopServices
            app.toast("Patients' details CSV created", "success", detail=f"{n} session(s) → {path}",
                      actions=[("Open", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path))),
                               ("Show folder", lambda: QDesktopServices.openUrl(
                                   QUrl.fromLocalFile(os.path.dirname(path))))], duration=8000)
            if workers.alive(self):
                self.patients_csv_now.setEnabled(True)

        def failed(err):
            app.toast("The patients' details CSV was not created", "error", detail=str(err), duration=9000)
            if workers.alive(self):
                self.patients_csv_now.setEnabled(True)

        workers.run_task(outputs.write_patients_csv, folder, on_done=done, on_error=failed)

    def _demo_lists_values(self):
        """v37: the Demo Mat walker lists (an empty or unreadable list keeps the default)."""
        out = {}
        for key, edit in self.demo_lists.items():
            vals = []
            for part in edit.text().replace(";", ",").split(","):
                try:
                    vals.append(float(part.strip()))
                except ValueError:
                    continue
            out[key] = vals or list(app_settings.DEFAULTS[key])
        arches = [a for a, t in self.demo_arches.items() if t.isChecked()]
        out["dynamic_demo_arches"] = arches or list(app_settings.DEFAULTS["dynamic_demo_arches"])
        return out

    def _choose_color(self, edit):
        color = QColorDialog.getColor(QColor(edit.text()), self, "Choose plot colour")
        if color.isValid(): edit.setText(color.name())

    def _add_disorder(self):
        value = self.new_disorder.text().strip()
        if value and not any(self.disorder_list.item(i).text().casefold()==value.casefold() for i in range(self.disorder_list.count())):
            self.disorder_list.addItem(value)
            self.new_disorder.clear()

    def _port_changed(self, _index):
        text = self.port.currentText().strip()
        self.port_hint.setText(f"Selected physical port: {text}. Enable Use Demo Mat below to run without hardware." if text else "Enter or scan for the physical mat COM port.")

    def _scan_ports(self, keep=False):
        from ui import workers
        self.port_hint.setText("Scanning serial ports…")

        def show(ports):
            current = self.port.currentText()
            self.port.blockSignals(True)
            self.port.clear()
            for d, desc in ports:
                self.port.addItem(d, d)
                self.port.setItemData(self.port.count() - 1, desc, Qt.ItemDataRole.ToolTipRole)
            self.port.setCurrentText(current)
            self.port.blockSignals(False)
            if ports:
                self.port_hint.setText("Found: " + ",  ".join(f"{d} ({desc})" for d, desc in ports))
            else:
                self.port_hint.setText("No physical serial ports detected. You can still enable Use Demo Mat for software testing.")

        workers.run_task(app_settings.list_serial_ports, on_done=show, owner=self)

    def _browse(self, edit, title):
        start = edit.text() if os.path.isdir(edit.text()) else os.path.expanduser("~")
        chosen = QFileDialog.getExistingDirectory(self, title, start)
        if chosen:
            edit.setText(os.path.normpath(chosen))


    # ---------------- integrated ML Predictor ----------------
    def _build_predictor_tab(self, layout, cur):
        from PySide6.QtWidgets import QComboBox, QLineEdit
        from core import predictor as ML
        self._predictor_module = ML
        self._trained_predictor = None
        self._predictor_dataset = QLineEdit()
        self._predictor_dataset.setPlaceholderText("Choose labelled patient CSV / Excel dataset")
        browse_row = QHBoxLayout()
        browse_row.addWidget(self._predictor_dataset, 1)
        browse = button(" Browse", icon="folder", icon_size=14)
        browse.clicked.connect(self._browse_predictor_dataset)
        browse_row.addWidget(browse)
        reference = button(" Use the reference data", icon="database", icon_size=14,
                           tooltip="Predictor_Reference_Data/extracted_all_combined_metrics.csv: 273 Spot Marching "
                                   "reports, Group = Healthy / Patient")
        reference.clicked.connect(self._use_reference_dataset)
        browse_row.addWidget(reference)
        data_card = Card("Training dataset", icon="file-spreadsheet", padding=16, spacing=8)
        data_card.add(label("Use one row per patient (or one row per independent patient record), with numeric biomechanical parameters and a diagnosis/group column. "
                            "A model trained on the 42 Spot Marching report columns (as in the reference data) is a Spot Marching model – the Predict button of a Spot Marching session (beside Open folder) uses the default one.", "caption", wrap=True))
        data_card.add_layout(browse_row)
        self._predictor_dataset_info = label("No dataset loaded.", "secondary", wrap=True)
        data_card.add(self._predictor_dataset_info)
        layout.addWidget(data_card)

        cfg = Card("Training configuration", icon="sliders-horizontal", padding=16, spacing=8)
        form = QGridLayout()
        form.addWidget(label("Label column", "secondary"), 0, 0)
        self._predictor_target = QComboBox(); self._predictor_target.setEditable(True)
        self._predictor_target.addItems(["Group", "Diagnosis", "Label", "Class"])
        form.addWidget(self._predictor_target, 0, 1)
        form.addWidget(label("Patient ID column (excluded from features)", "secondary"), 1, 0)
        self._predictor_id = QComboBox(); self._predictor_id.setEditable(True)
        self._predictor_id.addItems(["Name", "Patient_ID", "File_Name"])
        form.addWidget(self._predictor_id, 1, 1)
        form.addWidget(label("Algorithm", "secondary"), 2, 0)
        self._predictor_algorithm = QComboBox()
        self._predictor_algorithm.addItems(list(ML.ALGORITHMS))
        form.addWidget(self._predictor_algorithm, 2, 1)
        cfg.add_layout(form)
        cfg.add(label("Evaluation uses stratified out-of-fold predictions. Patient identifiers and report filenames are excluded to reduce data leakage.", "caption", wrap=True))
        self._predictor_build_btn = button("  Build Model", icon="play", variant="primary", icon_size=14)
        self._predictor_build_btn.clicked.connect(self._build_predictor_model)
        cfg.add(self._predictor_build_btn)
        self._predictor_progress = QProgressBar(); self._predictor_progress.setVisible(False)
        cfg.add(self._predictor_progress)
        self._predictor_status = label("Select a dataset to begin.", "secondary", wrap=True)
        cfg.add(self._predictor_status)
        layout.addWidget(cfg)

        eval_card = Card("Model evaluation", icon="chart-no-axes-combined", padding=16, spacing=8)
        self._predictor_metrics = label("Build a model to view cross-validation metrics.", "secondary", wrap=True)
        eval_card.add(self._predictor_metrics)
        self._predictor_confusion = label("", "caption", wrap=True)
        eval_card.add(self._predictor_confusion)
        save_row = QHBoxLayout()
        self._predictor_model_name = QLineEdit()
        self._predictor_model_name.setPlaceholderText("Name this model before saving")
        save_row.addWidget(self._predictor_model_name, 1)
        self._predictor_save_btn = button("  Save Model", icon="save", variant="primary", icon_size=14)
        self._predictor_save_btn.setEnabled(False)
        self._predictor_save_btn.clicked.connect(self._save_predictor_model)
        save_row.addWidget(self._predictor_save_btn)
        eval_card.add_layout(save_row)
        layout.addWidget(eval_card)

        registry_card = Card("Saved models", icon="database", padding=16, spacing=8)
        self._predictor_registry = label("", "secondary", wrap=True)
        registry_card.add(self._predictor_registry)
        self._predictor_model_choice = QComboBox()
        registry_card.add(self._predictor_model_choice)
        controls = QHBoxLayout()
        make_default = button("  Set as default", icon="check", size="sm", icon_size=13)
        make_default.clicked.connect(self._set_predictor_default)
        delete_model = button("  Delete model", icon="trash", variant="danger", size="sm", icon_size=13)
        delete_model.clicked.connect(self._delete_predictor_model)
        refresh = button("  Refresh", icon="refresh", size="sm", icon_size=13)
        refresh.clicked.connect(self._refresh_predictor_registry)
        controls.addWidget(make_default); controls.addWidget(delete_model); controls.addWidget(refresh)
        registry_card.add_layout(controls)
        registry_card.add(label("Up to six named models are stored under the configured General data directory → Predictor → Models. The first saved model becomes the default; you can change it here.", "caption", wrap=True))
        layout.addWidget(registry_card)
        # v38.16: every processed Spot Marching session of the data folder at once
        sess_card = Card("Spot Marching session predictions", icon="brain-circuit", padding=16, spacing=8)
        sess_card.add(label("Predicts every processed Spot Marching session in the data folder: the numbers of each "
                            "session's Spot Marching report go into the chosen model. Each result is saved "
                            "with its session (shown beside its Predict button) and all of them in one CSV under "
                            "<data folder>/Predictor/Predictions. Sessions without processed data are skipped – "
                            "process them first (Data Processing tab → Process all). The built-in arthritis model "
                            "(colleague's logistic regression: age, BMI and 36 report numbers; Healthy / Arthritis) "
                            "is the default for the Predict button – “Set as default for Predict” chooses another.",
                            "caption", wrap=True))
        srow = QHBoxLayout()
        srow.addWidget(label("Model", "secondary"))
        self._session_model_choice = QComboBox()
        srow.addWidget(self._session_model_choice, 1)
        self._session_default_btn = button(" Set as default for Predict", icon="check", size="sm", icon_size=13)
        self._session_default_btn.clicked.connect(self._set_session_default)
        srow.addWidget(self._session_default_btn)
        self._session_predict_btn = button(" Predict all sessions", icon="play", variant="primary", size="sm", icon_size=13)
        self._session_predict_btn.clicked.connect(self._predict_all_sessions)
        srow.addWidget(self._session_predict_btn)
        self._session_cancel_btn = button(" Cancel", icon="x", size="sm", icon_size=13)
        self._session_cancel_btn.clicked.connect(self._cancel_session_predictions)
        self._session_cancel_btn.setVisible(False)
        srow.addWidget(self._session_cancel_btn)
        sess_card.add_layout(srow)
        self._session_progress = QProgressBar(); self._session_progress.setVisible(False)
        sess_card.add(self._session_progress)
        self._session_status = label("", "secondary", wrap=True)
        sess_card.add(self._session_status)
        layout.addWidget(sess_card)
        self._session_predict_task = None

        from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QAbstractItemView
        pred_card = Card("Dataset Row Prediction", icon="table", padding=16, spacing=8)
        pred_card.add(label("Predicts rows of a CSV / Excel table that already holds the feature values (e.g. the training table). "
                            "To predict a recorded session use its Predict button (beside Open folder), or “Spot Marching session predictions” above.", "caption", wrap=True))
        model_row = QHBoxLayout()
        model_row.addWidget(label("Prediction model", "secondary"))
        self._prediction_model_choice = QComboBox()
        model_row.addWidget(self._prediction_model_choice, 1)
        pred_card.add_layout(model_row)
        self._prediction_table = QTableWidget(0, 0)
        self._prediction_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._prediction_table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._prediction_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._prediction_table.setMinimumHeight(190)
        pred_card.add(self._prediction_table)
        pred_buttons = QHBoxLayout()
        load_rows = button(" Load dataset rows", icon="table", size="sm", icon_size=13)
        load_rows.clicked.connect(self._load_prediction_rows)
        predict_selected = button(" Predict selected", icon="user-check", variant="primary", size="sm", icon_size=13)
        predict_selected.clicked.connect(self._predict_selected_rows)
        predict_all = button(" Predict all", icon="play", variant="primary", size="sm", icon_size=13)
        predict_all.clicked.connect(self._predict_all_rows)
        pred_buttons.addWidget(load_rows); pred_buttons.addWidget(predict_selected); pred_buttons.addWidget(predict_all)
        pred_card.add_layout(pred_buttons)
        manage = QHBoxLayout()
        delete_selected = button(" Delete selected predictions", icon="trash", variant="danger", size="sm", icon_size=13)
        delete_selected.clicked.connect(self._delete_selected_predictions)
        delete_all = button(" Delete all predictions", icon="trash-2", variant="danger", size="sm", icon_size=13)
        delete_all.clicked.connect(self._delete_all_predictions)
        export = button(" Export results CSV", icon="download", size="sm", icon_size=13)
        export.clicked.connect(self._export_predictions)
        manage.addWidget(delete_selected); manage.addWidget(delete_all); manage.addWidget(export)
        pred_card.add_layout(manage)
        self._prediction_status = label("Load dataset rows after saving a model.", "secondary", wrap=True)
        pred_card.add(self._prediction_status)
        layout.addWidget(pred_card)
        self._prediction_results = []
        self._prediction_source_rows = []
        self._refresh_predictor_registry()

    def _use_reference_dataset(self):
        """v38.16: the reference table that ships with the app, with its label / patient columns."""
        path = self._predictor_module.reference_dataset()
        if not path:
            QMessageBox.warning(self, "Predictor", "Predictor_Reference_Data/extracted_all_combined_metrics.csv was "
                                                   "not found next to the app.")
            return
        self._load_predictor_dataset(path)
        i = self._predictor_algorithm.findText(self._predictor_module.DEFAULT_SPOT_ALGORITHM)
        if i >= 0:
            self._predictor_algorithm.setCurrentIndex(i)          # the built-in model's algorithm

    def _refresh_session_models(self):
        if not hasattr(self, "_session_model_choice"):
            return
        base = app_settings.resolve_directory(self.app.settings.get("base_directory", ""))
        current = self._session_model_choice.currentData()
        self._session_model_choice.clear()
        try:
            info = self._predictor_module.spot_models(base)
        except Exception as exc:
            self._session_status.setText(f"Could not read the saved models: {exc}")
            return
        for item in info["models"]:
            text = item["name"] + (f" ({item.get('algorithm')})" if item.get("ready") or not item.get("builtin")
                                   else " – trained on first use (about 10 s)")
            if item["name"] == info["default"]:
                text += "  [DEFAULT for Predict]"
            self._session_model_choice.addItem(text, item["name"])
        idx = self._session_model_choice.findData(current or info["default"])
        self._session_model_choice.setCurrentIndex(idx if idx >= 0 else 0)

    def _set_session_default(self):
        """1.3: the model the Predict button (and Predict all sessions by default) uses."""
        name = self._session_model_choice.currentData()
        if not name:
            return
        base = app_settings.resolve_directory(self.app.settings.get("base_directory", ""))
        if not base or not os.path.isdir(base):
            QMessageBox.warning(self, "Predictor", "The data folder was not found."); return
        try:
            self._predictor_module.set_session_default(base, name)
        except Exception as exc:
            QMessageBox.warning(self, "Predictor", str(exc)); return
        self._refresh_session_models()
        self._session_status.setText(f"The Predict button now uses: {name}")

    def _predict_all_sessions(self):
        from core import session_predictor as SP
        from ui import workers
        base = app_settings.resolve_directory(self.app.settings.get("base_directory", ""))
        if not base or not os.path.isdir(base):
            QMessageBox.warning(self, "Predictor", "The data folder was not found."); return
        model = self._session_model_choice.currentData()
        self._session_predict_btn.setEnabled(False)
        self._session_cancel_btn.setVisible(True)
        self._session_progress.setRange(0, 1); self._session_progress.setValue(0)
        self._session_progress.setVisible(True)
        self._session_status.setText("Looking for Spot Marching sessions…")

        def progress(done, total, text):
            self._session_progress.setRange(0, max(1, total))
            self._session_progress.setValue(done)
            self._session_status.setText(text)

        def finished(result):
            for row in result.get("rows") or []:                 # 1.1: each saved result goes to Drive too
                path = row.get("Session_Path") if isinstance(row, dict) else None
                if path and hasattr(self.app, "sync_cloud_session"):
                    self.app.sync_cloud_session(path, "prediction")
            self._session_predict_task = None
            self._session_predict_btn.setEnabled(True)
            self._session_cancel_btn.setVisible(False)
            self._session_progress.setVisible(False)
            lines = [("Stopped. " if result.get("cancelled") else "")
                     + f"Predicted {result['done']} session(s) with {result['model']}."]
            if result.get("csv"):
                lines.append(f"Results: {result['csv']}")
            if result["skipped"]:
                lines.append(f"Skipped {len(result['skipped'])} session(s) without processed data – process them, then "
                             "predict again.")
            for path, reason in result["failed"][:5]:
                lines.append(f"Could not predict {os.path.relpath(path, base)}: {reason}")
            if len(result["failed"]) > 5:
                lines.append(f"… and {len(result['failed']) - 5} more.")
            self._session_status.setText("\n".join(lines))
            self._refresh_session_models()

        def failed(message):
            self._session_predict_task = None
            self._session_predict_btn.setEnabled(True)
            self._session_cancel_btn.setVisible(False)
            self._session_progress.setVisible(False)
            self._session_status.setText("Session predictions failed: " + message)

        import threading
        stop = threading.Event()          # our own: a cancelled worker task would not report how far it got

        def job(progress=None):
            return SP.predict_sessions(base, model_name=model, progress=progress, cancel=stop)

        self._session_stop = stop
        self._session_predict_task = workers.run_task(job, on_done=finished, on_error=failed, on_progress=progress,
                                                      owner=self)

    def _cancel_session_predictions(self):
        if getattr(self, "_session_stop", None) is not None and self._session_predict_task is not None:
            self._session_stop.set()
            self._session_status.setText("Stopping after the current session…")

    def _browse_predictor_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select labelled patient dataset", "",
                                               "Patient datasets (*.csv *.xlsx *.xls)")
        if not path:
            return
        self._load_predictor_dataset(path)

    def _load_predictor_dataset(self, path):
        self._predictor_dataset.setText(path)
        try:
            info = self._predictor_module.inspect_dataset(path)
            cols = info["columns"]
            self._predictor_target.clear(); self._predictor_target.addItems(cols)
            self._predictor_target.setCurrentText("Group" if "Group" in cols else cols[-1])
            self._predictor_id.clear()
            self._predictor_id.addItems([""] + cols)
            self._predictor_id.setCurrentText("Name" if "Name" in cols else ("Patient_ID" if "Patient_ID" in cols else ""))
            counts = info["class_counts"]
            spot = (f"Spot Marching report columns: {info['spot_features_present']} of {info['spot_features_total']}"
                    + (" – a model trained on it can predict sessions." if info["spot_features_present"] == info["spot_features_total"]
                       else " – sessions can only be predicted by a model whose inputs are all Spot Marching columns."))
            self._predictor_dataset_info.setText(
                f"{info['rows']} rows · {len(cols)} columns · {info['missing_cells']} missing cells\n"
                f"Class distribution: " + ", ".join(f"{k}: {v}" for k,v in counts.items()) + "\n" + spot)
            self._predictor_status.setText("Dataset loaded. Check the label and patient ID columns before training.")
        except Exception as exc:
            self._predictor_dataset_info.setText(f"Could not read dataset: {exc}")

    def _build_predictor_model(self):
        path = self._predictor_dataset.text().strip()
        target = self._predictor_target.currentText().strip()
        if not path or not os.path.isfile(path):
            QMessageBox.warning(self, "Predictor", "Choose an existing CSV or Excel dataset first."); return
        if not target:
            QMessageBox.warning(self, "Predictor", "Select the label column."); return
        self._predictor_build_btn.setEnabled(False)
        self._predictor_save_btn.setEnabled(False)
        self._predictor_progress.setRange(0, 100); self._predictor_progress.setValue(0)
        self._predictor_progress.setVisible(True)
        self._predictor_status.setText("Training and validating in the background…")
        from ui import workers
        def done(result):
            self._trained_predictor = result
            m = result["metrics"]
            auc = "N/A" if m["roc_auc"] is None else f"{m['roc_auc']:.3f}"
            self._predictor_metrics.setText(
                f"Algorithm: {m['algorithm']} · {m['validation']}\n"
                f"Records: {m['rows']} · Features: {m['feature_count']} · Classes: {', '.join(m['classes'])}\n"
                f"ROC-AUC: {auc} · Accuracy: {m['accuracy']:.3f} · Balanced accuracy: {m['balanced_accuracy']:.3f}\n"
                f"Precision (macro): {m['precision_macro']:.3f} · Recall (macro): {m['recall_macro']:.3f} · F1 (macro): {m['f1_macro']:.3f}")
            self._predictor_confusion.setText("Confusion matrix (class order " + ", ".join(m["classes"]) + "):\n" +
                                               str(m["confusion_matrix"]))
            can = result.get("kind") == self._predictor_module.SPOT_KIND
            self._predictor_status.setText("Model built. Review the validation results, then name and save it. "
                                           + ("Its inputs are Spot Marching report features, so it can predict sessions "
                                              "(the session's Predict button uses the default model)." if can else
                                              "Its inputs are not all Spot Marching report features, so it predicts "
                                              "table rows only."))
            self._predictor_build_btn.setEnabled(True)
            self._predictor_save_btn.setEnabled(True)
            self._predictor_progress.setValue(100)
        def failed(message):
            self._predictor_status.setText("Training failed: " + message)
            self._predictor_build_btn.setEnabled(True)
            self._predictor_progress.setVisible(False)
        self._predictor_task = workers.run_task(
            self._predictor_module.train_model, path, target, self._predictor_algorithm.currentText(),
            self._predictor_id.currentText().strip() or None,
            on_done=done, on_error=failed, on_progress=self._predictor_training_progress, owner=self)

    def _predictor_training_progress(self, done, total, text):
        self._predictor_progress.setRange(0, max(1, total))
        self._predictor_progress.setValue(done)
        self._predictor_status.setText(text or "Training…")

    def _save_predictor_model(self):
        if not self._trained_predictor:
            return
        name = self._predictor_model_name.text().strip()
        if not name:
            QMessageBox.warning(self, "Predictor", "Enter a model name."); return
        base = app_settings.resolve_directory(self.app.settings.get("base_directory", ""))
        try:
            item = self._predictor_module.save_model(base, self._trained_predictor, name)
            self._predictor_status.setText(f"Saved model: {item['name']}")
            self._predictor_model_name.clear()
            self._predictor_save_btn.setEnabled(False)
            self._refresh_predictor_registry()
        except Exception as exc:
            QMessageBox.warning(self, "Predictor", str(exc))

    def _refresh_predictor_registry(self):
        try:
            base = app_settings.resolve_directory(self.app.settings.get("base_directory", ""))
            reg = self._predictor_module.list_models(base)
            self._predictor_model_choice.clear()
            if hasattr(self, "_prediction_model_choice"): self._prediction_model_choice.clear()
            if not reg["models"]:
                self._predictor_registry.setText("No saved models. Build and save a model to create the first slot. "
                                                 "(Session predictions always have the built-in arthritis model – "
                                                 "the default for Predict – and the built-in model "
                                                 f"“{self._predictor_module.BUILTIN_NAME}”.)")
                self._refresh_session_models()
                return
            self._refresh_session_models()
            for item in reg["models"]:
                self._predictor_model_choice.addItem(item["name"], item["name"])
                if hasattr(self, "_prediction_model_choice"): self._prediction_model_choice.addItem(item["name"], item["name"])
            idx = self._predictor_model_choice.findData(reg["default"])
            if idx >= 0: self._predictor_model_choice.setCurrentIndex(idx)
            if hasattr(self, "_prediction_model_choice"):
                pidx = self._prediction_model_choice.findData(reg["default"])
                if pidx >= 0: self._prediction_model_choice.setCurrentIndex(pidx)
            lines = []
            for i, item in enumerate(reg["models"], 1):
                auc = "N/A" if item.get("roc_auc") is None else f"{item['roc_auc']:.3f}"
                default = "  [DEFAULT]" if item["name"] == reg["default"] else ""
                kind = (" · Spot Marching ✓ (predicts sessions)" if item.get("kind") == self._predictor_module.SPOT_KIND
                        else " · table rows only")
                lines.append(f"{i}. {item['name']} · {item['algorithm']} · ROC-AUC {auc}{kind}{default}")
            lines.append(f"Slots used: {len(reg['models'])}/6")
            self._predictor_registry.setText("\n".join(lines))
        except Exception as exc:
            self._predictor_registry.setText(f"Could not read model registry: {exc}")


    def _load_prediction_rows(self):
        path = self._predictor_dataset.text().strip()
        if not path or not os.path.isfile(path):
            QMessageBox.warning(self, "Predictor", "Load a CSV/Excel feature dataset first."); return
        try:
            df = self._predictor_module.read_dataset(path)
            self._prediction_source_rows = df.to_dict(orient="records")
            cols = list(df.columns[:8])
            self._prediction_table.clear()
            self._prediction_table.setColumnCount(len(cols) + 1)
            self._prediction_table.setHorizontalHeaderLabels(["Source row"] + cols)
            self._prediction_table.setRowCount(len(df))
            for r, (_, row) in enumerate(df.iterrows()):
                self._prediction_table.setItem(r, 0, QTableWidgetItem(str(r + 1)))
                for c, col in enumerate(cols, 1):
                    self._prediction_table.setItem(r, c, QTableWidgetItem(str(row[col])))
            self._prediction_table.resizeColumnsToContents()
            self._prediction_status.setText(f"Loaded {len(df)} records. Select rows for individual prediction or choose Predict all.")
        except Exception as exc:
            QMessageBox.warning(self, "Predictor", f"Could not load dataset: {exc}")

    def _run_prediction_rows(self, indexes):
        base = app_settings.resolve_directory(self.app.settings.get("base_directory", ""))
        model_name = self._prediction_model_choice.currentData()
        if not model_name:
            QMessageBox.warning(self, "Predictor", "Build and save a model, then select it."); return
        if not self._prediction_source_rows: self._load_prediction_rows()
        if not self._prediction_source_rows: return
        try:
            payload = self._predictor_module.load_model(base, model_name)
            import pandas as pd
            results = []
            for idx in indexes:
                record = self._prediction_source_rows[idx]
                pred = self._predictor_module.predict_feature_row(payload, record)
                item = {"source_row": idx + 1, "model": model_name,
                        "predicted_class": pred["predicted_class"],
                        "positive_class": pred["positive_class"],
                        "positive_class_probability": pred["positive_class_probability"],
                        "probabilities": json.dumps(pred["probabilities"]),
                        "missing_features": json.dumps(pred["missing_features"])}
                for key in ("Name", "Patient_ID", "File_Name"):
                    if key in record: item["patient_id"] = str(record[key]); break
                results.append(item)
            self._prediction_results.extend(results)
            outdir = os.path.join(base, "Predictor", "Predictions")
            os.makedirs(outdir, exist_ok=True)
            stamp = __import__("datetime").datetime.now().strftime("%Y%m%d_%H%M%S")
            outpath = os.path.join(outdir, f"predictions_{stamp}.csv")
            pd.DataFrame(results).to_csv(outpath, index=False)
            self._prediction_status.setText(f"Predicted {len(results)} record(s) with {model_name}. Saved: {outpath}. Classification output is not a clinical diagnosis.")
            self._show_prediction_results(results)
        except Exception as exc:
            QMessageBox.critical(self, "Prediction failed", str(exc))

    def _show_prediction_results(self, results):
        if not results: return
        headers = list(results[0])
        self._prediction_table.clear()
        self._prediction_table.setColumnCount(len(headers))
        self._prediction_table.setHorizontalHeaderLabels(headers)
        self._prediction_table.setRowCount(len(results))
        for r, item in enumerate(results):
            for c, key in enumerate(headers):
                self._prediction_table.setItem(r, c, QTableWidgetItem(str(item.get(key, ""))))
        self._prediction_table.resizeColumnsToContents()

    def _predict_selected_rows(self):
        rows = sorted({x.row() for x in self._prediction_table.selectionModel().selectedRows()})
        if not rows:
            QMessageBox.information(self, "Predictor", "Select one or more patient records."); return
        self._run_prediction_rows(rows)

    def _predict_all_rows(self):
        if not self._prediction_source_rows: self._load_prediction_rows()
        if self._prediction_source_rows: self._run_prediction_rows(list(range(len(self._prediction_source_rows))))

    def _delete_selected_predictions(self):
        rows = sorted({x.row() for x in self._prediction_table.selectionModel().selectedRows()}, reverse=True)
        if not rows or not self._prediction_results:
            QMessageBox.information(self, "Predictor", "Select prediction result rows first."); return
        for row in rows:
            if row < len(self._prediction_results): self._prediction_results.pop(row)
        self._show_prediction_results(self._prediction_results)
        self._prediction_status.setText("Selected in-memory predictions cleared. Previously exported CSV files are unchanged.")

    def _delete_all_predictions(self):
        self._prediction_results.clear()
        self._prediction_table.setRowCount(0)
        self._prediction_status.setText("In-memory predictions cleared. Previously exported CSV files are unchanged.")

    def _export_predictions(self):
        if not self._prediction_results:
            QMessageBox.information(self, "Predictor", "No prediction results to export."); return
        path, _ = QFileDialog.getSaveFileName(self, "Export predictions", "predictions.csv", "CSV files (*.csv)")
        if not path: return
        import pandas as pd
        pd.DataFrame(self._prediction_results).to_csv(path, index=False)
        self._prediction_status.setText(f"Exported predictions to {path}")

    def _set_predictor_default(self):
        name = self._predictor_model_choice.currentData()
        if not name: return
        base = app_settings.resolve_directory(self.app.settings.get("base_directory", ""))
        try:
            self._predictor_module.set_default(base, name)
            self._refresh_predictor_registry()
            self._predictor_status.setText(f"Default prediction model: {name}")
        except Exception as exc:
            QMessageBox.warning(self, "Predictor", str(exc))

    def _delete_predictor_model(self):
        name = self._predictor_model_choice.currentData()
        if not name: return
        answer = QMessageBox.question(self, "Delete saved model",
            f"Delete model '{name}'? Existing prediction result files (if any) are not affected.")
        if answer != QMessageBox.StandardButton.Yes: return
        base = app_settings.resolve_directory(self.app.settings.get("base_directory", ""))
        try:
            self._predictor_module.delete_model(base, name)
            self._refresh_predictor_registry()
        except Exception as exc:
            QMessageBox.warning(self, "Predictor", str(exc))

    def _save(self):
        port = self.port.currentText().strip()
        folder = self.data_dir.text().strip()
        reports = self.reports_dir.text().strip()
        if not port and not self.demo_mat.isChecked():
            QMessageBox.critical(self, "Settings", "Please choose or type a physical serial port, or enable Use Demo Mat.")
            return
        if not folder:
            QMessageBox.critical(self, "Settings", "Please choose a data folder.")
            return
        folder = app_settings.resolve_directory(folder)
        if not os.path.isdir(folder):
            answer = QMessageBox.question(self, "Settings", f"This folder doesn't exist yet:\n\n{folder}\n\nCreate it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
            try:
                os.makedirs(folder, exist_ok=True)
            except OSError as e:
                QMessageBox.critical(self, "Settings", f"Could not create folder:\n{e}")
                return
        theme_key = next((k for k, s in self.theme_swatches.items() if s.isChecked()), "midnight")
        accent = next((k for k, c in self.accent_chips.items() if c.isChecked()), "Blue")
        new = {
            "theme": theme_key,
            "accent": accent,
            "plots_white": self.graph_bg.value() == "white",
            "pressure_unit": self.unit.value(),
            "serial_port": port or "COM6",
            "demo_mat_enabled": self.demo_mat.isChecked(),
            "live_mat_idle": self.live_mat.isChecked(),
            "live_camera_idle": self.live_camera.isChecked(),
            "camera_enabled": self.camera_enabled.isChecked(),
            "camera_front_source": self._source_value(self.camera_front),
            "camera_side_source": self._source_value(self.camera_side),
            "camera_resolution": self.camera_resolution.value(),
            "camera_fps": int(self.camera_fps.value()),
            "pose_after_test": self.pose_after.isChecked(),
            "pose_speed": self.pose_speed.value(),
            "pose_auto_skeleton": self.pose_skeleton.isChecked(),
            **{"pose_show_" + key: sw.isChecked() for key, sw in self.pose_show.items()},
            "base_directory": folder,
            "reports_directory": reports,
            "open_pdf_after_create": self.open_after.isChecked(),
            "report_window_enabled": self.spec_window.isChecked(),
            "spot_valid_ratio": round(self.spot_ratio.value() / 100.0, 4),
            "remove_background": self.remove_bg.isChecked(),
            "adc_threshold": int(self.default_adc.value()),
            "length_unit": self.length_unit.value(),
            "remove_background_threshold": int(self.default_bg.value()),
            "postural_phase_open": self.default_post_open.value(), "postural_phase_pause": self.default_post_pause.value(),
            "postural_phase_closed": self.default_post_closed.value(),
            "postural_start_buffer": self.default_postural_buffer.value(),
            "spot_start_buffer": self.default_spot_buffer.value(),
            "spot_duration": self.default_spot_duration.value(), "spot_postural_duration": self.default_spot_postural.value(),
            "dynamic_mat_width_cm": self.default_width.value(), "dynamic_mat_length_cm": self.default_length.value(),
            "gaussian_sigma": self.default_sigma.value(),
            "save_processed_permanently": self.keep_processed.isChecked(),
            "process_after_test": self.process_after.isChecked(),
            "spot_stance_ratio": round(self.spot_stance.value() / 100.0, 4),
            "spot_baseline_source": self.spot_baseline.value(),
            "height_unit": self.height_unit.value(),
            "output_patients_csv": self.patients_csv.isChecked(),
            "report_contact_threshold": int(self.report_contact_thr.value()),
            "report_remove_background": self.report_remove_bg.isChecked(),
            "report_background_threshold": int(self.report_bg_thr.value()),
            **self._demo_lists_values(),
            "disorders": [x for x in [self.disorder_list.item(i).text().strip() for i in range(self.disorder_list.count()) if self.disorder_list.item(i).text().strip()] if x.casefold() not in ("other", "others")] + ["Other"],
        }
        for key, (enabled,thr,point,line,defaults) in self.test_controls.items():
            new[f"{key}_remove_background"] = enabled.isChecked()
            new[f"{key}_remove_background_threshold"] = thr.value()
            new[defaults[0]] = point.text().strip() or "#ff4b4b"
            new[defaults[1]] = line.text().strip() or "#00d4ff"
        if getattr(self, "_storage_task", None) is not None:
            self._storage_task.cancel_task()
        self.accept()
        if getattr(self, "cloud_panel", None) is not None:
            self.cloud_panel.commit()              # Cloud Storage keeps its own per-user file (step 5)
        self.app.apply_settings(new)
