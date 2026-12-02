"""
ui/report_dialog.py

"Print report": choose what goes into the PDF (if the specification window
is switched on in Settings), then the PDF is built on a worker thread with
progress in the status bar, and offered with Open / Show in folder.
"""

import os
import platform
import subprocess

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QSpinBox,
    QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLineEdit, QMessageBox, QPlainTextEdit,
    QScrollArea, QVBoxLayout, QWidget,
)

import app_settings
import pdf_report_generator as R
from core import sessions as S
from ui import theme, workers
from ui.widgets import Card, IconLabel, ToggleSwitch, button, label


def _reveal(path):
    try:
        if platform.system() == "Windows":
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))
    except Exception:
        QDesktopServices.openUrl(QUrl.fromLocalFile(os.path.dirname(path)))


# v38: session folders a PDF report is being made from - their (temporary) processed data is not deleted
# until the report is finished (ui/processing_manager.py)
_RUNNING = {}


def running_report_paths():
    return [p for p, n in _RUNNING.items() if n > 0]


def start_report(app, page, payload, options=None):
    """Build the PDF in the background; toast + optional auto-open when done."""

    m = theme.manager()
    out_dir = app_settings.reports_directory(app.settings)
    unit = app_settings.pressure_unit()
    app.set_status("Creating PDF report…", "running")
    page.print_btn.setEnabled(False)
    page.header.print_btn.setEnabled(False)
    source = os.path.normcase(os.path.abspath(payload.get("path") or "")) if payload.get("path") else None
    if source:
        _RUNNING[source] = _RUNNING.get(source, 0) + 1

    def progress(done, total, text=""):
        app.set_status(f"Creating PDF report…  {done}%  {text}", "running")

    def finish():
        if source and _RUNNING.get(source):
            _RUNNING[source] -= 1
            if _RUNNING[source] <= 0:
                _RUNNING.pop(source, None)
        if hasattr(page, "update_print_buttons"):
            page.update_print_buttons()
        elif page.current is not None:
            page.print_btn.setEnabled(True)
            page.header.print_btn.setEnabled(True)

    def done(path):
        finish()
        if not path:
            app.set_status("PDF report cancelled.", "idle")
            return
        app.set_status(f"PDF report saved: {path}", "success")
        app.toast("PDF report created", "success", duration=9000, detail=os.path.basename(path), actions=[
            ("Open", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(path))),
            ("Show in folder", lambda: _reveal(path)),
        ])
        if app.settings.get("open_pdf_after_create", True):
            QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def failed(err):
        finish()
        app.set_status("PDF report failed.", "error")
        QMessageBox.critical(app, "PDF Report", f"Could not create the PDF report:\n\n{err}")

    workers.run_task(R.build_report, payload, options, out_dir, accent=m.accent, contrast=m.contrast,
                     unit=unit, on_done=done, on_error=failed, on_progress=progress)


class ReportDialog(QDialog):

    def __init__(self, app, page, payload):
        super().__init__(app)
        self.app, self.page, self.payload = app, page, payload
        kind = payload.get("kind", "static")
        self.setWindowTitle("Print PDF Report")
        self.setModal(True)
        self.setMinimumWidth(560)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        body = QWidget()
        body.setObjectName("Transparent")
        bl = QVBoxLayout(body)
        bl.setContentsMargins(24, 22, 24, 18)
        bl.setSpacing(14)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        self.resize(640, 820)

        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(IconLabel("printer", "accent", 28))
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label("PDF report", "h2"))
        subject = payload.get("subject") or payload.get("patient") or "Subject"
        when = S.format_timestamp(payload.get("timestamp") or "")
        titles.addWidget(label(f"{subject}  ·  {'Spot Marching' if kind == 'spot_marching' else ('Postural' if kind == 'postural' else 'Static')}  ·  {when}",
                               "secondary"))
        head.addLayout(titles, 1)
        bl.addLayout(head)

        card = Card("Include in report", icon="list", padding=14, spacing=6)
        opts = R.SPOT_OPTIONS if kind == "spot_marching" else (R.POSTURAL_OPTIONS if kind == "postural" else R.STATIC_OPTIONS)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(2)
        self.toggles = {}
        for i, (key, text, desc, default) in enumerate(opts):
            t = ToggleSwitch(text, default)
            grid.addWidget(t, i * 2, 0, Qt.AlignmentFlag.AlignLeft)
            d = label(desc, "caption")
            d.setContentsMargins(44, 0, 0, 6)
            grid.addWidget(d, i * 2 + 1, 0)
            self.toggles[key] = t
        card.add_layout(grid)
        row = QHBoxLayout()
        all_btn = button("Select all", size="sm", variant="ghost")
        none_btn = button("Clear", size="sm", variant="ghost")
        all_btn.clicked.connect(lambda: [t.setChecked(True) for t in self.toggles.values()])
        none_btn.clicked.connect(lambda: [t.setChecked(False) for t in self.toggles.values()])
        row.addWidget(all_btn)
        row.addWidget(none_btn)
        row.addStretch(1)
        card.add_layout(row)
        bl.addWidget(card)

        self.demo_edits = None
        self.remarks = None
        # v28: every test is printed in the clinic template, so all get demographics + remarks
        info = payload.get("info") or {}
        details = Card("Report details", icon="user", padding=14, spacing=8)
        details.add(label("Demographics printed in section 1 (optional). Sessions recorded before this version "
                          "have none - fill them in here.", "caption", wrap=True))
        g = QGridLayout()
        g.setHorizontalSpacing(10)
        g.setVerticalSpacing(4)
        age = QLineEdit(str(info.get("age") or ""))
        age.setPlaceholderText("e.g. 23")
        gender = QComboBox()
        gender.addItems(["", "Male", "Female", "Other"])
        if info.get("gender"):
            i = gender.findText(str(info["gender"]))
            if i < 0:
                gender.addItem(str(info["gender"]))
                i = gender.count() - 1
            gender.setCurrentIndex(i)
        shoe = QLineEdit(str(info.get("shoe_size") or ""))
        shoe.setPlaceholderText("e.g. UK 8")
        for c, (text, w) in enumerate((("Age (years)", age), ("Gender", gender), ("Shoe size", shoe))):
            g.addWidget(label(text, "secondary"), 0, c)
            g.addWidget(w, 1, c)
        details.add_layout(g)
        self.save_demo = ToggleSwitch("Save these details to the session", True)
        details.add(self.save_demo)
        details.add(label("Remarks (printed in the Remarks box; leave empty to hand-write)", "secondary"))
        self.remarks = QPlainTextEdit()
        self.remarks.setPlaceholderText("Clinician's notes, interpretation, stage of evaluation, advice for rehab…")
        self.remarks.setMinimumHeight(90)
        details.add(self.remarks)
        bl.addWidget(details)
        self.demo_edits = {"age": age, "gender": gender, "shoe_size": shoe}

        where = Card("Save location", icon="folder", padding=14, spacing=6)
        out_dir = app_settings.reports_directory(app.settings)
        folder = os.path.join(out_dir, R._safe_filename(subject), "Spot Marching Report" if kind == "spot_marching" else ("Postural Report" if kind == "postural" else "Static Report"))
        self.where = label(os.path.join(folder, R.report_file_name(subject, payload.get("path"))), "secondary", wrap=True)
        self.where.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        where.add(self.where)
        change = button("  Change reports folder…", icon="folder-open", size="sm", icon_size=14)
        change.clicked.connect(self._change_folder)
        r2 = QHBoxLayout()
        r2.addWidget(change)
        r2.addStretch(1)
        where.add_layout(r2)
        bl.addWidget(where)

        bg = Card("Images", icon="list", padding=14, spacing=6)
        # v38.5: defaults from Settings -> Report; the threshold is in ADC (raw sensor values of each picture's frame)
        self.remove_bg = ToggleSwitch("Remove background from the heat-map images",
                                      bool(self.app.settings.get("report_remove_background", True)))
        bg.add(self.remove_bg)
        row = QHBoxLayout()
        row.addWidget(label("Threshold (ADC): pixels below it are painted white", "secondary"))
        self.bg_threshold = QSpinBox()
        self.bg_threshold.setRange(1, 1023)
        self.bg_threshold.setSuffix(" ADC")
        self.bg_threshold.setValue(int(self.app.settings.get("report_background_threshold", 100) or 100))
        self.bg_threshold.setEnabled(self.remove_bg.isChecked())
        self.remove_bg.toggled.connect(self.bg_threshold.setEnabled)
        row.addStretch(1)
        row.addWidget(self.bg_threshold)
        bg.add_layout(row)
        bl.addWidget(bg)

        # v38.7: the contact area's own threshold - separate from the picture background, remembered for later reports
        area = Card("Foot Metrics – contact area", icon="ruler", padding=14, spacing=6)
        arow = QHBoxLayout()
        arow.addWidget(label("Area threshold (ADC): pixels at or above it count as contact", "secondary"))
        arow.addStretch(1)
        self.area_threshold = QSpinBox()
        self.area_threshold.setRange(1, 1023)
        self.area_threshold.setSuffix(" ADC")
        self.area_threshold.setValue(int(self.app.settings.get("report_contact_threshold", 100) or 100))
        arow.addWidget(self.area_threshold)
        area.add_layout(arow)
        area.add(label("Only the active (coloured) pixels of the frame count, by their ADC after the smoothing: 1 ADC = "
                       "the whole footprint as drawn, higher values shrink it. The foot type (arch index) is measured on "
                       "this footprint too. The picture background above does not change it.", "caption", wrap=True))
        bl.addWidget(area)

        self.open_after = ToggleSwitch("Open the PDF when it's ready", bool(app.settings.get("open_pdf_after_create", True)))
        bl.addWidget(self.open_after)

        footer = QFrame()
        footer.setObjectName("DialogFooter")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(24, 12, 24, 12)
        fl.addWidget(label("Charts use the current view: toggles, zoom and unit.", "caption"))
        fl.addStretch(1)
        cancel = button("Cancel")
        cancel.clicked.connect(self.reject)
        create = button("  Create PDF", icon="pdf", variant="primary", icon_size=16)
        create.setDefault(True)
        create.clicked.connect(self._create)
        fl.addWidget(cancel)
        fl.addWidget(create)
        outer.addWidget(footer)

    def _change_folder(self):
        start = app_settings.reports_directory(self.app.settings)
        chosen = QFileDialog.getExistingDirectory(self, "Choose reports folder",
                                                  start if os.path.isdir(start) else os.path.expanduser("~"))
        if chosen:
            self.app.settings["reports_directory"] = os.path.normpath(chosen)
            app_settings.update(reports_directory=os.path.normpath(chosen))
            kind = self.payload.get("kind")
            subject = self.payload.get("subject") or self.payload.get("patient") or "Subject"
            folder = os.path.join(chosen, R._safe_filename(subject), "Spot Marching Report" if kind == "spot_marching" else ("Postural Report" if kind == "postural" else "Static Report"))
            self.where.setText(os.path.join(folder, R.report_file_name(subject, self.payload.get("path"))))

    def _create(self):
        options = {k: t.isChecked() for k, t in self.toggles.items()}
        if not any(v for k, v in options.items() if k not in ("notes", "remarks")):
            QMessageBox.warning(self, "PDF Report", "Select at least one item for the report.")
            return
        options["remove_background"] = self.remove_bg.isChecked()
        options["background_threshold"] = int(self.bg_threshold.value())
        options["contact_threshold"] = int(self.area_threshold.value())            # v38.7
        # v38.7: what was chosen here is used for the reports printed from now on (Settings -> Report shows it too)
        chosen = {"report_contact_threshold": options["contact_threshold"],
                  "report_remove_background": options["remove_background"],
                  "report_background_threshold": options["background_threshold"]}
        changed = {k: v for k, v in chosen.items() if self.app.settings.get(k) != v}
        if changed:
            self.app.settings.update(changed)
            app_settings.update(**changed)
        if self.demo_edits is not None:
            values = {"age": self.demo_edits["age"].text().strip() or None,
                      "gender": self.demo_edits["gender"].currentText().strip() or None,
                      "shoe_size": self.demo_edits["shoe_size"].text().strip() or None}
            options["demographic_values"] = values
            options["remarks_text"] = self.remarks.toPlainText()
            if self.save_demo.isChecked() and self.payload.get("path"):
                S.update_session_info(self.payload["path"], **values)
        open_after = self.open_after.isChecked()
        if open_after != bool(self.app.settings.get("open_pdf_after_create", True)):
            self.app.settings["open_pdf_after_create"] = open_after
            app_settings.update(open_pdf_after_create=open_after)
        self.accept()
        start_report(self.app, self.page, self.payload, options)
