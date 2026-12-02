"""
ui/spot_marching_view.py

Data Retrieval for one Spot Marching session folder.

    [ Spot Marching ] [ Postural ]                         <- main tabs
      Spot Marching: [ Static ] [ Angle Data ] [ Area Plot ] [ Mid-Frame Overview ]
      Postural:      the normal Postural view of <session>/Postural

Data sources are never mixed: the Spot Marching tabs read the marching frames
of the session folder, the Postural tab reads only the Postural subfolder.

Nothing is recalculated here: spot_marching_module writes
spot_marching_analysis.json after acquisition (an older session is analysed
once, the first time it is opened). Overlays (forefoot / hindfoot contours,
Point 1 / Point 2, vertical reference, distance lines) are drawn from the
stored points with the same drawing code that wrote Angle_Frames/.
"""

import os
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import QPoint, QRectF, Qt
from PySide6.QtGui import QPainter, QPen
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QHeaderView, QScrollArea, QSlider, QStackedWidget,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

import app_settings
from core import pressure as P
from core import sessions as S
from core import spot_geometry as G
from ui import icons, theme, workers
from ui.plotting import BlitCursor, PlotCanvas, ZoomPan
from ui.postural_view import OverviewTab, PosturalView
from ui.adc_readout import adc_line
from ui.widgets import (
    Card, EmptyState, ImageView, KeyValueTable, LoadingPanel, SegmentedControl, WrapToolbar, badge,
    button, hide_hover_tips, hover_tip, label, load_qimage, qimage_from_bgr, set_badge,
)

EYE_LABEL = {"open": "Spot Marching", "closed": "Spot Marching"}
RIGHT_COLOR = "#f97316"


def _f(v, d=2, unit=""):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "–"
    if not np.isfinite(v):
        return "–"
    return f"{v:.{d}f}{(' ' + unit) if unit else ''}"


def _signed(v, d=1):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "–"
    return f"{v:+.{d}f}°" if np.isfinite(v) else "–"


# ============================================================
# FRAME SLIDER WITH THE ACTUAL FRAME NUMBERS
# ============================================================

class FrameNumberSlider(QSlider):
    """Slider over a list of ACTUAL frame numbers (gaps kept); tick labels show those numbers."""

    def __init__(self, parent=None):
        super().__init__(Qt.Orientation.Horizontal, parent)
        self.frame_numbers = []
        self.setMinimum(0)
        self.setMaximum(0)
        self.setSingleStep(1)
        self.setPageStep(5)
        self.setTickPosition(QSlider.TickPosition.NoTicks)
        self.setMinimumHeight(50)
        theme.manager().changed.connect(self.update)

    def set_frames(self, frames, keep=None):
        self.blockSignals(True)
        self.frame_numbers = [int(f) for f in (frames or [])]
        self.setEnabled(bool(self.frame_numbers))
        self.setRange(0, max(0, len(self.frame_numbers) - 1))
        if keep is not None and self.frame_numbers:
            arr = np.asarray(self.frame_numbers)
            self.setValue(int(np.argmin(np.abs(arr - keep))))
        else:
            self.setValue(0)
        self.blockSignals(False)
        self.update()

    def current_frame(self):
        if not self.frame_numbers:
            return None
        return self.frame_numbers[max(0, min(self.value(), len(self.frame_numbers) - 1))]

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self.frame_numbers:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        fm = p.fontMetrics()
        left, right = 10, self.width() - 10
        usable = max(1, right - left)
        count = len(self.frame_numbers)
        max_labels = max(2, usable // 46)
        step = max(1, int(np.ceil(count / max_labels)))
        indices = list(range(0, count, step))
        if indices[-1] != count - 1:
            if count - 1 - indices[-1] < step / 2 and len(indices) > 1:
                indices[-1] = count - 1
            else:
                indices.append(count - 1)
        p.setPen(QPen(theme.manager().t.text2))
        for i in indices:
            x = left if count == 1 else left + usable * i / (count - 1)
            text = str(self.frame_numbers[i])
            tw = fm.horizontalAdvance(text)
            p.drawLine(QPoint(int(x), self.height() - 22), QPoint(int(x), self.height() - 17))
            p.drawText(QRectF(x - tw / 2 - 2, self.height() - 17, tw + 4, 16), Qt.AlignmentFlag.AlignCenter, text)
        p.end()


class _LRU(OrderedDict):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def put(self, key, value):
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.limit:
            self.popitem(last=False)


# ============================================================
# STATIC
# ============================================================

class StaticTab(QWidget):
    """Initial static baseline: heatmap (same renderer as the frames) + LEFT / RIGHT information."""

    IMAGES = (("render", "Heatmap"), ("cop", "COP"), ("cop4q", "COP 4Q"), ("max", "MAX"))

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.data = None
        self.images = {}
        self.maps = None
        self.adc = None                # v30: raw baseline matrix (hover)
        self.adc_threshold = 0
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        left = Card("Initial static baseline", icon="footprint", padding=12, spacing=8)
        self.selector = SegmentedControl([(k, t) for k, t in self.IMAGES], "render")
        self.selector.changed.connect(lambda _k: self._show_image())
        left.actions.addWidget(self.selector)
        self.image = ImageView(placeholder="Loading baseline…")
        self.image.setCursor(Qt.CursorShape.CrossCursor)
        self.image.hovered.connect(self._hover)
        self.image.left.connect(lambda: hover_tip(self.image).hide())
        left.add(self.image, 1)
        self.note = label("", "caption", wrap=True)
        left.add(self.note)
        lay.addWidget(left, 3)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(12)
        self.tables = {}
        for foot in ("left", "right"):
            card = Card(f"{foot.title()} foot", icon="footprint", padding=12, spacing=6)
            table = KeyValueTable(compact=True)
            card.add(table)
            self.tables[foot] = table
            rl.addWidget(card)
        both = Card("Both feet (baseline)", icon="ruler", padding=12, spacing=6)
        self.both = KeyValueTable(compact=True)
        both.add(self.both)
        rl.addWidget(both)
        rl.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(right)
        scroll.setMinimumWidth(330)
        lay.addWidget(scroll, 2)

    def set_data(self, data, images, maps, adc=None, adc_threshold=0):
        self.data, self.images, self.maps = data, images or {}, maps
        self.adc, self.adc_threshold = adc, adc_threshold or 0
        self._show_image()
        self.render_tables()

    def _show_image(self):
        key = self.selector.value() or "render"
        img = self.images.get(key)
        self.image.set_image(img)
        if img is None:
            self.image.set_placeholder("Image not available for this session.")

    def render_tables(self):
        d = self.data
        if not d:
            return
        b = d["baseline"]
        unit = app_settings.pressure_unit()
        ul = app_settings.pressure_unit_label(unit)
        dec = P.UNIT_DECIMALS.get(unit, 2)                                   # 1.3: N/m² without decimals
        ratio = float(d.get("valid_ratio", 0.85))
        split = b.get("load_split") or {}
        for foot in ("left", "right"):
            ft = b["feet"][foot]
            st = ft.get("stats") or {}
            area = ft.get("area_cm2")
            rows = [
                ("area", "Contact Area (cm²)", _f(area)),
                ("force", "Total Force (N)", _f(st.get("total_force_N"))),
                ("share", "Share of body weight (%)", _f((split.get(foot) or {}).get("share_pct"), 1)),
                ("avg", f"Average Pressure ({ul})", _f(P.pressure_in(st, "avg", unit), dec)),
                ("max", f"Maximum Pressure ({ul})", _f(P.pressure_in(st, "max", unit), dec)),
                ("len", "Foot length (cm)", _f(ft.get("length_cm"), 1)),
                ("wid", "Foot width (cm)", _f(ft.get("width_cm"), 1)),
                ("ang", "Baseline foot angle", _signed(ft.get("angle"))),
                ("gx", "CG X from foot-half centre (cm)", _f(st.get("cg variation(x direction)"))),
                ("gy", "CG Y from foot-half centre (cm)", _f(st.get("cg variation (in y direction)"))),
                ("thr", f"Angle threshold ({ratio * 100:.0f} %)", _f(area * ratio if area else None, 1, "cm²")),
            ]
            self.tables[foot].set_rows(rows)
        comb = b.get("combined") or {}
        dist = b.get("distance") or {}
        self.both.set_rows([
            ("area", "Total contact area (cm²)", _f(comb.get("contact_area_cm2"))),
            ("force", "Total force (N)", _f(comb.get("total_force_N"))),
            ("fore", "Forefoot distance – front ends (cm)", _f(dist.get("forefoot_cm"))),
            ("hind", "Hindfoot distance – back ends (cm)", _f(dist.get("hindfoot_cm"))),
        ])
        notes = ["Drawn from the captured 16 × 16 matrix with the same renderer as the recorded frames, "
                 "so its foot areas are directly comparable with every Spot Marching frame."]
        if b.get("legacy_render"):
            notes = ["Older session without the raw baseline matrix: this is the matplotlib snapshot, decoded with "
                     "its own colour map. Its areas are not exactly comparable with the frames."]
        notes.append("Front / back-end distances here are the static reference; the reported distances come from the "
                     "marching frames (Angle Data).")
        self.note.setText("  ".join(notes))

    def _hover(self, fx, fy, gpos):
        maps = self.maps
        unit = app_settings.pressure_unit()
        ul = app_settings.pressure_unit_label(unit)
        head = "<span style='color:#9fb0c8'>Static baseline</span>"
        if maps is None:
            html = f"{head}<br>no pressure data{adc_line(self.adc, fx, fy, self.adc_threshold)}"
        else:
            px = min(max(int(fx * maps["width"]), 0), maps["width"] - 1)
            py = min(max(int(fy * maps["height"]), 0), maps["height"] - 1)
            side = "left" if px < maps["width"] // 2 else "right"
            if maps["valid"][py, px]:
                reading = (f"<span style='font-size:12pt; font-weight:600'>"
                           f"{P.format_pressure(P.map_value(maps, unit, py, px), unit)} {ul}</span>")
            else:
                reading = f"<span style='font-size:12pt; font-weight:600'>0 {ul}</span> <span style='color:#9fb0c8'>(no contact)</span>"
            html = (f"{head} · {side} foot<br>{reading}{adc_line(self.adc, fx, fy, self.adc_threshold)}"
                    f"<br><span style='color:#9fb0c8'>at ({fx * maps['mat_width_cm']:.1f}, "
                    f"{fy * maps['mat_height_cm']:.1f}) cm on the mat</span>")
        hover_tip(self.image).show_text(gpos, html)


# ============================================================
# ANGLE DATA
# ============================================================

class AngleTab(QWidget):

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.data = None
        self.path = None
        self.records = {"open": {}, "closed": {}}
        self.cache = _LRU(40)
        self._pending = set()
        self._token = 0

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        bar = WrapToolbar()
        # Spot Marching is a single-phase test; eyes-open/closed selection is not applicable.
        self.eye = SegmentedControl([("open", "Spot Marching")], "open")
        self.eye.setVisible(False)
        self.mode = SegmentedControl([("angle", "Angle"), ("distance", "Foot distance")], "angle")
        self.mode.changed.connect(lambda _k: self._refresh_slider(keep=True))
        bar.left_layout.addWidget(self.eye)
        bar.left_layout.addWidget(self.mode)
        bar.left_layout.addStretch(1)
        self.ratio_badge = badge("Threshold –", "neutral")
        self.reanalyse = button("  Re-analyse", icon="refresh", size="sm", icon_size=13,
                                tooltip="Run the Spot Marching analysis again with the threshold from Settings")
        self.reanalyse.clicked.connect(lambda: self.view.reanalyse())
        self.reanalyse.setVisible(False)
        bar.right_layout.addWidget(self.ratio_badge)
        bar.right_layout.addWidget(self.reanalyse)
        lay.addWidget(bar)

        srow = QHBoxLayout()
        srow.setSpacing(8)
        srow.addWidget(label("Valid frames", "secondary"))
        self.prev_btn = button("", icon="chevron-left", variant="ghost", icon_size=16, tooltip="Previous valid frame")
        self.next_btn = button("", icon="chevron-right", variant="ghost", icon_size=16, tooltip="Next valid frame")
        for b in (self.prev_btn, self.next_btn):
            b.setFixedWidth(34)
        self.slider = FrameNumberSlider()
        self.slider.valueChanged.connect(lambda _v: self._show_current())
        self.prev_btn.clicked.connect(lambda: self.slider.setValue(self.slider.value() - 1))
        self.next_btn.clicked.connect(lambda: self.slider.setValue(self.slider.value() + 1))
        srow.addWidget(self.prev_btn)
        srow.addWidget(self.slider, 1)
        srow.addWidget(self.next_btn)
        self.frame_label = label("Frame –", "h3")
        self.frame_label.setMinimumWidth(120)
        self.frame_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        srow.addWidget(self.frame_label)
        lay.addLayout(srow)

        body = QHBoxLayout()
        body.setSpacing(12)
        frame_card = Card("Selected frame", icon="image", padding=8, spacing=4)
        self.image = ImageView(placeholder="No valid frame.")
        self.image.setMinimumSize(360, 360)
        frame_card.add(self.image, 1)
        body.addWidget(frame_card, 3)

        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(10)
        info = Card("This frame", icon="info", padding=12, spacing=6)
        self.phase_label = label("Eyes –", "accent")
        info.add(self.phase_label)
        self.foot_labels = {}
        for foot in ("left", "right"):
            lab = label("", "secondary", wrap=True)
            lab.setTextFormat(Qt.TextFormat.RichText)
            self.foot_labels[foot] = lab
            info.add(lab)
        self.dist_label = label("", "secondary", wrap=True)
        self.dist_label.setTextFormat(Qt.TextFormat.RichText)
        info.add(self.dist_label)
        info.add(label(f"Angle: {G.ANGLE_SIGN_NOTE}. {G.ANGLE_METHOD_NOTE}", "caption", wrap=True))
        sl.addWidget(info)

        stats = Card("Angle statistics (valid measurements of that foot only)", icon="list", padding=10, spacing=6)
        self.table = QTableWidget(10, 3)
        self.table.setHorizontalHeaderLabels(["Foot", "Angle", "Value"])
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        # compact: every row visible, no scroll bars inside the table
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setWordWrap(False)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.verticalHeader().setMinimumSectionSize(20)
        self.table.setFixedHeight(self.table.horizontalHeader().sizeHint().height() + 10 * 24 + 6)
        stats.add(self.table)
        sl.addWidget(stats)
        sl.addStretch(1)

        dist = Card("Distance between the feet – front / back ends (frames where both feet are valid)", icon="ruler", padding=10, spacing=6)
        self.dist_table = KeyValueTable(compact=True)
        dist.add(self.dist_table)
        sl.addWidget(dist)
        sscroll = QScrollArea()
        sscroll.setWidgetResizable(True)
        sscroll.setFrameShape(QFrame.Shape.NoFrame)
        sscroll.setWidget(side)
        sscroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        sscroll.setMinimumWidth(400)
        body.addWidget(sscroll, 2)
        lay.addLayout(body, 1)

    # ------------------------------------------------------------
    def set_data(self, data, path):
        self.data, self.path = data, path
        self.cache.clear()
        self._token += 1
        self.records = {eye: {int(r["frame"]): r for r in data["eyes"][eye]["frames"]} for eye in ("open", "closed")}
        ratio = float(data.get("valid_ratio", 0.85))
        current = app_settings.get("spot_valid_ratio") or ratio
        differs = abs(float(current) - ratio) > 1e-6
        set_badge(self.ratio_badge, f"Threshold {ratio * 100:.0f} % of baseline"
                  + (f"  ·  Settings {float(current) * 100:.0f} %" if differs else ""),
                  "warning" if differs else "neutral")
        self.reanalyse.setVisible(differs)
        self._fill_stats()
        self._refresh_slider()

    def _frames_for(self, eye):
        recs = self.data["eyes"][eye]["frames"] if self.data else []
        if self.mode.value() == "distance":
            return [int(r["frame"]) for r in recs if r.get("distance")]
        return [int(r["frame"]) for r in recs
                if any((r.get(f) or {}).get("valid") and (r[f].get("angle") is not None) for f in ("left", "right"))]

    def _refresh_slider(self, keep=False):
        if not self.data:
            return
        eye = self.eye.value()
        frames = self._frames_for(eye)
        current = self.slider.current_frame() if keep else None
        self.slider.set_frames(frames, keep=current)
        self.prev_btn.setEnabled(bool(frames))
        self.next_btn.setEnabled(bool(frames))
        if not frames:
            self.image.set_image(None)
            what = "both feet reach" if self.mode.value() == "distance" else "a foot reaches"
            self.image.set_placeholder(f"No {EYE_LABEL[eye]} frame where {what} the area threshold.")
            self.frame_label.setText("Frame –")
            self.phase_label.setText(EYE_LABEL[eye])
            for lab in self.foot_labels.values():
                lab.setText("")
            self.dist_label.setText("")
            return
        self._show_current()

    def _show_current(self):
        if not self.data:
            return
        eye = self.eye.value()
        frame = self.slider.current_frame()
        rec = self.records[eye].get(frame) if frame is not None else None
        if rec is None:
            return
        n = len(self.slider.frame_numbers)
        self.frame_label.setText(f"Frame {frame}")
        self.phase_label.setText(f"{EYE_LABEL[eye]}  ·  frame {frame}  ·  t = {_f(rec.get('time_s'), 2)} s  "
                                 f"·  {self.slider.value() + 1} of {n} valid")
        ratio = float(self.data.get("valid_ratio", 0.85))
        for foot in ("left", "right"):
            d = rec.get(foot) or {}
            pct = d.get("area_pct")
            if d.get("valid") and d.get("angle") is not None:
                pts = d.get("points") or {}
                p1, p2 = pts.get("p1") or [None, None], pts.get("p2") or [None, None]
                many = [z for z, key in (("forefoot", "fore_contours"), ("hindfoot", "hind_contours"))
                        if (pts.get(key) or 0) > 1]
                fb = (f" · {' and '.join(many)}: {'two or more contours' if len(many) == 1 else 'several contours'}, "
                      f"lowest used") if many else ""
                text = (f"<b>{foot.title()} Angle: {_signed(d['angle'])}</b> &nbsp; area {_f(pct, 0)} % of baseline"
                        f"<br><span style='color:#8a96a8'>P1 ({_f(p1[0], 1)}, {_f(p1[1], 0)}) · "
                        f"P2 ({_f(p2[0], 1)}, {_f(p2[1], 0)}) px{fb}</span>")
            elif d.get("valid"):
                text = f"<b>{foot.title()} Angle: Not calculated</b> — no forefoot or hindfoot contour"
            else:
                text = (f"<b>{foot.title()} Angle: Not calculated</b> — area {_f(pct, 0)} % &lt; "
                        f"{ratio * 100:.0f} %")
            self.foot_labels[foot].setText(text)
        dist = rec.get("distance")
        if dist:
            extra = ""
            self.dist_label.setText(f"Forefoot distance: <b>{_f(dist.get('forefoot_cm'))} cm</b> &nbsp; "
                                    f"Hindfoot distance: <b>{_f(dist.get('hindfoot_cm'))} cm</b>{extra}")
        else:
            self.dist_label.setText("<span style='color:#8a96a8'>Foot distance: only in frames where both "
                                    "feet are valid.</span>")
        self._render(eye, rec)

    def _render(self, eye, rec):
        mode = self.mode.value()
        key = (eye, int(rec["frame"]), mode)
        img = self.cache.get(key)
        if img is not None:
            self.image.set_image(img)
            return
        if key in self._pending:
            return
        self._pending.add(key)
        token = self._token
        src = os.path.join(self.path, rec["image"])
        ratio = float(self.data.get("valid_ratio", 0.85))

        def work():
            raw = P.read_image(src)
            if raw is None:
                return None
            if mode == "distance":
                drawn = G.draw_distance_overlay(raw, rec, EYE_LABEL[eye], factor=2)
            else:
                drawn = G.draw_angle_overlay(raw, rec, EYE_LABEL[eye], ratio, factor=2)
            return qimage_from_bgr(drawn)

        def done(qimg):
            self._pending.discard(key)
            if token != self._token:
                return
            if qimg is not None:
                self.cache.put(key, qimg)
            cur = self.slider.current_frame()
            if self.eye.value() == eye and cur is not None and int(cur) == key[1] and self.mode.value() == mode:
                self.image.set_image(qimg)
                if qimg is None:
                    self.image.set_placeholder("Frame image not found.")

        workers.run_task(work, on_done=done, on_error=lambda _e: self._pending.discard(key), owner=self)

    def _fill_stats(self):
        t = self.table
        t.clearContents()
        t.clearSpans()
        sm = self.data["summary"]["angle"]
        metrics = (("Average", "avg"), ("Maximum", "max"), ("Minimum", "min"),
                   ("Std. deviation", "sd"), ("Valid frames", "n"))
        for base, foot in ((0, "left"), (5, "right")):
            t.setSpan(base, 0, 5, 1)
            item = QTableWidgetItem(foot.title())
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            t.setItem(base, 0, item)
            for j, (name, key) in enumerate(metrics):
                t.setItem(base + j, 1, QTableWidgetItem(name))
                v = sm[foot]["open"].get(key)
                text = str(v) if key == "n" else (_f(v, 2) + "°" if v is not None else "–")
                it = QTableWidgetItem(text)
                it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)        # v38.5: in the middle of the Value column
                t.setItem(base + j, 2, it)
        ds = self.data["summary"]["distance"]
        rows = []
        for key, name in (("forefoot", "Forefoot"), ("hindfoot", "Hindfoot")):
            d = ds[key]["open"]
            val = "–" if d["mean"] is None else f"{d['mean']:.2f} ± {d['sd']:.2f} cm  (n = {d['n']})"
            rows.append((key, f"{name} – Spot Marching", val))
        self.dist_table.set_rows(rows)


# ============================================================
# AREA PLOT
# ============================================================

class AreaTab(QWidget):

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.data = None
        self.plots = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        bar = WrapToolbar()
        bar.left_layout.addWidget(label("X axis", "secondary"))
        self.xmode = SegmentedControl([("time", "Time (s)"), ("frame", "Frame")], "time")
        self.xmode.changed.connect(lambda _k: self.redraw())
        bar.left_layout.addWidget(self.xmode)
        bar.left_layout.addWidget(label("Same contact area as Mid-Frame Overview (cm²). Dashed: baseline area, "
                                        "dotted: angle threshold.", "caption"))
        bar.left_layout.addStretch(1)
        bar.right_layout.addWidget(label("Wheel: zoom time · drag: pan · Ctrl: both axes", "caption"))
        self.reset_btn = button("  Reset view", icon="center", size="sm", icon_size=14)
        self.reset_btn.clicked.connect(self.reset_view)
        bar.right_layout.addWidget(self.reset_btn)
        lay.addWidget(bar)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        cl = QVBoxLayout(content)
        cl.setContentsMargins(0, 0, 6, 0)
        cl.setSpacing(12)
        for eye in ("open",):
            card = Card("Spot Marching – Foot Area", icon="chart", padding=10, spacing=4)
            canvas = PlotCanvas(figsize=(9, 3.6), pad=0.8, min_size=(420, 340))
            card.add(canvas, 1)
            card.setMinimumHeight(390)
            cursor = BlitCursor(canvas)
            self.plots[eye] = {"canvas": canvas, "cursor": cursor, "ax": None, "x": None, "ylim0": None}
            # same zoom / pan as every other plot: the time axis by default, Ctrl for both,
            # never outside the recorded time range
            self.plots[eye]["zoom"] = ZoomPan(canvas, lambda e=eye: self.plots[e]["ax"], lambda: 1.2, axes="x",
                                              get_bounds=lambda e=eye: {"x": self._x_bounds(e)})
            canvas.mpl_connect("motion_notify_event", lambda e, k=eye: self._motion(e, k))
            canvas.mpl_connect("figure_leave_event", lambda e: hover_tip(self).hide())
            cl.addWidget(card)
        cl.addStretch(1)
        scroll.setWidget(content)
        lay.addWidget(scroll, 1)
        theme.manager().changed.connect(self.redraw)

    def set_data(self, data):
        self.data = data
        self.redraw()

    def redraw(self, *_):
        if not self.data:
            return
        from core import charts
        pal = theme.manager().plot_palette()
        base = self.data["baseline"]["area_cm2"]
        ratio = float(self.data.get("valid_ratio", 0.85))
        xm = self.xmode.value()
        colors = {"left": pal["accent"], "right": RIGHT_COLOR}
        for eye, p in self.plots.items():
            frames = self.data["eyes"][eye]["frames"]
            fig = p["canvas"].figure
            fig.clf()
            fig.set_facecolor(pal["bg"])
            ax = fig.add_subplot(111)
            x = np.asarray([r["time_s"] if xm == "time" else r["frame"] for r in frames], float)
            p["x"] = x
            for foot in ("left", "right"):
                y = np.asarray([(r.get(foot) or {}).get("area_cm2") or 0.0 for r in frames], float)
                ax.plot(x, y, color=colors[foot], linewidth=1.4, label=f"{foot.title()} foot area")
                valid = np.asarray([bool((r.get(foot) or {}).get("valid")) for r in frames])
                if valid.any():
                    ax.scatter(x[valid], y[valid], s=7, color=colors[foot], zorder=3, linewidths=0)
                ax.axhline(base[foot], color=colors[foot], linewidth=0.9, linestyle=(0, (6, 4)), alpha=0.75)
                ax.axhline(base[foot] * ratio, color=colors[foot], linewidth=0.9, linestyle=(0, (1.5, 3)), alpha=0.9)
            charts.style_axes(ax, pal, title="Spot Marching – Foot Area",
                              xlabel="Time (s)" if xm == "time" else "Frame", ylabel="Foot Area (cm²)")
            ymax = max([base["left"], base["right"]] + [
                (r.get(f) or {}).get("area_cm2") or 0 for r in frames for f in ("left", "right")]) * 1.15
            ax.set_ylim(0, max(ymax, 1.0))
            p["ylim0"] = (0, max(ymax, 1.0))
            if len(x):
                ax.set_xlim(*self._x_bounds(eye))
            charts.style_legend(ax, pal, loc="lower right", size=8, ncol=2)
            p["ax"] = ax
            p["cursor"].reset([ax], pal["fg"])
            p["canvas"].set_background(pal["bg"])
            p["canvas"].request_layout()

    def _x_bounds(self, eye):
        x = self.plots[eye].get("x")
        if x is None or not len(x):
            return (0.0, 1.0)
        return (float(x.min()), float(max(x.max(), x.min() + 1e-6)))

    def reset_view(self):
        for eye, p in self.plots.items():
            ax = p.get("ax")
            if ax is None:
                continue
            ax.set_xlim(*self._x_bounds(eye))
            if p.get("ylim0"):
                ax.set_ylim(*p["ylim0"])
            p["canvas"].draw_idle()

    def _motion(self, event, eye):
        p = self.plots[eye]
        if self.data is None or event.inaxes is not p["ax"] or event.xdata is None or p["x"] is None or not len(p["x"]):
            p["cursor"].move(None)
            hover_tip(self).hide()
            return
        i = int(np.argmin(np.abs(p["x"] - event.xdata)))
        r = self.data["eyes"][eye]["frames"][i]
        p["cursor"].move(float(p["x"][i]))
        ratio = float(self.data.get("valid_ratio", 0.85))
        lines = [f"<b>Spot Marching · frame {r['frame']}</b> · t = {r['time_s']:.2f} s"]
        for foot in ("left", "right"):
            d = r.get(foot) or {}
            ok = "valid" if d.get("valid") else f"&lt; {ratio * 100:.0f} %"
            lines.append(f"{foot.title()}: {_f(d.get('area_cm2'), 1)} cm² ({_f(d.get('area_pct'), 0)} %, {ok})")
        canvas = p["canvas"]
        dpr = canvas.devicePixelRatioF() or 1.0
        local = QPoint(int(event.x / dpr), int(canvas.height() - event.y / dpr))
        hover_tip(canvas).show_text(canvas.mapToGlobal(local), "<br>".join(lines))


# ============================================================
# VIEW
# ============================================================

class SpotMarchingView(QWidget):
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.path = None
        self.data = None
        self.files = None
        self.stats_cache = {}
        self.report_frames = {}
        self.feet_cache = {}
        self._token = 0
        self._loading = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.main = QTabWidget()
        self.main.setDocumentMode(True)
        lay.addWidget(self.main)

        # ---------------- Spot Marching main tab ----------------
        self.spot_stack = QStackedWidget()
        self.loading = LoadingPanel("Loading Spot Marching session…", with_progress=True)
        self.spot_stack.addWidget(self.loading)
        self.error = EmptyState("alert", "Could not load this Spot Marching session", "")
        self.spot_stack.addWidget(self.error)
        self.spot_tabs = QTabWidget()
        self.spot_tabs.setDocumentMode(True)
        self.static_tab = StaticTab(self)
        self.angle_tab = AngleTab(self)
        self.area_tab = AreaTab(self)
        self.mid_overview = OverviewTab(self)
        for w, text in ((self.static_tab, "Static"), (self.angle_tab, "Angle Data"),
                        (self.area_tab, "Area Plot"), (self.mid_overview, "Mid-Frame Overview")):
            self.spot_tabs.addTab(w, text)
        self.spot_stack.addWidget(self.spot_tabs)
        self.spot_tabs.currentChanged.connect(self._spot_tab_changed)
        self.main.addTab(self.spot_stack, "Spot Marching")

        # ---------------- Postural main tab ----------------
        self.postural_stack = QStackedWidget()
        self.postural = PosturalView(page)
        self.no_postural = EmptyState("posture", "No Postural test in this session",
                                      "The operator chose not to continue with the Postural test after Spot Marching.")
        self.postural_stack.addWidget(self.postural)
        self.postural_stack.addWidget(self.no_postural)
        self.main.addTab(self.postural_stack, "Postural")

        self.main.currentChanged.connect(lambda _i: hide_hover_tips())
        theme.manager().changed.connect(self._refresh_icons)
        self._refresh_icons()

    def _refresh_icons(self):
        m = theme.manager()
        self.main.setTabIcon(0, icons.get("activity", m.t.text2, 16, checked_color=m.accent_text))
        self.main.setTabIcon(1, icons.get("posture", m.t.text2, 16, checked_color=m.accent_text))
        for i, name in enumerate(("footprint", "target", "chart", "grid")):
            self.spot_tabs.setTabIcon(i, icons.get(name, m.t.text2, 16, checked_color=m.accent_text))

    def _spot_tab_changed(self, index):
        hide_hover_tips()
        if self.spot_tabs.widget(index) is self.mid_overview:
            self.mid_overview.ensure_built()

    # ------------------------------------------------------------
    def load(self, path, reanalyse=False):
        if not reanalyse and self._loading == path:
            return                                     # the same session is already being opened
        self._loading = path
        self._token += 1
        token = self._token
        self.path = path
        self.data = None
        self.stats_cache = self.page.stats_cache_for(path)
        self.feet_cache = {}
        self.report_frames = {}
        self.mid_overview.set_session(None)
        self.loading.title.setText("Re-analysing Spot Marching…" if reanalyse else "Loading Spot Marching session…")
        self.loading.set_progress(0, 1, "")
        self.spot_stack.setCurrentWidget(self.loading)

        def work(progress=None):
            import spot_marching_module as SM
            if reanalyse:
                data = SM.analyze_session(path, progress=progress)
            else:                                      # legacy session: analysed once, then read from disk
                data = SM.load_or_analyze(path, progress=progress)
            files = S.load_spot_overview_files(path)
            b = S.find_spot_baseline(path)
            images = {k: load_qimage(b.get(k), 1400) for k in ("render", "cop", "cop4q", "max")}
            base_img = os.path.join(path, data["baseline"]["image"])
            maps = P.compute_pressure_maps(base_img, data.get("weight_kg") or 1.0,
                                           colormap=data["baseline"].get("colormap", "opencv"))
            from core import render as RND
            adc = RND.read_adc_csv(b["adc"]) if b.get("adc") else None          # raw baseline matrix (hover)
            return data, files, images, (maps, adc, RND.session_adc_threshold(path))

        def progress(done, total, text=""):
            if token == self._token:
                self.loading.set_progress(done, max(total, 1), f"{text}  {done} / {total}" if text else None)

        def done(result):
            if token != self._token:
                return
            self._loading = None
            data, files, images, (maps, adc, adc_threshold) = result
            self.data, self.files = data, files
            self.static_tab.set_data(data, images, maps, adc=adc, adc_threshold=adc_threshold)
            self.angle_tab.set_data(data, path)
            self.area_tab.set_data(data)
            self.mid_overview.set_session(files)
            if self.spot_tabs.currentWidget() is self.mid_overview:
                self.mid_overview.ensure_built()
            self.spot_stack.setCurrentWidget(self.spot_tabs)

        def failed(err):
            if token != self._token:
                return
            self._loading = None
            self.error.set(text=str(err))
            self.spot_stack.setCurrentWidget(self.error)

        workers.run_task(work, on_done=done, on_error=failed, on_progress=progress, owner=self)

        postural_path = S.spot_postural_path(path)
        if postural_path:
            self.postural_stack.setCurrentWidget(self.postural)
            self.postural.load(postural_path)
        else:
            self.postural_stack.setCurrentWidget(self.no_postural)

    def reanalyse(self):
        if self.path:
            self.load(self.path, reanalyse=True)

    def report_payload(self):
        if not self.path or self.data is None:
            return None
        info = S.read_session_info(self.path)
        postural = None
        if S.spot_postural_path(self.path) and self.postural.files is not None:
            postural = self.postural.report_payload()
        return {
            "kind": "spot_marching",
            "path": self.path,
            "subject": info.get("name") or (self.page.current.patient if self.page.current else None),
            "timestamp": os.path.basename(self.path),
            "spot": self.data,
            "info": info,
            "weight_kg": info.get("weight_kg") or self.data.get("weight_kg"),
            "postural": postural,
        }

    def unit_changed(self):
        self.static_tab.render_tables()
        self.mid_overview.unit_changed()
        self.postural.unit_changed()

    def shutdown(self):
        self.postural.shutdown()
