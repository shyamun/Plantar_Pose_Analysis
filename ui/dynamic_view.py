"""
ui/dynamic_view.py - Data Retrieval view of a saved Dynamic (walking) session (v37).

    Static                  the static stance at the start of the test: Heatmap / COP / COP 4Q / MAX / Angle
                            pictures, each foot's values (area, force, share of the body weight, pressures,
                            angle, arch index, quadrants) and both feet together
    Angle & Foot Distance   frame by frame (slider over the frames that have a value, actual frame numbers):
                            the angle of each foot that is flat on the mat in that frame, measured on that
                            frame, and in double-support frames the distance between the feet
    Video                   the recorded walk: play / pause, frame stepping, speed, overlays
    Area (L / R)            contact area of the left and the right foot over time, in one plot
    Pressure (L / R)        average / maximum pressure or force of each foot over time, in one plot
    Mid-Frame Overview      any frame of the walk: Frame / COP / COP 4Q / MAX pictures and the frame's values
                            (Static Info) as in Spot Marching; hover = pressure and ADC at the pointer
    Info                    walking speed, cadence, distance between the feet across (step width), angle of
                            each foot, left -> left and right -> right (stride), step length, arch index -
                            measured, and for the Demo Mat the values the walker picked next to them; the
                            walkway diagram (select a step) and one row per footprint

Why Info has no frame slider: speed, step width, foot angle and stride belong to steps (footprints), not to
single frames - a frame slider would show the same value for the ~10 frames of one footprint and nothing
between footprints. Info therefore selects steps; the frame slider is in Angle & Foot Distance and
Mid-Frame Overview, where the values do change from frame to frame.

Everything comes from the session folder (raw/ + analysis/); see dynamic_frames.load_session. Sessions
saved before v37 are analysed again in memory when opened (nothing is written) and have no static stance.
"""

import os

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout,
                               QHeaderView, QScrollArea, QSlider, QStackedWidget, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

import app_settings
import dynamic_frames as F
import dynamic_gait as G
from ui import icons, theme, workers
from ui.plotting import BlitCursor, PlotCanvas, ZoomPan
from ui.spot_marching_view import FrameNumberSlider, _LRU
from ui.video_player import open_externally
from ui.widgets import (Card, EmptyState, ImageView, KeyValueTable, LoadingPanel, SegmentedControl, StatTile,
                        ToggleSwitch, WrapToolbar, badge, button, hide_hover_tips, hover_tip, label,
                        qimage_from_bgr, set_badge)

try:
    import cv2
except ImportError:                # pragma: no cover
    cv2 = None

SIDES = ("left", "right")
SIDE_NAME = {"left": "Left", "right": "Right"}
MUTED = "#9fb0c8"


# ============================================================
# formatting / units / settings
# ============================================================

def _fmt(v, digits=2, unit=""):
    if v is None or v == "":
        return "–"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{v}{(' ' + unit) if unit else ''}"
    try:
        v = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not np.isfinite(v):
        return "–"
    return f"{v:.{digits}f}{(' ' + unit) if unit else ''}"


def _signed(v, d=1):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "–"
    return f"{v:+.{d}f}°" if np.isfinite(v) else "–"


def _xy(p, d=1):
    if not p or p[0] is None:
        return "–"
    return f"{float(p[0]):.{d}f}, {float(p[1]):.{d}f}"


def _ms(block, d=1, unit=""):
    """'mean ± SD unit (n = k)' of a {n, mean, sd} block."""
    if not block or block.get("mean") is None:
        return "–"
    u = f" {unit}" if unit else ""
    if (block.get("n") or 0) < 2:
        return f"{block['mean']:.{d}f}{u}  (n = {block.get('n', 1)})"
    return f"{block['mean']:.{d}f} ± {block['sd']:.{d}f}{u}  (n = {block['n']})"


def _unit():
    unit = app_settings.pressure_unit()
    return unit if unit in ("N/m2", "kPa", "g/cm2") else "kPa"


def _unit_label(unit=None):
    return app_settings.pressure_unit_label(unit or _unit())


def _pressure(v_kpa, unit=None):
    """kPa -> the pressure unit of Settings (1.3: N/m², kPa or g/cm²)."""
    if v_kpa is None:
        return None
    unit = unit or _unit()
    if unit == "N/m2":
        return float(v_kpa) * 1000.0
    return float(v_kpa) * F.KPA_TO_GCM2 if unit == "g/cm2" else float(v_kpa)


def _pdec(unit=None):
    """Decimals of a pressure shown in `unit` (N/m² whole numbers)."""
    return 0 if (unit or _unit()) == "N/m2" else 1


def _tag(side, track):
    return ("L" if side == "left" else "R" if side == "right" else "?") + str(track)


def _hex_bgr(value, fallback):
    try:
        v = str(value).strip().lstrip("#")
        if len(v) == 6:
            return (int(v[4:6], 16), int(v[2:4], 16), int(v[0:2], 16))
    except (TypeError, ValueError):
        pass
    return fallback


def picture_style():
    """Settings that change how the Dynamic pictures are drawn: Remove background (global switch or the
    Dynamic one, colour-level threshold 0..255) and the Dynamic point colour (Point 1 / Point 2)."""
    glob = bool(app_settings.get("remove_background"))
    on = glob or bool(app_settings.get("dynamic_remove_background"))
    try:
        thr = float(app_settings.get("remove_background_threshold" if glob else "dynamic_remove_background_threshold", 50))
    except (TypeError, ValueError):
        thr = 50.0
    return {"white_level": thr if on and thr > 0 else None,
            "point": _hex_bgr(app_settings.get("dynamic_point_color"), F.GREEN)}


def pressure_hover(pic, fx, fy, n_per_adc, contact, head):
    """Hover tip: pressure of the sensor cell under the pointer (its raw ADC x the session's N-per-ADC
    calibration / cell area), the ADC value and the position on the mat."""
    unit = _unit()
    ul = _unit_label(unit)
    r, c, adc = pic.cell_at(fx, fy)
    x, y = pic.cm(fx, fy)
    on = bool(contact[r, c]) if contact is not None else adc > 0
    if on and n_per_adc:
        kpa = n_per_adc * adc / (pic.ch * pic.cw) * F.KPA_PER_N_CM2
        reading = f"<span style='font-size:12pt; font-weight:600'>{_pressure(kpa, unit):.{_pdec(unit)}f} {ul}</span>"
    elif on:
        reading = f"<span style='color:{MUTED}'>no pressure calibration (no body weight)</span>"
    else:
        reading = (f"<span style='font-size:12pt; font-weight:600'>0 {ul}</span> "
                   f"<span style='color:{MUTED}'>(no contact)</span>")
    return (f"{head}<br>{reading}<br><span style='color:{MUTED}'>ADC</span> "
            f"<span style='font-weight:600'>{adc:.0f}</span>"
            f"<span style='color:{MUTED}'> (sensor cell row {r + 1}, column {c + 1})</span>"
            f"<br><span style='color:{MUTED}'>at ({x:.1f}, {y:.1f}) cm on the mat</span>")


def load_dynamic_session(folder, progress=None):
    """v35-v36 name kept for scripts / tests: dynamic_frames.load_session + the v36 key "analysis"."""
    data = F.load_session(folder, progress)
    data["analysis"] = data.get("result")
    return data


def _scroll(widget, min_width=None):
    sc = QScrollArea()
    sc.setWidgetResizable(True)
    sc.setFrameShape(QFrame.Shape.NoFrame)
    sc.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    sc.setWidget(widget)
    if min_width:
        sc.setMinimumWidth(min_width)
    return sc


def _table(headers, rows=0):
    t = QTableWidget(rows, len(headers))
    t.setHorizontalHeaderLabels(headers)
    t.verticalHeader().setVisible(False)
    t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    t.setAlternatingRowColors(True)
    t.setWordWrap(False)
    t.verticalHeader().setDefaultSectionSize(24)
    t.verticalHeader().setMinimumSectionSize(20)
    return t


def _item(text, align=Qt.AlignmentFlag.AlignCenter):
    it = QTableWidgetItem(text)
    it.setTextAlignment(align | Qt.AlignmentFlag.AlignVCenter)
    return it


def _fit_height(t, rows):
    t.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    t.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    t.setFixedHeight(t.horizontalHeader().sizeHint().height() + rows * 24 + 6)


def _show_plot_tip(canvas, event, html):
    dpr = canvas.devicePixelRatioF() or 1.0
    local = QPoint(int(event.x / dpr), int(canvas.height() - event.y / dpr))
    hover_tip(canvas).show_text(canvas.mapToGlobal(local), html)


# ============================================================
# pictures of the walk's frames
# ============================================================

class FrameImages:
    """Pictures of the recorded frames, drawn on demand from the RAW frames with the overlays of
    dynamic_frames (LRU caches). view "feet": the full mat width and at least 60 cm around the footprints
    on the mat in that frame (12 px/cm); view "mat": the whole mat (6 px/cm)."""

    FEET_WINDOW_CM = 60.0

    def __init__(self, data):
        self.frames = data.get("frames")
        self.result = data.get("result")
        self.labels = data.get("labels")
        fd = data.get("frames_data") or {}
        self.records = fd.get("frames") or []
        self.n_per_adc = float((fd.get("calibration") or {}).get("n_per_adc") or 0.0)
        self.mat = self.result["mat"] if self.result else None
        self.tracks = {t["track"]: t for t in (self.result or {}).get("tracks", [])}
        self.vmax = float(data.get("vmax") or 200.0)
        self.style = picture_style()
        self.pics = _LRU(24)
        self.images = _LRU(120)

    def available(self):
        return (self.frames is not None and self.mat is not None and self.labels is not None
                and len(self.records) == len(self.frames))

    def restyle(self):
        self.style = picture_style()
        self.pics.clear()
        self.images.clear()

    def unit_changed(self):
        for key in [k for k in self.images if k[1] == "max"]:
            self.images.pop(key, None)

    def _footprint_points(self, k):
        ids = [int(i) for i in np.unique(self.labels[k]) if i > 0]
        pts = []
        for i in ids:
            for r, c in (self.tracks.get(i, {}).get("union_cells") or [])[::5]:
                pts.append([(c + 0.5) * self.mat["cell_width_cm"], (r + 0.5) * self.mat["cell_height_cm"]])
        if not pts:
            cy = self.records[k].get("centre_y_cm") if self.records else None
            pts = [[self.mat["width_cm"] / 2.0, self.mat["length_cm"] / 2.0 if cy is None else cy]]
        return pts

    def picture(self, k, view="feet"):
        """view "feet": full mat width, >= 60 cm around the footprints on the mat (12 px/cm); "foot": just
        those footprints (>= 30 x 40 cm, 14 px/cm - the Angle pictures); "mat": the whole mat (6 px/cm)."""
        key = (int(k), view)
        pic = self.pics.get(key)
        if pic is None:
            wl = self.style["white_level"]
            if view == "mat":
                pic = F.Picture(self.frames[k], self.vmax, self.mat, px_per_cm=6, white_level=wl)
            elif view == "foot":
                rows, cols = F.bbox_rows_cols(self._footprint_points(k), self.mat, margin_cm=4.0, min_w_cm=30.0,
                                              min_h_cm=40.0)
                pic = F.Picture(self.frames[k], self.vmax, self.mat, rows, cols, px_per_cm=14, white_level=wl)
            else:
                rows, _c = F.bbox_rows_cols(self._footprint_points(k), self.mat, margin_cm=4.0, min_w_cm=1.0,
                                            min_h_cm=self.FEET_WINDOW_CM)
                pic = F.Picture(self.frames[k], self.vmax, self.mat, rows, (0, self.mat["cols"] - 1), px_per_cm=12,
                                white_level=wl)
            self.pics.put(key, pic)
        return pic

    def image(self, k, kind, view="feet"):
        """QImage of frame k: kind = frame / cop / cop4q / max / angle / distance."""
        k = int(k)
        key = (k, kind, view, _unit() if kind == "max" else "")
        img = self.images.get(key)
        if img is not None:
            return img
        pic = self.picture(k, view)
        rec = self.records[k]
        if kind == "cop":
            arr = F.draw_cop(pic, rec, self.records, self.tracks)
        elif kind == "cop4q":
            arr = F.draw_cop4q(pic, F.footprint_masks_at(self.labels[k], rec), self.frames[k], self.mat, self.tracks,
                               self.n_per_adc)
        elif kind == "max":
            arr = F.draw_max(pic, rec, self.records, _unit())
        elif kind == "angle":
            arr = F.draw_angle(pic, rec, point_bgr=self.style["point"])
        elif kind == "distance":
            arr = F.draw_distance(pic, rec, tracks=self.tracks, mat=self.mat)
        else:
            arr = pic.img
        img = qimage_from_bgr(arr)
        self.images.put(key, img)
        return img

    def contact(self, k):
        return self.labels[int(k)] > 0


# ============================================================
# STATIC
# ============================================================

class StaticTab(QWidget):
    """The static stance at the start of the Dynamic test."""

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.data = None
        self.pic = None
        self.images = {}
        self.contact = None
        self.n_per_adc = 0.0
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack)
        self.empty = EmptyState("footprint", "No static stance in this session",
                                "Sessions recorded before v37 start directly with the walk. From v37 the Dynamic "
                                "test starts standing still on the mat; that stance is shown here.")
        self.stack.addWidget(self.empty)

        page = QWidget()
        lay = QHBoxLayout(page)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        left = Card("Static stance – start of the test", icon="footprint", padding=12, spacing=8)
        self.selector = SegmentedControl(list(F.STATIC_IMAGES), "heatmap")
        self.selector.changed.connect(lambda _k: self._show_image())
        left.actions.addWidget(self.selector)
        self.image = ImageView(placeholder="–")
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
        for side in SIDES:
            card = Card(f"{SIDE_NAME[side]} foot", icon="footprint", padding=12, spacing=6)
            t = KeyValueTable(compact=True)
            card.add(t)
            self.tables[side] = t
            rl.addWidget(card)
        both = Card("Both feet", icon="ruler", padding=12, spacing=6)
        self.both = KeyValueTable(compact=True)
        both.add(self.both)
        rl.addWidget(both)
        rl.addStretch(1)
        lay.addWidget(_scroll(right, 340), 2)
        self.stack.addWidget(page)
        self.page = page

    def set_data(self, data):
        self.data = data
        static, frame = data.get("static"), data.get("static_frame")
        self.pic, self.images = None, {}
        if not static or frame is None or not static.get("feet"):
            self.stack.setCurrentWidget(self.empty)
            return
        self.n_per_adc = float((static.get("calibration") or {}).get("n_per_adc") or 0.0)
        mat = static["mat"]
        self.contact = np.zeros((mat["rows"], mat["cols"]), dtype=bool)
        for f in static["feet"].values():
            for r, c in f.get("cells", []):
                self.contact[r, c] = True
        self.stack.setCurrentWidget(self.page)
        self.render()

    def render(self):
        """(Re)draw the pictures (pressure unit / background settings) and the tables."""
        if not self.data or not self.data.get("static") or self.data.get("static_frame") is None:
            return
        st = picture_style()
        try:
            self.pic, arrs = F.static_pictures(self.data["static_frame"], self.data["static"],
                                               white_level=st["white_level"], point_bgr=st["point"], unit=_unit())
        except Exception as exc:                       # pictures only - the values are still shown
            self.pic, arrs = None, {}
            self.note.setText(f"The pictures could not be drawn: {exc}")
        self.images = {k: qimage_from_bgr(v) for k, v in arrs.items()}
        self._show_image()
        self.render_tables()

    def _show_image(self):
        img = self.images.get(self.selector.value() or "heatmap")
        self.image.set_image(img)
        if img is None:
            self.image.set_placeholder("Picture not available.")

    def render_tables(self):
        static = (self.data or {}).get("static")
        if not static:
            return
        unit = _unit()
        ul = _unit_label(unit)
        feet = static.get("feet") or {}
        for side in SIDES:
            f = feet.get(side)
            if not f:
                self.tables[side].set_rows([("none", "Not found in the static frame", "–")])
                continue
            q = f.get("quadrants") or {}
            rows = [
                ("area", "Contact area (cm²)", _fmt(f.get("area_cm2"), 1)),
                ("force", "Force (N)", _fmt(f.get("force_N"), 1)),
                ("share", "Share of the body weight (%)", _fmt(f.get("share_pct"), 1)),
                ("avg", f"Average pressure ({ul})", _fmt(_pressure(f.get("avg_kpa"), unit), _pdec(unit))),
                ("max", f"Maximum pressure ({ul})", _fmt(_pressure(f.get("max_kpa"), unit), _pdec(unit))),
                ("ang", "Foot angle (+ toe-out)", _signed(f.get("fpa_deg"))),
                ("arch", "Arch index", f"{_fmt(f.get('arch_index'), 3)}  ({f.get('arch_class') or '–'})"),
                ("len", "Foot length (cm)", _fmt(f.get("length_cm"), 1)),
                ("wid", "Foot width (cm)", _fmt(f.get("width_cm"), 1)),
                ("cop", "COP x, y (cm)", _xy(f.get("cop"))),
                ("heel", "Heel point x, y (cm)", _xy(f.get("heel"))),
            ]
            for key, name in F.QUADRANTS:
                rows.append((key, f"{name} (% of this foot)", _fmt((q.get(key) or {}).get("share_pct"), 1)))
            self.tables[side].set_rows(rows)
        b = static.get("both") or {}
        cal = static.get("calibration") or {}
        rows = [
            ("area", "Total contact area (cm²)", _fmt(b.get("area_cm2"), 1)),
            ("force", "Total force (N)", _fmt(b.get("force_N"), 1)),
            ("avg", f"Average pressure ({ul})", _fmt(_pressure(b.get("avg_kpa"), unit), _pdec(unit))),
            ("max", f"Maximum pressure ({ul})", _fmt(_pressure(b.get("max_kpa"), unit), _pdec(unit))),
            ("cop", "COP x, y (cm)", _xy(b.get("cop"))),
            ("across", "Heel points across (cm)", _fmt(b.get("heel_distance_across_cm"), 1)),
            ("along", "Heel points along (cm)", _fmt(b.get("heel_distance_along_cm"), 1)),
            ("cal", "Calibration (N per ADC count)", _fmt(cal.get("n_per_adc"), 5)),
        ]
        self.both.set_rows(rows)
        notes = ["The test starts standing still on both feet. Left = the foot at the smaller x (the walker's "
                 "left), found as contact regions - the mat is not split into halves.",
                 "Calibration: the feet carry the body weight, so N per ADC count = body weight × g / ADC sum of the "
                 "contact cells. The whole walk uses this factor (velostat is not linear: a body-weight scaling, "
                 "not a calibrated pressure).",
                 "Angle and arch index: the same methods as the walk (Spot Marching contours; Cavanagh-Rodgers "
                 "without the distal 20 %)."]
        notes += static.get("warnings") or []
        self.note.setText("  ".join(notes))

    def _hover(self, fx, fy, gpos):
        if self.pic is None:
            return
        head = f"<span style='color:{MUTED}'>Static stance</span>"
        hover_tip(self.image).show_text(gpos, pressure_hover(self.pic, fx, fy, self.n_per_adc, self.contact, head))


# ============================================================
# ANGLE & FOOT DISTANCE
# ============================================================

class AngleTab(QWidget):
    """Frame by frame: the angle of each foot that is flat on the mat, the distance between the feet in
    double support."""

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.data = None
        self.images = None
        self.records = []
        self.tracks = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)

        bar = WrapToolbar()
        self.mode = SegmentedControl([("angle", "Angle"), ("distance", "Foot distance")], "angle")
        self.mode.changed.connect(lambda _k: self._refresh_slider(keep=True))
        bar.left_layout.addWidget(self.mode)
        bar.left_layout.addStretch(1)
        self.ratio_badge = badge("Foot flat ≥ 95 %", "neutral")
        bar.right_layout.addWidget(self.ratio_badge)
        lay.addWidget(bar)

        srow = QHBoxLayout()
        srow.setSpacing(8)
        self.slider_caption = label("Frames", "secondary")
        srow.addWidget(self.slider_caption)
        self.prev_btn = button("", icon="chevron-left", variant="ghost", icon_size=16, tooltip="Previous frame with a value")
        self.next_btn = button("", icon="chevron-right", variant="ghost", icon_size=16, tooltip="Next frame with a value")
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
        self.image = ImageView(placeholder="No frame with a value.")
        self.image.setMinimumSize(320, 360)
        self.image.setCursor(Qt.CursorShape.CrossCursor)
        self.image.hovered.connect(self._hover)
        self.image.left.connect(lambda: hover_tip(self.image).hide())
        frame_card.add(self.image, 1)
        body.addWidget(frame_card, 3)

        side = QWidget()
        sl = QVBoxLayout(side)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(10)
        info = Card("This frame", icon="info", padding=12, spacing=6)
        self.time_label = label("–", "accent")
        info.add(self.time_label)
        self.foot_labels = {}
        for s in SIDES:
            lab = label("", "secondary", wrap=True)
            lab.setTextFormat(Qt.TextFormat.RichText)
            self.foot_labels[s] = lab
            info.add(lab)
        self.dist_label = label("", "secondary", wrap=True)
        self.dist_label.setTextFormat(Qt.TextFormat.RichText)
        info.add(self.dist_label)
        sl.addWidget(info)

        stats = Card("Angle statistics – frames where the foot is flat", icon="list", padding=10, spacing=6)
        self.table = _table(["Foot", "Angle", "Value"], 12)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.setAlternatingRowColors(False)
        _fit_height(self.table, 12)
        stats.add(self.table)
        sl.addWidget(stats)
        dist = Card("Distance between the feet – double-support frames", icon="ruler", padding=10, spacing=6)
        self.dist_table = KeyValueTable(compact=True)
        dist.add(self.dist_table)
        sl.addWidget(dist)
        self.method_note = label("", "caption", wrap=True)
        sl.addWidget(self.method_note)
        sl.addStretch(1)
        body.addWidget(_scroll(side, 400), 2)
        lay.addLayout(body, 1)

    # ------------------------------------------------------------
    def set_data(self, data, images):
        self.data, self.images = data, images
        fd = data.get("frames_data") or {}
        self.records = fd.get("frames") or []
        self.tracks = {t["track"]: t for t in (data.get("result") or {}).get("tracks", [])}
        ratio = float(fd.get("valid_ratio", F.VALID_RATIO))
        set_badge(self.ratio_badge, f"Foot flat: area ≥ {ratio * 100:.0f} % of the footprint", "neutral")
        self.method_note.setText(
            f"Angle of a foot in a frame: measured on that frame - the Spot Marching method (forefoot / hindfoot "
            f"contours at half of the zone's peak pressure, Point 1 / Point 2 = their centres) in the toe-end / "
            f"heel-end 40 % of the whole footprint, only while the foot is flat (area ≥ {ratio * 100:.0f} % of that "
            f"footprint's largest). Landing and push-off frames are left out: the load then rolls from the heel to "
            f"the big toe and the contours follow the load, not the foot. 0° = along the mat, + = toe-out for both "
            f"feet. Footprint angle = the same method on the whole footprint (Info).  Distance between the feet: in "
            f"frames where both feet are on the mat, heel point to heel point of the two footprints (across = step "
            f"width, along = step length) - the back foot's heel has already lifted, so its footprint's heel point "
            f"is used.")
        self._fill_stats()
        self._refresh_slider()

    def _frames_for(self):
        if self.mode.value() == "distance":
            return [int(r["frame"]) for r in self.records if r.get("distance")]
        return [int(r["frame"]) for r in self.records
                if any((r.get(s) or {}).get("angle") is not None for s in SIDES)]

    def _refresh_slider(self, keep=False):
        if self.data is None:
            return
        frames = self._frames_for()
        current = self.slider.current_frame() if keep else None
        self.slider.set_frames(frames, keep=current)
        self.prev_btn.setEnabled(bool(frames))
        self.next_btn.setEnabled(bool(frames))
        dist = self.mode.value() == "distance"
        self.slider_caption.setText("Double-support frames" if dist else "Frames with a foot flat")
        if not frames or self.images is None or not self.images.available():
            self.image.set_image(None)
            self.image.set_placeholder("No frame where both feet are on the mat." if dist else
                                       "No frame where a foot is flat on the mat.")
            self.frame_label.setText("Frame –")
            self.time_label.setText("–")
            for lab in self.foot_labels.values():
                lab.setText("")
            self.dist_label.setText("")
            return
        self._show_current()

    def _show_current(self):
        if self.data is None or not self.records:
            return
        k = self.slider.current_frame()
        if k is None or k >= len(self.records):
            return
        rec = self.records[k]
        n = len(self.slider.frame_numbers)
        self.frame_label.setText(f"Frame {k}")
        self.time_label.setText(f"frame {k}  ·  t = {_fmt(rec.get('time_s'), 2)} s  ·  {self.slider.value() + 1} of {n}")
        ratio = float((self.data.get("frames_data") or {}).get("valid_ratio", F.VALID_RATIO))
        for s in SIDES:
            m = rec.get(s)
            if not m:
                self.foot_labels[s].setText(f"<b>{SIDE_NAME[s]}:</b> not on the mat")
                continue
            tr = self.tracks.get(m["track"], {})
            fp = G.fpa_deg(s, tr["axis_angle_deg"]) if tr.get("axis_angle_deg") is not None else None
            tag = _tag(s, m["track"])
            if m.get("angle") is not None:
                text = (f"<b>{SIDE_NAME[s]} angle: {_signed(m['angle'])}</b> &nbsp;(this frame, {tag})"
                        f"<br><span style='color:#8a96a8'>footprint angle {_signed(fp)} · area "
                        f"{_fmt(m.get('area_pct'), 0)} % of the footprint</span>")
            elif m.get("valid"):
                text = (f"<b>{SIDE_NAME[s]} ({tag}):</b> flat, but no forefoot or hindfoot contour"
                        f"<br><span style='color:#8a96a8'>footprint angle {_signed(fp)}</span>")
            else:
                text = (f"<b>{SIDE_NAME[s]} ({tag}):</b> not flat in this frame – area {_fmt(m.get('area_pct'), 0)} % "
                        f"&lt; {ratio * 100:.0f} %<br><span style='color:#8a96a8'>footprint angle {_signed(fp)}</span>")
            self.foot_labels[s].setText(text)
        d = rec.get("distance")
        if d:
            tags = f"{_tag('left', rec['left']['track'])} – {_tag('right', rec['right']['track'])}"
            self.dist_label.setText(f"Distance between the feet ({tags}):<br><b>across {_fmt(d['across_cm'], 1)} cm</b>"
                                    f" (step width) &nbsp; <b>along {_fmt(d['along_cm'], 1)} cm</b> (step length)"
                                    f" &nbsp; straight {_fmt(d['straight_cm'], 1)} cm")
        else:
            self.dist_label.setText("<span style='color:#8a96a8'>Distance between the feet: only in frames where "
                                    "both feet are on the mat (double support).</span>")
        kind = "distance" if self.mode.value() == "distance" else "angle"
        try:
            self.image.set_image(self.images.image(k, kind, self._view()))
        except Exception as exc:                          # a picture must never break the tab
            self.image.set_image(None)
            self.image.set_placeholder(f"Could not draw the frame: {exc}")

    def _fill_stats(self):
        t = self.table
        t.clearContents()
        t.clearSpans()
        fd = self.data.get("frames_data") or {}
        sm = (fd.get("summary") or {}).get("angle") or {}
        steps = (self.data.get("result") or {}).get("steps") or []
        metrics = (("Average", "mean"), ("Maximum", "max"), ("Minimum", "min"), ("Std. deviation", "sd"),
                   ("Frames (foot flat)", "n"), ("Footprint angle", "fp"))
        for base, s in ((0, "left"), (6, "right")):
            t.setSpan(base, 0, 6, 1)
            t.setItem(base, 0, _item(SIDE_NAME[s]))
            st = sm.get(s) or {}
            fps = [x["fpa_deg"] for x in steps if x.get("side") == s and x.get("valid") and x.get("fpa_deg") is not None]
            for j, (name, key) in enumerate(metrics):
                t.setItem(base + j, 1, _item(name, Qt.AlignmentFlag.AlignLeft))
                if key == "n":
                    text = str(st.get("n", 0))
                elif key == "fp":
                    text = (f"{np.mean(fps):+.2f}°  (n = {len(fps)} footprints)" if fps else "–")
                else:
                    v = st.get(key)
                    text = "–" if v is None else (f"{v:.2f}°" if key == "sd" else f"{v:+.2f}°")
                t.setItem(base + j, 2, _item(text, Qt.AlignmentFlag.AlignCenter))   # v38.5: centred, always in view
        ds = (fd.get("summary") or {}).get("distance") or {}
        s = (self.data.get("result") or {}).get("summary") or {}
        self.dist_table.set_rows([
            ("across", "Across – frames (cm)", _ms(ds.get("across_cm"), 1)),
            ("along", "Along – frames (cm)", _ms(ds.get("along_cm"), 1)),
            ("straight", "Straight – frames (cm)", _ms(ds.get("straight_cm"), 1)),
            ("width", "Step width – footprints (cm)", _ms(s.get("step_width_cm"), 1)),
            ("step", "Step length – footprints (cm)", _ms(s.get("step_length_cm"), 1)),
        ])

    def _view(self):
        return "feet" if self.mode.value() == "distance" else "foot"

    def _hover(self, fx, fy, gpos):
        k = self.slider.current_frame()
        if k is None or self.images is None or not self.images.available():
            return
        pic = self.images.picture(k, self._view())
        head = f"<span style='color:{MUTED}'>Frame {k} · t = {_fmt(self.records[k].get('time_s'), 2)} s</span>"
        hover_tip(self.image).show_text(gpos, pressure_hover(pic, fx, fy, self.images.n_per_adc,
                                                             self.images.contact(k), head))

    def unit_changed(self):
        pass


# ============================================================
# AREA / PRESSURE CURVES
# ============================================================

class CurveTab(QWidget):
    """Left and right foot in one plot over the walk: contact area (kind "area") or average / maximum
    pressure / force (kind "pressure")."""

    QUANTITIES = (("avg", "Average pressure"), ("max", "Maximum pressure"), ("force", "Force"))

    def __init__(self, view, kind):
        super().__init__()
        self.view = view
        self.kind = kind
        self.data = None
        self.records = []
        self.x = None
        self.ax = None
        self.ylim0 = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        bar = WrapToolbar()
        self.quantity = None
        if kind == "pressure":
            self.quantity = SegmentedControl(list(self.QUANTITIES), "avg")
            self.quantity.changed.connect(lambda _k: self.redraw())
            bar.left_layout.addWidget(self.quantity)
        bar.left_layout.addWidget(label("X axis", "secondary"))
        self.xmode = SegmentedControl([("time", "Time (s)"), ("frame", "Frame")], "time")
        self.xmode.changed.connect(lambda _k: self.redraw())
        bar.left_layout.addWidget(self.xmode)
        self.t_static = ToggleSwitch("Static stance", True)
        self.t_static.toggled.connect(lambda _on: self.redraw())
        bar.left_layout.addWidget(self.t_static)
        bar.left_layout.addStretch(1)
        bar.right_layout.addWidget(label("Wheel: zoom time · drag: pan · Ctrl: both axes", "caption"))
        reset = button("  Reset view", icon="center", size="sm", icon_size=14)
        reset.clicked.connect(self.reset_view)
        bar.right_layout.addWidget(reset)
        lay.addWidget(bar)

        self.card = Card("", icon="chart", padding=10, spacing=4)
        self.canvas = PlotCanvas(figsize=(9, 3.8), pad=0.8, min_size=(420, 320))
        self.card.add(self.canvas, 1)
        lay.addWidget(self.card, 1)
        self.cursor = BlitCursor(self.canvas)
        self.zoom = ZoomPan(self.canvas, lambda: self.ax, lambda: 1.2, axes="x",
                            get_bounds=lambda: {"x": self._x_bounds()})
        self.canvas.mpl_connect("motion_notify_event", self._motion)
        self.canvas.mpl_connect("figure_leave_event", lambda e: self._hide())

        strip = QHBoxLayout()
        strip.setSpacing(12)
        self.tiles = {}
        for key in ("left_peak", "right_peak", "left_mean", "right_mean"):
            tile = StatTile("", "", "gauge", stacked=True)
            tile.value.setProperty("role", "h3")
            self.tiles[key] = tile
            strip.addWidget(tile)
        lay.addLayout(strip)
        self.note = label("", "caption", wrap=True)
        lay.addWidget(self.note)
        theme.manager().changed.connect(self.redraw)

    def set_data(self, data):
        self.data = data
        self.records = ((data.get("frames_data") or {}).get("frames")) or []
        self.redraw()

    def _what(self):
        """(record key, title, y-axis label, unit text, converter, static key) of the plotted quantity."""
        if self.kind == "area":
            return "area_cm2", "Contact area – left and right foot", "Contact area (cm²)", "cm²", (lambda v: v), "area_cm2"
        q = self.quantity.value() if self.quantity else "avg"
        unit = _unit()
        ul = _unit_label(unit)
        if q == "force":
            return "force_N", "Force – left and right foot", "Force (N)", "N", (lambda v: v), "force_N"
        if q == "max":
            return ("max_kpa", "Maximum pressure – left and right foot", f"Maximum pressure ({ul})", ul,
                    (lambda v, u=unit: _pressure(v, u)), "max_kpa")
        return ("avg_kpa", "Average pressure – left and right foot", f"Average pressure ({ul})", ul,
                (lambda v, u=unit: _pressure(v, u)), "avg_kpa")

    def _series(self):
        key, _t, _y, _u, conv, _s = self._what()
        xm = self.xmode.value()
        x = np.asarray([r["time_s"] if xm == "time" else r["frame"] for r in self.records], float)
        ys = {}
        for s in SIDES:
            ys[s] = np.asarray([conv((r.get(s) or {}).get(key) or 0.0) for r in self.records], float)
        return x, ys

    def redraw(self, *_):
        if not self.data:
            return
        from core import charts
        pal = theme.manager().plot_palette()
        fig = self.canvas.figure
        fig.clf()
        fig.set_facecolor(pal["bg"])
        ax = fig.add_subplot(111)
        key, title, ylab, unit_text, conv, skey = self._what()
        self.card.set_title(title)
        if not self.records:
            charts.message(ax, pal, "No frame-by-frame values in this session.")
            self.ax = ax
            self.canvas.set_background(pal["bg"])
            self.canvas.request_layout()
            return
        x, ys = self._series()
        self.x = x
        colors = F.SIDE_HEX
        tracks = {t["track"]: t for t in (self.data.get("result") or {}).get("tracks", [])}
        ymax = 1.0
        for s in SIDES:
            y = ys[s]
            ax.plot(x, y, color=colors[s], linewidth=1.6, label=f"{SIDE_NAME[s]} foot")
            flat = np.asarray([bool((r.get(s) or {}).get("valid")) for r in self.records])
            if flat.any():
                ax.scatter(x[flat], y[flat], s=9, color=colors[s], zorder=3, linewidths=0)
            ymax = max(ymax, float(np.nanmax(y)) if y.size else 0.0)
            # footprint tags at each stance's peak
            for tid, t in tracks.items():
                if t.get("side") != s:
                    continue
                idx = [i for i, r in enumerate(self.records) if (r.get(s) or {}).get("track") == tid]
                if idx:
                    i = max(idx, key=lambda j: y[j])
                    ax.annotate(_tag(s, tid), (x[i], y[i]), textcoords="offset points", xytext=(0, 6),
                                ha="center", fontsize=7.5, color=colors[s])
        static = self.data.get("static")
        if self.t_static.isChecked() and static and static.get("feet"):
            for s in SIDES:
                f = static["feet"].get(s)
                if f and f.get(skey) is not None:
                    v = conv(f[skey])
                    ax.axhline(v, color=colors[s], linewidth=0.9, linestyle=(0, (6, 4)), alpha=0.8,
                               label=f"{SIDE_NAME[s]} – static stance")
                    ymax = max(ymax, v)
        if key == "force_N":
            bw = (self.data.get("weight_kg") or 0) * F.G_ACC
            if bw > 0:
                ax.axhline(bw, color=pal["muted"], linewidth=0.9, linestyle=(0, (1.5, 3)), label="Body weight")
                ymax = max(ymax, bw)
        charts.style_axes(ax, pal, title=None, xlabel="Time (s)" if self.xmode.value() == "time" else "Frame",
                          ylabel=ylab)
        self.ylim0 = (0.0, ymax * 1.15)
        ax.set_ylim(*self.ylim0)
        if len(x):
            ax.set_xlim(*self._x_bounds())
        charts.style_legend(ax, pal, loc="upper right", size=8, ncol=2)
        self.ax = ax
        self.cursor.reset([ax], pal["fg"])
        self.canvas.set_background(pal["bg"])
        self.canvas.request_layout()
        self._fill_tiles(ys, unit_text)

    def _fill_tiles(self, ys, unit_text):
        d = 0 if self.kind == "area" else 1
        for s in SIDES:
            y = ys[s]
            on = y[y > 0]
            self.tiles[f"{s}_peak"].set_caption(f"{SIDE_NAME[s]} · peak")
            self.tiles[f"{s}_mean"].set_caption(f"{SIDE_NAME[s]} · mean while on the mat")
            self.tiles[f"{s}_peak"].set_value("–" if not on.size else f"{on.max():.{d}f}", unit_text)
            self.tiles[f"{s}_mean"].set_value("–" if not on.size else f"{on.mean():.{d}f}", unit_text)
        fd = self.data.get("frames_data") or {}
        cal = fd.get("calibration") or {}
        notes = ["Dots: frames where that foot is flat on the mat (its area ≥ "
                 f"{float(fd.get('valid_ratio', F.VALID_RATIO)) * 100:.0f} % of the footprint). Each hump is one footprint "
                 "(tags L1, R2, …). Dashed: the static stance at the start of the test."]
        if self.kind == "pressure":
            src = cal.get("source") or "none"
            notes.append(f"Force and pressure: ADC × {_fmt(cal.get('n_per_adc'), 5)} N per ADC count (calibration: {src}); "
                         "pressure = force / contact area of that foot (average) or of one sensor cell (maximum).")
        self.note.setText("  ".join(notes))

    def _x_bounds(self):
        if self.x is None or not len(self.x):
            return (0.0, 1.0)
        return (float(self.x.min()), float(max(self.x.max(), self.x.min() + 1e-6)))

    def reset_view(self):
        if self.ax is None:
            return
        self.ax.set_xlim(*self._x_bounds())
        if self.ylim0:
            self.ax.set_ylim(*self.ylim0)
        self.canvas.draw_idle()

    def _hide(self):
        self.cursor.move(None)
        hover_tip(self.canvas).hide()

    def _motion(self, event):
        if not self.records or self.ax is None or event.inaxes is not self.ax or event.xdata is None or self.x is None:
            self._hide()
            return
        i = int(np.argmin(np.abs(self.x - event.xdata)))
        r = self.records[i]
        self.cursor.move(float(self.x[i]))
        key, _t, _y, unit_text, conv, _s = self._what()
        lines = [f"<b>Frame {r['frame']}</b> · t = {r['time_s']:.2f} s"]
        for s in SIDES:
            m = r.get(s)
            col = F.SIDE_HEX[s]
            if not m:
                lines.append(f"<span style='color:{col}'>●</span> {SIDE_NAME[s]}: not on the mat")
                continue
            flat = " · flat" if m.get("valid") else ""
            lines.append(f"<span style='color:{col}'>●</span> {SIDE_NAME[s]} ({_tag(s, m['track'])}): "
                         f"<b>{_fmt(conv(m.get(key)), 1)} {unit_text}</b> "
                         f"<span style='color:{MUTED}'>({_fmt(m.get('area_pct'), 0)} % of the footprint{flat})</span>")
        _show_plot_tip(self.canvas, event, "<br>".join(lines))

    def unit_changed(self):
        if self.kind == "pressure":
            self.redraw()

    def hideEvent(self, e):
        self._hide()
        super().hideEvent(e)


# ============================================================
# MID-FRAME OVERVIEW
# ============================================================

class OverviewTab(QWidget):
    """Any frame of the walk: Frame / COP / COP 4Q / MAX pictures and the frame's values (Static Info), as
    the Spot Marching Mid-Frame Overview."""

    ROWS = (("frame", "Frame"), ("cop", "COP"), ("cop4q", "COP 4Q"), ("max", "MAX"))

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.data = None
        self.images = None
        self.records = []
        self.index = 0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(15)
        self._timer.timeout.connect(self._render)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        top = QHBoxLayout()
        top.setSpacing(10)
        top.addWidget(label("Frame", "secondary"))
        self.prev_btn = button("", icon="chevron-left", variant="ghost", icon_size=16, tooltip="Previous frame")
        self.prev_btn.setFixedWidth(34)
        self.next_btn = button("", icon="chevron-right", variant="ghost", icon_size=16, tooltip="Next frame")
        self.next_btn.setFixedWidth(34)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._moved)
        self.value_label = label("0 / 0", "h3")
        self.value_label.setMinimumWidth(150)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.prev_btn.clicked.connect(lambda: self.slider.setValue(self.slider.value() - 1))
        self.next_btn.clicked.connect(lambda: self.slider.setValue(self.slider.value() + 1))
        top.addWidget(self.prev_btn)
        top.addWidget(self.slider, 1)
        top.addWidget(self.next_btn)
        top.addWidget(self.value_label)
        lay.addLayout(top)

        toggles = QHBoxLayout()
        toggles.setSpacing(16)
        toggles.addWidget(label("Show", "muted"))
        self.show = {}
        for key, name in self.ROWS + (("info", "Static Info"),):
            t = ToggleSwitch(name, key != "frame")
            t.toggled.connect(self._apply_layout)
            self.show[key] = t
            toggles.addWidget(t)
        toggles.addSpacing(10)
        self.view_mode = SegmentedControl([("feet", "Feet"), ("mat", "Whole mat")], "feet")
        self.view_mode.changed.connect(lambda _k: self._render())
        toggles.addWidget(self.view_mode)
        toggles.addStretch(1)
        toggles.addWidget(label("Hover a picture to read the pressure and the ADC value at that point.", "caption"))
        lay.addLayout(toggles)

        self.grid_host = QWidget()
        grid = QGridLayout(self.grid_host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        self.grid = grid
        self.info_card = Card("Static Info", icon="list", padding=12, spacing=6)
        self.info = KeyValueTable(compact=True)
        self.info_card.add(self.info)
        self.info_card.body.addStretch(1)
        grid.addWidget(_scroll(self.info_card), 0, 0)
        self.info_scroll = grid.itemAtPosition(0, 0).widget()
        self.info_scroll.setMinimumWidth(300)
        self.info_scroll.setMaximumWidth(360)
        self.cards, self.views = {}, {}
        for c, (key, name) in enumerate(self.ROWS, start=1):
            card = Card(name, padding=8, spacing=4)
            v = ImageView(placeholder="–")
            v.setCursor(Qt.CursorShape.CrossCursor)
            v.hovered.connect(lambda fx, fy, gp, kk=key, vv=v: self._hover(vv, kk, fx, fy, gp))
            v.left.connect(lambda vv=v: hover_tip(vv).hide())
            card.add(v, 1)
            self.cards[key], self.views[key] = card, v
            grid.addWidget(card, 0, c)
        lay.addWidget(self.grid_host, 1)
        self.empty = EmptyState("image", "No recorded frames in this session.", "")
        self.empty.setVisible(False)
        lay.addWidget(self.empty, 1)
        self._apply_layout()

    def set_data(self, data, images):
        self.data, self.images = data, images
        self.records = ((data.get("frames_data") or {}).get("frames")) or []
        has = images is not None and images.available() and bool(self.records)
        self.grid_host.setVisible(has)
        self.empty.setVisible(not has)
        self.slider.setEnabled(has)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, len(self.records) - 1))
        # open on the middle frame of the walk that has the most load on the mat
        start = 0
        if has:
            tracks = (data.get("result") or {}).get("tracks") or []
            if tracks:
                mid = tracks[len(tracks) // 2]
                start = int((mid["first_frame"] + mid["last_frame"]) // 2)
            else:
                start = len(self.records) // 2
        self.index = start
        self.slider.setValue(start)
        self.slider.blockSignals(False)
        if has:
            self._render()

    def _moved(self, value):
        self.index = int(value)
        self.value_label.setText(f"{self.index} / {max(0, len(self.records) - 1)}")
        if not self._timer.isActive():
            self._timer.start()

    def _apply_layout(self, *_):
        self.info_scroll.setVisible(self.show["info"].isChecked())
        for c, (key, _n) in enumerate(self.ROWS, start=1):
            on = self.show[key].isChecked()
            self.cards[key].setVisible(on)
            self.grid.setColumnStretch(c, 1 if on else 0)
        self._render()

    def _render(self):
        if self.data is None or self.images is None or not self.images.available() or not self.records:
            return
        k = min(max(0, self.index), len(self.records) - 1)
        rec = self.records[k]
        self.value_label.setText(f"{k} / {len(self.records) - 1}  ·  {rec['time_s']:.2f} s")
        view = self.view_mode.value() or "feet"
        for key, name in self.ROWS:
            self.cards[key].set_title(f"{name}  ·  frame {k}")
            if self.show[key].isChecked():
                try:
                    self.views[key].set_image(self.images.image(k, key, view))
                except Exception as exc:
                    self.views[key].set_image(None)
                    self.views[key].set_placeholder(f"Could not draw: {exc}")
        self._fill_info(rec)

    def _fill_info(self, rec):
        unit = _unit()
        ul = _unit_label(unit)
        info = self.data.get("info") or {}
        bw = (self.data.get("weight_kg") or 0) * F.G_ACC

        def pct_bw(v):
            return f"  ({100 * v / bw:.0f} % BW)" if bw > 0 and v is not None else ""

        rows = [("subject", "Subject", str(info.get("name") or "–")),
                ("weight", "Weight (kg)", _fmt(self.data.get("weight_kg"), 1)),
                ("time", "Time (s)", _fmt(rec.get("time_s"), 2))]
        on = [s for s in SIDES if rec.get(s)]
        rows.append(("feet", "Feet on the mat", " + ".join(_tag(s, rec[s]["track"]) for s in on) if on else "none"))
        for s in SIDES:
            m = rec.get(s)
            if not m:
                continue
            rows += [(f"{s}_hdr", f"{SIDE_NAME[s].upper()} FOOT ({_tag(s, m['track'])})", ""),
                     (f"{s}_area", "Contact area (cm²)", f"{_fmt(m.get('area_cm2'), 1)}  ({_fmt(m.get('area_pct'), 0)} %)"),
                     (f"{s}_force", "Force (N)", _fmt(m.get("force_N"), 1) + pct_bw(m.get("force_N"))),
                     (f"{s}_avg", f"Average pressure ({ul})", _fmt(_pressure(m.get("avg_kpa"), unit), _pdec(unit))),
                     (f"{s}_max", f"Maximum pressure ({ul})", _fmt(_pressure(m.get("max_kpa"), unit), _pdec(unit))),
                     (f"{s}_cop", "COP x, y (cm)", _xy(m.get("cop"))),
                     (f"{s}_ang", "Angle (foot flat)", _signed(m.get("angle")) if m.get("angle") is not None else "–")]
        tot = rec.get("total")
        if tot:
            rows += [("t_hdr", "WHOLE BODY", ""),
                     ("t_area", "Contact area (cm²)", _fmt(tot.get("area_cm2"), 1)),
                     ("t_force", "Force (N)", _fmt(tot.get("force_N"), 1) + pct_bw(tot.get("force_N"))),
                     ("t_avg", f"Average pressure ({ul})", _fmt(_pressure(tot.get("avg_kpa"), unit), _pdec(unit))),
                     ("t_max", f"Maximum pressure ({ul})", _fmt(_pressure(tot.get("max_kpa"), unit), _pdec(unit))),
                     ("t_cop", "COP x, y (cm)", _xy(tot.get("cop")))]
        d = rec.get("distance")
        if d:
            rows += [("d_hdr", "BETWEEN THE FEET (HEEL POINTS)", ""),
                     ("d_across", "Across (cm)", _fmt(d.get("across_cm"), 1)),
                     ("d_along", "Along (cm)", _fmt(d.get("along_cm"), 1))]
        self.info.set_rows(rows)
        for key, lab in self.info.values.items():                 # section rows: bold, accent colour
            if key.endswith("_hdr"):
                idx = self.info.grid.indexOf(lab)
                r, _c, _rs, _cs = self.info.grid.getItemPosition(idx)
                head = self.info.grid.itemAtPosition(r, 0).widget()
                head.setStyleSheet("font-weight: 600; padding-top: 6px;")
        self.info_card.set_title(f"Static Info  ·  frame {rec['frame']}")

    def _hover(self, view, key, fx, fy, gpos):
        if self.images is None or not self.images.available():
            return
        k = min(max(0, self.index), len(self.records) - 1)
        pic = self.images.picture(k, self.view_mode.value() or "feet")
        name = dict(self.ROWS)[key]
        head = f"<span style='color:{MUTED}'>{name} · frame {k} · t = {self.records[k]['time_s']:.2f} s</span>"
        hover_tip(view).show_text(gpos, pressure_hover(pic, fx, fy, self.images.n_per_adc, self.images.contact(k), head))

    def unit_changed(self):
        if self.records:
            self._render()


# ============================================================
# VIDEO
# ============================================================

class WalkPlayer(QWidget):
    """Video player for the walking heatmap with analysis overlays drawn on top of each frame."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cap = None
        self.result = None
        self.times = None
        self.frame_count = 0
        self.fps = 25.0
        self.index = 0
        self._next_read = 0
        self._updating = False
        self.mat_length_cm = 135.0
        self.px_per_cm = G.PX_PER_CM

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.view = ImageView(radius=10, placeholder="No video")
        lay.addWidget(self.view, 1)

        row = QHBoxLayout()
        row.setSpacing(8)
        self.play_btn = button("", icon="play", variant="primary", icon_size=14, tooltip="Play / Pause")
        self.play_btn.setFixedSize(38, 34)
        self.play_btn.clicked.connect(self.toggle)
        self.prev_btn = button("", icon="chevron-left", icon_size=14, tooltip="Previous frame")
        self.prev_btn.setFixedSize(34, 34)
        self.prev_btn.clicked.connect(lambda: self.step(-1))
        self.next_btn = button("", icon="chevron-right", icon_size=14, tooltip="Next frame")
        self.next_btn.setFixedSize(34, 34)
        self.next_btn.clicked.connect(lambda: self.step(1))
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._slider_changed)
        self.speed = QComboBox()
        for text, v in (("0.25×", 0.25), ("0.5×", 0.5), ("1×", 1.0), ("2×", 2.0)):
            self.speed.addItem(text, v)
        self.speed.setCurrentIndex(1)
        self.speed.setToolTip("Playback speed")
        self.time_label = label("", "secondary")
        self.time_label.setMinimumWidth(170)
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        for w in (self.play_btn, self.prev_btn, self.next_btn):
            row.addWidget(w)
        row.addWidget(self.slider, 1)
        row.addWidget(self.speed)
        row.addWidget(self.time_label)
        lay.addLayout(row)

        ov = QHBoxLayout()
        ov.setSpacing(14)
        ov.addWidget(label("Overlay", "secondary"))
        self.chk = {}
        for key, text, on in (("footprints", "Footprints", True), ("points", "Heel points (30 %)", True),
                              ("orientation", "Foot orientation", True), ("midaxis", "Mid-axis", True)):
            c = QCheckBox(text)
            c.setChecked(on)
            c.toggled.connect(lambda _=False: self._render())
            self.chk[key] = c
            ov.addWidget(c)
        ov.addStretch(1)
        self.legend = label("L cyan · R yellow", "caption")
        ov.addWidget(self.legend)
        lay.addLayout(ov)

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.TimerType.PreciseTimer)
        self.timer.timeout.connect(self._tick)
        self.set_enabled(False)

    # ---- data
    def set_enabled(self, on):
        for w in (self.play_btn, self.prev_btn, self.next_btn, self.slider, self.speed, *self.chk.values()):
            w.setEnabled(on)

    def clear(self):
        self.timer.stop()
        self.release()
        self.result = None
        self.view.set_image(None)
        self.view.set_placeholder("No walking video in this session")
        self.time_label.setText("")
        self.set_enabled(False)

    def release(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
        self.cap = None

    def load(self, video_path, times, result):
        self.clear()
        if not video_path or cv2 is None:
            return False
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            self.view.set_placeholder("Could not open the video - use 'Open video file'")
            return False
        self.cap = cap
        self.frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.fps = fps if fps > 0 else 25.0
        self.result = result
        self.times = times if (times is not None and len(times) >= self.frame_count) else \
            np.arange(self.frame_count) / self.fps
        if result:
            self.mat_length_cm = float(result["mat"]["length_cm"])
        w = cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 360
        self.px_per_cm = w / float(result["mat"]["width_cm"]) if result else G.PX_PER_CM
        self.slider.blockSignals(True)
        self.slider.setRange(0, self.frame_count - 1)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.set_enabled(True)
        for c in self.chk.values():
            c.setEnabled(result is not None)
        self.index = 0
        if result and result.get("tracks"):          # open on a frame where the first foot is loaded
            t0 = result["tracks"][0]
            self.index = int(min(self.frame_count - 1, (t0["first_frame"] + t0["last_frame"]) // 2))
        self._next_read = -1
        self.slider.blockSignals(True)
        self.slider.setValue(self.index)
        self.slider.blockSignals(False)
        self._render()
        return True

    # ---- transport
    def toggle(self):
        if self.timer.isActive():
            self.pause()
        else:
            self.play()

    def play(self):
        if self.cap is None:
            return
        if self.index >= self.frame_count - 1:
            self.seek(0)
        self.timer.start(max(1, int(1000.0 / (self.fps * float(self.speed.currentData() or 1.0)))))
        self._set_icon(True)

    def pause(self):
        self.timer.stop()
        self._set_icon(False)

    def _set_icon(self, playing):
        try:
            icons.bind(self.play_btn, "pause" if playing else "play", role="on-accent")
        except Exception:
            pass

    def step(self, delta):
        self.pause()
        self.seek(self.index + delta)

    def seek(self, index):
        self.index = int(max(0, min(self.frame_count - 1, index)))
        self._updating = True
        self.slider.setValue(self.index)
        self._updating = False
        self._render()

    def _slider_changed(self, value):
        if not self._updating:
            self.index = int(value)
            self._render()

    def _tick(self):
        self.timer.setInterval(max(1, int(1000.0 / (self.fps * float(self.speed.currentData() or 1.0)))))
        if self.index >= self.frame_count - 1:
            self.pause()
            return
        self.seek(self.index + 1)

    def hideEvent(self, e):
        self.pause()
        super().hideEvent(e)

    # ---- drawing
    def _read(self, index):
        if self.cap is None:
            return None
        if index != self._next_read:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        self._next_read = index + 1
        return frame if ok else None

    def _render(self):
        frame = self._read(self.index)
        if frame is None:
            return
        img = G.draw_scale(frame, self.mat_length_cm, self.px_per_cm)
        t = float(self.times[min(self.index, len(self.times) - 1)])
        if self.result is not None:
            img = G.draw_overlay(img, self.result, upto_time=t, show_footprints=self.chk["footprints"].isChecked(),
                                 show_points=self.chk["points"].isChecked(),
                                 show_orientation=self.chk["orientation"].isChecked(),
                                 show_midaxis=self.chk["midaxis"].isChecked(), px_per_cm=self.px_per_cm)
        self.view.set_image(qimage_from_bgr(img))
        self.time_label.setText(f"frame {self.index + 1}/{self.frame_count} · {t:.2f} s")


# ============================================================
# INFO
# ============================================================

STEP_HEADERS = [("tag", "Footprint"), ("t_contact_s", "Contact (s)"), ("fpa_deg", "Foot angle (°)"),
                ("heel", "Heel point x, y (cm)"), ("step_length_cm", "Step length (cm)"),
                ("step_width_cm", "Step width (cm)"), ("stride_length_cm", "Stride (cm)"),
                ("stance_s", "Stance (s)"), ("swing_s", "Swing (s)"), ("double_support_s", "Double supp. (s)"),
                ("arch", "Arch index"), ("valid", "Valid")]


class InfoTab(QWidget):
    """Gait parameters (measured, and the Demo Mat's picks), the walkway diagram with a step selector,
    one row per footprint and the recording details."""

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.data = None
        self.selected = None
        self.base = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        left = Card("Walkway", icon="footprint", padding=10, spacing=6)
        self.step_host = QHBoxLayout()
        self.step_host.setSpacing(6)
        self.step_host.addWidget(label("Step", "secondary"))
        self.step_sel = None
        self.step_host.addStretch(1)
        left.add_layout(self.step_host)
        self.diagram = ImageView(placeholder="–")
        self.diagram.setMinimumWidth(240)
        left.add(self.diagram, 1)
        self.legend = label("", "caption", wrap=True)
        left.add(self.legend)
        left.setMinimumWidth(300)
        left.setMaximumWidth(430)
        lay.addWidget(left, 1)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 6, 0)
        rl.setSpacing(12)
        gait = Card("Gait parameters", icon="activity", padding=12, spacing=6)
        self.gait = _table(["Parameter", "Measured", "Demo picked"])
        gh = self.gait.horizontalHeader()
        gh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        gh.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        gh.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.gait.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        gait.add(self.gait)
        rl.addWidget(gait)
        sel = Card("Selected step", icon="target", padding=12, spacing=6)
        self.sel_hint = label("Pick a footprint above the walkway (or a row of the table below) to see its values.",
                              "caption", wrap=True)
        sel.add(self.sel_hint)
        self.sel_table = KeyValueTable(pairs_per_row=2, compact=True)
        sel.add(self.sel_table)
        rl.addWidget(sel)
        steps = Card("Every footprint", icon="list", padding=12, spacing=6)
        self.steps = _table([h for _k, h in STEP_HEADERS])
        self.steps.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.steps.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.steps.itemSelectionChanged.connect(self._row_selected)
        steps.add(self.steps)
        rl.addWidget(steps)
        rec = Card("Recording", icon="info", padding=12, spacing=6)
        self.rec_table = KeyValueTable(pairs_per_row=2, compact=True)
        rec.add(self.rec_table)
        rl.addWidget(rec)
        self.notes = label("", "caption", wrap=True)
        self.notes.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        rl.addWidget(self.notes)
        rl.addStretch(1)
        lay.addWidget(_scroll(right, 460), 3)

    # ------------------------------------------------------------
    def set_data(self, data):
        self.data = data
        self.selected = None
        res = data.get("result")
        self._build_selector(res)
        self._fill_gait()
        self._fill_steps()
        self._fill_recording()
        self._draw_base()
        self._select(None)

    def _build_selector(self, res):
        if self.step_sel is not None:
            self.step_host.removeWidget(self.step_sel)
            self.step_sel.setParent(None)
            self.step_sel.deleteLater()
            self.step_sel = None
        tracks = (res or {}).get("tracks") or []
        opts = [("all", "All")] + [(str(t["track"]), _tag(t.get("side"), t["track"])) for t in tracks]
        if len(opts) <= 9:
            self.step_sel = SegmentedControl(opts, "all")
            self.step_sel.changed.connect(lambda k: self._select(None if k == "all" else int(k)))
        else:
            self.step_sel = QComboBox()
            for k, text in opts:
                self.step_sel.addItem(text, k)
            self.step_sel.currentIndexChanged.connect(
                lambda _i: self._select(None if self.step_sel.currentData() == "all" else int(self.step_sel.currentData())))
        self.step_host.insertWidget(1, self.step_sel)

    def _fill_gait(self):
        res = self.data.get("result")
        t = self.gait
        if not res:
            t.setRowCount(0)
            return
        rows = F.info_table(res, self.data.get("static"), self.data.get("plan"))
        demo = any(r[3] is not None for r in rows)
        t.setColumnHidden(2, not demo)
        t.setRowCount(len(rows))
        for i, (_key, name, measured, picked, _unit_) in enumerate(rows):
            t.setItem(i, 0, _item(name, Qt.AlignmentFlag.AlignLeft))
            t.setItem(i, 1, _item(measured, Qt.AlignmentFlag.AlignRight))
            t.setItem(i, 2, _item("" if picked is None else picked, Qt.AlignmentFlag.AlignRight))
        _fit_height(t, len(rows))

    def _fill_steps(self):
        res = self.data.get("result")
        steps = (res or {}).get("steps") or []
        t = self.steps
        t.blockSignals(True)
        t.setRowCount(len(steps))
        for r, st in enumerate(steps):
            for c, (key, _h) in enumerate(STEP_HEADERS):
                if key == "tag":
                    text = _tag(st.get("side"), st.get("step"))
                elif key == "heel":
                    text = _xy([st.get("heel_x_cm"), st.get("heel_y_cm")])
                elif key == "fpa_deg":
                    text = _signed(st.get("fpa_deg"))
                elif key == "arch":
                    text = "–" if st.get("arch_index") is None else f"{st['arch_index']:.3f} ({(st.get('arch_class') or '–').split()[0]})"
                else:
                    text = _fmt(st.get(key), 2)
                t.setItem(r, c, _item(text))
        t.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        _fit_height(t, max(1, len(steps)))
        t.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        t.setFixedHeight(t.height() + 14)
        t.blockSignals(False)

    def _fill_recording(self):
        d = self.data
        info, sess, res = d.get("info") or {}, d.get("session") or {}, d.get("result")
        fd = d.get("frames_data") or {}
        cal = fd.get("calibration") or (res or {}).get("calibration") or {}
        rows = [("name", "Subject", str(info.get("name") or sess.get("subject") or "–")),
                ("ts", "Session", str(info.get("session_timestamp") or os.path.basename(d["folder"]))),
                ("w", "Weight (kg)", _fmt(d.get("weight_kg"), 1)),
                ("h", "Height (cm)", _fmt(info.get("height_cm"), 0) if info.get("height_cm") else "–"),
                ("src", "Source", str(sess.get("source") or ("DEMO" if (res or {}).get("demo") else "–"))),
                ("frames", "Frames", str(sess.get("frames") or (len(d["frames"]) if d.get("frames") is not None else "–"))),
                ("dur", "Duration (s)", _fmt(sess.get("duration_s"), 2)),
                ("hz", "Sampling rate (Hz)", _fmt(sess.get("sampling_hz_mean") or ((res or {}).get("sampling") or {}).get("fps"), 1))]
        if res:
            m = res["mat"]
            rows += [("mat", "Mat (cm)", f"{m['width_cm']:g} × {m['length_cm']:g}"),
                     ("grid", "Sensor grid", f"{m['cols']} × {m['rows']}"),
                     ("cell", "Cell size (cm)", f"{m['cell_width_cm']:.2f} × {m['cell_height_cm']:.2f}"),
                     ("adc", "ADC threshold", _fmt((res.get("config") or {}).get("adc_threshold"), 0))]
        rows += [("cal", "N per ADC count", _fmt(cal.get("n_per_adc"), 5)),
                 ("cal_src", "Calibration from", str(cal.get("source") or "–")),
                 ("static", "Static stance", "yes" if d.get("static") else "no"),
                 ("end", "Recording ended", str(sess.get("end_reason") or "–"))]
        self.rec_table.set_rows(rows)
        notes = []
        notes += d.get("notes") or []
        if res:
            notes.append("Heel point = area centroid of the heel-end 30 % of a footprint (along the foot's own axis); every "
                         "distance is measured between heel points. Across = perpendicular to the walking direction (the "
                         "mat's long axis), along = in the walking direction. Stride = the same foot (left → left, right "
                         "→ right). Foot angle (FPA): Spot Marching contour method on the whole footprint, 0° = along the "
                         "mat, + = toe-out for both feet. Walking speed = progression of the heel points from the first to "
                         "the last footprint / time between their contacts. Arch index: Cavanagh & Rodgers - ≥ 0.26 flat, "
                         "0.21 – 0.26 mid, ≤ 0.21 high arch.")
            notes += res.get("warnings") or []
        if d.get("plan"):
            notes.append("Demo Mat: the walk is synthetic - the walker picked the values in the 'Demo picked' column at "
                         "random from the lists in Settings → Dynamic; the 'Measured' column is the analysis of the "
                         "recorded frames.")
        self.notes.setText("\n".join(notes))

    def _draw_base(self):
        d = self.data
        res, frames = d.get("result"), d.get("frames")
        self.base = None
        if not res or frames is None:
            self.diagram.set_image(None)
            self.diagram.set_placeholder("No recorded frames.")
            return
        mat = res["mat"]
        pts = []
        for t in res["tracks"]:
            for r, c in (t.get("union_cells") or [])[::5]:
                pts.append([(c + 0.5) * mat["cell_width_cm"], (r + 0.5) * mat["cell_height_cm"]])
        rows = (0, mat["rows"] - 1)
        if pts:
            rows, _c = F.bbox_rows_cols(pts, mat, margin_cm=8.0, min_w_cm=1.0, min_h_cm=40.0)
        peak = np.max(frames, axis=0)
        st = picture_style()
        self.base = F.Picture(peak, float(d.get("vmax") or 200.0), mat, rows, (0, mat["cols"] - 1), px_per_cm=8,
                              white_level=st["white_level"])
        self.legend.setText("Footprints of the whole walk (peak pressure). Dots: heel points; coloured lines: foot "
                            "axes; dashed: walking mid-axis; magenta: distance across between successive left / right "
                            "heels; arrows at the side: stride of the same foot (cm). L cyan · R yellow.")

    def _select(self, track):
        self.selected = track
        res = (self.data or {}).get("result")
        if self.base is not None and res:
            img = F.draw_walkway(self.base, res, selected=track)
            self.diagram.set_image(qimage_from_bgr(img))
        # keep the selector and the table in step
        if isinstance(self.step_sel, SegmentedControl):
            self.step_sel.set_value("all" if track is None else str(track))
        self.steps.blockSignals(True)
        self.steps.clearSelection()
        if track is not None:
            for r in range(self.steps.rowCount()):
                st = res["steps"][r]
                if int(st.get("step")) == int(track):
                    self.steps.selectRow(r)
        self.steps.blockSignals(False)
        self._fill_selected(track)

    def _row_selected(self):
        rows = self.steps.selectionModel().selectedRows() if self.steps.selectionModel() else []
        res = (self.data or {}).get("result")
        if not rows or not res:
            return
        st = res["steps"][rows[0].row()]
        self._select(int(st["step"]))

    def _fill_selected(self, track):
        res = (self.data or {}).get("result")
        self.sel_hint.setVisible(not res or track is None)
        self.sel_table.setVisible(bool(res) and track is not None)
        if not res or track is None:
            return
        t = next((x for x in res["tracks"] if x["track"] == track), None)
        st = next((x for x in res["steps"] if int(x["step"]) == track), None)
        if t is None or st is None:
            return
        side = t.get("side")
        prev = next((x for x in res["steps"] if int(x["step"]) == track - 1), None)
        rows = [("foot", "Foot", f"{SIDE_NAME.get(side, 'unknown')} ({_tag(side, track)})"),
                ("valid", "Valid", "yes" if st.get("valid") else "no" + (" (partial)" if st.get("partial") else "")),
                ("on", "Initial contact (s)", _fmt(t.get("t_contact_s"), 2)),
                ("off", "Toe-off (s)", _fmt(t.get("t_off_s"), 2)),
                ("stance", "Stance (s)", _fmt(st.get("stance_s"), 2)),
                ("fpa", "Foot angle (+ toe-out)", _signed(st.get("fpa_deg"))),
                ("heel", "Heel point x, y (cm)", _xy([t.get("heel_x_cm"), t.get("heel_y_cm")])),
                ("from", "From the previous foot",
                 "–" if prev is None else _tag(prev.get("side"), prev.get("step"))),
                ("step", "Step length (cm)", _fmt(st.get("step_length_cm"), 1)),
                ("width", "Step width (cm)", _fmt(st.get("step_width_cm"), 1)),
                ("stride", "Stride, same foot (cm)", _fmt(st.get("stride_length_cm"), 1)),
                ("len", "Foot length (cm)", _fmt(t.get("length_cm"), 1)),
                ("wid", "Foot width (cm)", _fmt(t.get("width_cm"), 1)),
                ("area", "Footprint area (cm²)", _fmt(t.get("area_cm2"), 1)),
                ("arch", "Arch index", "–" if t.get("arch_index") is None else f"{t['arch_index']:.3f} ({t.get('arch_class')})"),
                ("axis", "Axis method", str(t.get("axis_method") or "–"))]
        self.sel_table.set_rows(rows)

    def restyle(self):
        if self.data:
            self._draw_base()
            self._select(self.selected)


# ============================================================
# VIEW
# ============================================================

class DynamicView(QWidget):
    TABS = (("static", "Static", "footprint"), ("angle", "Angle && Foot Distance", "target"),
            ("video", "Video", "video"), ("area", "Area (L / R)", "chart"), ("pressure", "Pressure (L / R)", "gauge"),
            ("overview", "Mid-Frame Overview", "grid"), ("info", "Info", "info"))

    def __init__(self, parent=None):
        super().__init__(parent)
        self.page = parent
        self.folder = ""
        self._video = None
        self._data = None
        self._token = 0
        self.images = None
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(8)

        top = QHBoxLayout()
        top.setSpacing(8)
        self.source_badge = badge("Dynamic walk", "neutral")
        self.summary_line = label("", "secondary")
        top.addWidget(self.source_badge)
        top.addWidget(self.summary_line, 1)
        self.open_video_btn = button("  Open video file", icon="external")
        self.open_video_btn.clicked.connect(self._open_video)
        top.addWidget(self.open_video_btn)                 # "Open folder" is in the session header
        outer.addLayout(top)

        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)
        self.loading = LoadingPanel("Loading Dynamic session…", with_progress=True)
        self.stack.addWidget(self.loading)
        self.error = EmptyState("alert", "Could not load this Dynamic session", "")
        self.stack.addWidget(self.error)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.static_tab = StaticTab(self)
        self.angle_tab = AngleTab(self)
        self.player = WalkPlayer()
        video_page = QWidget()
        vl = QVBoxLayout(video_page)
        vl.setContentsMargins(0, 8, 0, 0)
        vl.addWidget(self.player, 1)
        self.area_tab = CurveTab(self, "area")
        self.pressure_tab = CurveTab(self, "pressure")
        self.overview_tab = OverviewTab(self)
        self.info_tab = InfoTab(self)
        widgets = {"static": self.static_tab, "angle": self.angle_tab, "video": video_page, "area": self.area_tab,
                   "pressure": self.pressure_tab, "overview": self.overview_tab, "info": self.info_tab}
        for key, text, _icon in self.TABS:
            page = widgets[key]
            if key != "video":
                holder = QWidget()
                hl = QVBoxLayout(holder)
                hl.setContentsMargins(0, 10, 0, 0)
                hl.addWidget(page, 1)
                page = holder
            self.tabs.addTab(page, text)
        self.tabs.currentChanged.connect(lambda _i: hide_hover_tips())
        self.stack.addWidget(self.tabs)
        theme.manager().changed.connect(self._refresh_icons)
        self._refresh_icons()

    def _refresh_icons(self):
        m = theme.manager()
        for i, (_k, _t, name) in enumerate(self.TABS):
            self.tabs.setTabIcon(i, icons.get(name, m.t.text2, 16, checked_color=m.accent_text))

    # ---- loading
    def load(self, folder):
        self.folder = str(folder)
        self._token += 1
        token = self._token
        self.player.clear()
        self._data = None
        self.images = None
        self.summary_line.setText("Loading…")
        self.loading.set_progress(0, 100, "")
        self.stack.setCurrentWidget(self.loading)

        def progress(done, total, text=""):
            if token == self._token:
                self.loading.set_progress(done, max(total, 1), text or None)

        def failed(err):
            if token != self._token:
                return
            self.error.set(text=str(err))
            self.stack.setCurrentWidget(self.error)
            self.summary_line.setText(os.path.basename(self.folder))

        workers.run_task(F.load_session, self.folder, on_done=lambda d: self._show(d, token), on_error=failed,
                         on_progress=progress, owner=self)

    def _show(self, data, token):
        if token != self._token:
            return
        self._data = data
        self._video = data.get("video")
        res, sess = data.get("result"), data.get("session") or {}
        demo = bool(sess.get("is_demo")) or bool(res and res.get("demo"))
        if res or data.get("session"):
            set_badge(self.source_badge, "DEMO MAT · synthetic data" if demo else "REAL MAT",
                      "warning" if demo else "success")
        else:
            set_badge(self.source_badge, "Dynamic (older session)", "neutral")
        self.open_video_btn.setEnabled(bool(self._video))
        self.images = FrameImages(data) if res is not None else None
        self.static_tab.set_data(data)
        self.angle_tab.set_data(data, self.images)
        if self._video:
            self.player.load(self._video, data.get("times"), res)
        else:
            self.player.view.set_placeholder("No walking video was saved with this session")
        self.area_tab.set_data(data)
        self.pressure_tab.set_data(data)
        self.overview_tab.set_data(data, self.images)
        self.info_tab.set_data(data)
        parts = []
        if data.get("frames") is not None:
            T = len(data["frames"])
            dur = float(data["times"][-1] - data["times"][0]) if T > 1 else 0.0
            parts.append(f"{T} frames · {dur:.1f} s")
        if res:
            s = res["summary"]
            parts.append(f"{s['valid_steps']} of {s['detected_footprints']} footprints valid")
            v = s.get("mean_walking_speed_cm_s")
            if v is not None:
                parts.append(f"{v / 100:.2f} m/s")
        if data.get("reanalysed"):
            parts.append("older session – analysed again (v37)")
        self.summary_line.setText("  ·  ".join(parts) if parts else os.path.basename(self.folder))
        self.stack.setCurrentWidget(self.tabs)
        if self.tabs.currentIndex() == 0 and not data.get("static"):
            self.tabs.setCurrentIndex(1)            # older session: start on a tab with content

    def _open_video(self):
        if self._video:
            self.player.pause()
            open_externally(self._video)

    # ---- page hooks
    def release(self):
        self.player.clear()

    def unit_changed(self):
        if self._data is None:
            return
        if self.images is not None:
            self.images.unit_changed()
        self.static_tab.render()
        self.pressure_tab.unit_changed()
        self.overview_tab.unit_changed()

    def settings_changed(self):
        """Remove background / point colour changed in Settings: redraw the pictures."""
        if self._data is None:
            return
        if self.images is not None:
            self.images.restyle()
        self.static_tab.render()
        self.angle_tab._show_current()
        self.overview_tab._render()
        self.info_tab.restyle()

    def report_payload(self):
        """Hook for the future Dynamic report: the loaded session as plain data (no interpretation added)."""
        return dict(self._data or {})
