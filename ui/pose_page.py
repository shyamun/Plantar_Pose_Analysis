"""
ui/pose_page.py - Pose Analysis (Ctrl+4): the camera clips of the tests, analysed with OpenPose (BODY_25).

    Left    Camera Clips    patient -> session -> clip (one entry per recorded phase: its front AND side video),
                            each with a dot: green = analysed, hollow = not yet, hollow accent = waiting,
                            accent = being analysed, amber = failed
                            Analyse all (every clip not analysed yet)  ·  Open file... (any video or picture)
    Right   the chosen clip: the front and the side video side by side on ONE time line (one camera for both
            views shows the same picture twice - its two files), the values of the frame shown under each video
            (Settings -> Cameras & Pose -> Shown in Pose Analysis, or the Parameters button, choose them), the
            curves of the whole clip in rows (click a curve to jump there; drag the chart's bottom edge to make
            it taller; Enlarge opens it in its own window with zoom), how well the person was found, and
            Analyse / Analyse again / Cancel / Export skeleton video / Open folder / Delete analysis.

The analysis runs in ui/pose_manager.PoseManager (one clip at a time, it waits while a test is being recorded).
Results are files next to the clip (pose/clips.py: <session>/Camera/pose/<clip>_*), so this page only reads them.
"""
import os
import time
from datetime import datetime

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMenu, QMessageBox, QProgressBar,
    QScrollArea, QSizePolicy, QSlider, QSplitter, QStackedWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

import app_settings
from core import sessions as S
from pose import analysis as A
from pose import clips as C
from pose import media as M
from pose.engine import MODELS
from ui import icons, theme, workers
from ui.retrieval_page import COUNT_ROLE, ROLE, STATUS_ROLE, TreeDelegate
from ui.widgets import (
    Card, EmptyState, IconLabel, ImageView, ToggleSwitch, badge, button, label, qimage_from_bgr, set_badge,
)

try:
    import cv2
except ImportError:                       # the page still opens; clips cannot be shown
    cv2 = None

RIGHT, LEFT = "#2563eb", "#f97316"
CURVE_COLORS = {
    "right_knee": RIGHT, "left_knee": LEFT, "right_ankle_turn": RIGHT, "left_ankle_turn": LEFT,
    "right_ankle_flex": RIGHT, "left_ankle_flex": LEFT, "right_knee_align": RIGHT, "left_knee_align": LEFT,
    "right_thigh": RIGHT, "left_thigh": LEFT, "right_knee_lift_cm": RIGHT, "left_knee_lift_cm": LEFT,
    "right_heel_cm": RIGHT, "left_heel_cm": LEFT, "trunk_side": "#6b7280", "trunk_forward": "#6b7280",
    "pelvic_tilt": "#16a34a", "shoulder_tilt": "#9333ea", "head_tilt": "#0891b2", "head_forward": "#0891b2",
    "plumb_ear_cm": "#0891b2", "plumb_shoulder_cm": "#9333ea", "plumb_hip_cm": "#16a34a", "plumb_knee_cm": "#ca8a04",
    "sway_hip_cm": "#16a34a", "sway_neck_cm": "#9333ea",
}
LEGEND = {"plumb_ear_cm": "Ear", "plumb_shoulder_cm": "Shoulder", "plumb_hip_cm": "Hip", "plumb_knee_cm": "Knee",
          "sway_hip_cm": "Hip", "sway_neck_cm": "Neck", "pelvic_tilt": "Pelvis", "shoulder_tilt": "Shoulders",
          "head_tilt": "Head tilt", "head_forward": "Head forward", "trunk_side": "Trunk (+ = right)",
          "trunk_forward": "Trunk (+ = forward)", "right_ankle_turn": "Right (+ = out)", "left_ankle_turn": "Left (+ = out)",
          "right_ankle_flex": "Right (+ = toes up)", "left_ankle_flex": "Left (+ = toes up)"}
TILE_COLORS = dict(CURVE_COLORS, steps="#16a34a", knee_lift="#2563eb", gait_cadence="#16a34a",
                   gait_stance="#2563eb", plumb="#0891b2")
KIND_ICON = {"static": "footprint", "postural": "posture", "spot_marching": "activity", "dynamic": "zap"}
SHOW_H = 720                               # pictures are shown at most this tall (faster, still sharp)
VIEW_TITLES = {"front": "Front camera", "side": "Side camera", "both": "Front + side camera (one camera)"}

# curve rows of the chart: group -> {view: [keys]} ("both" clips get the front and side keys)
CURVE_ROWS = [
    ("knee", "Knee (°)", {"front": ["right_knee", "left_knee"], "side": ["right_knee", "left_knee"]}),
    ("ankle", "Ankle (°)", {"front": ["right_ankle_turn", "left_ankle_turn"],
                            "side": ["right_ankle_flex", "left_ankle_flex"]}),
    ("trunk", "Trunk (°)", {"front": ["trunk_side"], "side": ["trunk_forward"]}),
    ("knee_align", "Knee align (°)", {"front": ["right_knee_align", "left_knee_align"]}),
    ("tilt", "Tilt (°)", {"front": ["pelvic_tilt", "shoulder_tilt"]}),
    ("head", "Head (°)", {"front": ["head_tilt"], "side": ["head_forward"]}),
    ("plumb", "Plumb (cm)", {"side": ["plumb_ear_cm", "plumb_shoulder_cm", "plumb_hip_cm", "plumb_knee_cm"]}),
    ("thigh", "Thigh (°)", {"side": ["right_thigh", "left_thigh"]}),
    ("sway", "Sway (cm)", {"front": ["sway_hip_cm", "sway_neck_cm"], "side": ["sway_hip_cm", "sway_neck_cm"]}),
    ("marching", "Knee lift (cm)", {"front": ["right_knee_lift_cm", "left_knee_lift_cm"],
                                    "side": ["right_knee_lift_cm", "left_knee_lift_cm"]}),
    ("gait", "Heel (cm)", {"side": ["right_heel_cm", "left_heel_cm"]}),
]


def _norm(path):
    return os.path.normcase(os.path.abspath(path)) if path else ""


def _nan(v):
    return v is None or (isinstance(v, float) and not np.isfinite(v))


def scan_clips(base):
    """[(patient, [(SessionRef, [Take], {clip key: 'done' | 'none'})])] of the sessions that have camera clips,
    newest session first. None when the data folder does not exist. File-system work: run it on a worker."""
    patients = S.scan_data_folder(base)
    if patients is None:
        return None
    out = []
    for patient in patients:
        found = []
        for refs in patient.analyses.values():
            for ref in refs:
                if not C.has_clips(ref.path):
                    continue
                clips = C.session_clips(ref.path, C.KIND_TITLES.get(ref.kind, ""))
                if clips:
                    found.append((ref, C.takes(clips), {c.key: C.status(c) for c in clips}))
        if found:
            found.sort(key=lambda s: (s[0].when is not None, s[0].when or datetime.min, s[0].timestamp), reverse=True)
            out.append((patient.name, found))
    return out


def _marching_clip(clip):
    return (clip.test == "Spot Marching" and not clip.part and clip.name == "Marching") or not clip.session


def _walking_clip(clip):
    return clip.test == "Dynamic" or not clip.session


def tile_specs(view, shown, clip, first=True):
    """[(kind, key, title)] of the tiles under one video. kind: 'series' (value of the frame) or a summary tile.
    first: the take's first video (the clip-wide marching values are shown once, under it)."""
    shown = set(shown)
    front, side = view in ("front", "both"), view in ("side", "both")
    out = []

    def series(*keys):
        for k in keys:
            out.append(("series", k, A.BY_KEY[k].title))

    if "knee" in shown:
        series("right_knee", "left_knee")
    if "ankle" in shown:
        if front:
            series("right_ankle_turn", "left_ankle_turn")
        if side:
            series("right_ankle_flex", "left_ankle_flex")
    if "trunk" in shown:
        if front:
            series("trunk_side")
        if side:
            series("trunk_forward")
    if "knee_align" in shown and front:
        series("right_knee_align", "left_knee_align")
    if "tilt" in shown and front:
        series("pelvic_tilt", "shoulder_tilt")
    if "head" in shown:
        if front:
            series("head_tilt")
        if side:
            series("head_forward")
    if "plumb" in shown and side:
        out.append(("plumb", "plumb_ear_cm", "Plumb line · ear"))
    if "thigh" in shown and side:
        series("right_thigh", "left_thigh")
    if "sway" in shown and clip.kind == "video":
        word = {"front": "Sideways sway", "side": "Fwd-back sway"}.get(view, "Sway")
        out.append(("sway", "sway_hip_cm", word + " · hip"))
        out.append(("sway", "sway_neck_cm", word + " · neck"))
    if "marching" in shown and clip.kind == "video" and _marching_clip(clip) and first:
        out.append(("steps", "steps", "Marching steps"))
        out.append(("knee_lift", "knee_lift", "Knee lift"))
    if "gait" in shown and side and clip.kind == "video" and _walking_clip(clip):
        out.append(("gait_cadence", "gait_cadence", "Walking cadence"))
        out.append(("gait_stance", "gait_stance", "Stance · swing"))
    return out


class AngleTile(QFrame):
    """One value of the frame shown (or of the clip): name, value, a caption line."""

    def __init__(self, title, color, parent=None):
        super().__init__(parent)
        self.setObjectName("CardFlat")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 7, 12, 8)
        lay.setSpacing(0)
        top = QHBoxLayout()
        top.setSpacing(6)
        dot = QLabel()
        dot.setFixedSize(8, 8)
        dot.setStyleSheet(f"background: {color}; border-radius: 4px;")
        top.addWidget(dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.title = label(title.upper(), "overline")
        top.addWidget(self.title, 1)
        lay.addLayout(top)
        self.value = label("–", "h3")
        lay.addWidget(self.value)
        self.unit = label("", "caption")
        self.unit.setMinimumWidth(10)
        self.unit.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        lay.addWidget(self.unit)
        self._caption = ""
        self.setMinimumWidth(120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_value(self, text, unit=None):
        self.value.setText(text)
        if unit is not None and unit != self._caption:
            self._caption = unit
            self._elide()

    def _elide(self):
        fm = self.unit.fontMetrics()
        width = max(20, self.unit.width())
        shown = fm.elidedText(self._caption, Qt.TextElideMode.ElideRight, width)
        self.unit.setText(shown)
        self.unit.setToolTip(self._caption if shown != self._caption else "")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide()


def _session_text(ref):
    """'Postural · 17 Nov, 12:32' (the year only when it is not this year)."""
    kind = C.KIND_TITLES.get(ref.kind, ref.kind)
    when = ref.when
    if when is None:
        return f"{kind} · {ref.timestamp}"
    fmt = "%d %b, %H:%M" if when.year == datetime.now().year else "%d %b %Y, %H:%M"
    if not (when.hour or when.minute):
        fmt = fmt.split(",")[0]
    return f"{kind} · {when.strftime(fmt)}"


def _clip_text(clip):
    return (clip.part + " · " if clip.part else "") + (clip.label or clip.name)


def _fmt_time(seconds):
    seconds = max(0.0, float(seconds))
    return "%d:%04.1f" % (int(seconds // 60), seconds % 60)


def _num(v, fmt="%.1f", none="–"):
    return none if _nan(v) else fmt % v


class _Reader:
    """Frames of a video by number (sequential reads are fast, a jump seeks)."""

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path) if cv2 is not None else None
        self.ok = bool(self.cap is not None and self.cap.isOpened())
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) if self.ok else 0
        fps = self.cap.get(cv2.CAP_PROP_FPS) if self.ok else 0
        self.fps = float(fps) if fps and np.isfinite(fps) and 1.0 <= fps <= 480.0 else 30.0
        self.pos = -1
        self.frame = None

    def read(self, index):
        if not self.ok:
            return None
        index = int(max(0, index))
        if index == self.pos and self.frame is not None:
            return self.frame
        if index != self.pos + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.pos, self.frame = index, frame
        return frame

    def skip_to(self, index):
        """Move forward to `index` (playback that fell behind): grab, do not decode, the frames in between."""
        if not self.ok:
            return None
        while self.pos + 1 < index:
            if not self.cap.grab():
                return None
            self.pos += 1
        return self.read(index)

    def close(self):
        if self.cap is not None:
            self.cap.release()
        self.cap, self.ok, self.frame = None, False, None


# =====================================================================================================
# one video with its values
# =====================================================================================================
class TileGrid(QWidget):
    """The values of the frame shown for one camera view (a grid of tiles)."""

    COLUMNS = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Transparent")
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(8)
        self.grid.setVerticalSpacing(8)
        self.grid.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.tiles = {}                    # key -> AngleTile
        self.specs = []
        self.clip = None

    def set_tiles(self, specs, clip, columns=3):
        self.clip = clip
        while self.grid.count():
            item = self.grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)              # gone now (deleteLater alone leaves it on screen until idle)
                w.deleteLater()
        for c in range(max(self.COLUMNS, columns, 6)):
            self.grid.setColumnStretch(c, 0)
        self.COLUMNS = columns
        self.tiles = {}
        self.specs = specs
        for i, (kind, key, title) in enumerate(specs):
            tile = AngleTile(title, TILE_COLORS.get(key, "#6b7280"))
            p = A.BY_KEY.get(key)
            if p is not None:
                tile.setToolTip(f"{p.label}: {p.meaning}")
            self.tiles[key] = tile
            self.grid.addWidget(tile, i // columns, i % columns)
        for c in range(columns):
            self.grid.setColumnStretch(c, 1)
        self.setVisible(bool(specs))

    def show_values(self, result, index, romberg=None):
        series = result["series"] if result is not None else None
        stats = (series or {}).get("stats") or {}
        ranges = {}
        if series is not None:
            if "_ranges" not in result:
                result["_ranges"] = A.curve_stats(series)
            ranges = result["_ranges"]
        scale_known = series is not None and np.isfinite((series.get("context") or {}).get("px_per_cm", np.nan))
        for kind, key, _title in self.specs:
            tile = self.tiles.get(key)
            if tile is None:
                continue
            if series is None or index >= len(series["time"]):
                tile.set_value("–", "")
                continue
            if kind in ("series", "plumb", "sway"):
                value = A.frame_value(series, key, index)
                cm = A.BY_KEY[key].unit == "cm"
                if cm and not scale_known:
                    tile.set_value("–", "needs the patient's height (session details)")
                    continue
                text = A.fmt_value(key, value)
                if kind == "plumb":
                    others = [("shoulder", "plumb_shoulder_cm"), ("hip", "plumb_hip_cm"), ("knee", "plumb_knee_cm")]
                    tile.set_value(text, " · ".join("%s %s" % (n, _num(A.frame_value(series, k, index), "%+.0f"))
                                                    for n, k in others) + " cm")
                    continue
                if kind == "sway":
                    sway = stats.get("sway") or {}
                    name = "hip" if key == "sway_hip_cm" else "neck"
                    path, rms = sway.get(name + "_path_cm"), sway.get(name + "_rms_cm")
                    cap = "path %s · RMS %s cm" % (_num(path, "%.0f" if not _nan(path) and path >= 100 else "%.1f"),
                                                   _num(rms, "%.1f" if not _nan(rms) and rms >= 10 else "%.2f"))
                    ratio = (romberg or {}).get(name + "_path_cm")
                    if ratio and not _nan(ratio[2]):           # eyes closed clip: the ratio first
                        cap = "closed / open ×%.2f · path %s cm" % (ratio[2], _num(path, "%.0f"))
                    tile.set_value(text, cap)
                    continue
                row = ranges.get(key)
                if row and row[4] and self.clip is not None and self.clip.kind == "video":
                    unit = "°" if A.BY_KEY[key].unit == "deg" else " cm"
                    signed = bool(A.BY_KEY[key].pos or A.BY_KEY[key].neg)
                    f = "%+.0f" if signed else "%.0f"
                    tile.set_value(text, "clip %s to %s%s" % (f % row[0], f % row[1], unit))
                else:
                    tile.set_value(text, "not seen" if not row or not row[4] else "")
            elif kind == "steps":
                m = stats.get("marching") or {}
                tile.set_value(str(m.get("steps_total", "–")),
                               "R %s · L %s · %s steps/min" % (m.get("steps_right", "–"), m.get("steps_left", "–"),
                                                               _num(m.get("cadence_steps_min"), "%.0f")))
            elif kind == "knee_lift":
                m = stats.get("marching") or {}
                if not scale_known:
                    tile.set_value("–", "needs the patient's height (session details)")
                    continue
                tile.set_value("R %s · L %s cm" % (_num(m.get("knee_lift_right_cm"), "%.0f"),
                                                  _num(m.get("knee_lift_left_cm"), "%.0f")),
                               "symmetry %s %% · foot R %s / L %s cm" % (
                                   _num(m.get("knee_lift_symmetry_pct"), "%+.0f"),
                                   _num(m.get("foot_lift_right_cm"), "%.0f"), _num(m.get("foot_lift_left_cm"), "%.0f")))
            elif kind == "gait_cadence":
                g = stats.get("gait") or {}
                if not g.get("walking"):
                    tile.set_value("–", "no walk across the picture")
                    continue
                tile.set_value("%s steps/min" % _num(g.get("cadence_steps_min"), "%.0f"),
                               "stride R %s · L %s s · step %s s" % (_num(g.get("stride_time_right_s"), "%.2f"),
                                                                     _num(g.get("stride_time_left_s"), "%.2f"),
                                                                     _num(g.get("step_time_s"), "%.2f")))
            elif kind == "gait_stance":
                g = stats.get("gait") or {}
                if not g.get("walking"):
                    tile.set_value("–", "no walk across the picture")
                    continue
                tile.set_value("R %s · L %s s" % (_num(g.get("stance_time_right_s"), "%.2f"),
                                                  _num(g.get("stance_time_left_s"), "%.2f")),
                               "swing R %s · L %s s · stance %s / %s %%" % (
                                   _num(g.get("swing_time_right_s"), "%.2f"), _num(g.get("swing_time_left_s"), "%.2f"),
                                   _num(g.get("stance_pct_right"), "%.0f"), _num(g.get("stance_pct_left"), "%.0f")))


class ViewPanel(QFrame):
    """The picture of one camera view; its values are in `tile_grid` (placed below both pictures)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("Transparent")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.icon = IconLabel("video", "muted", 15)
        head.addWidget(self.icon)
        self.caption = label("", "secondary")
        head.addWidget(self.caption)
        head.addStretch(1)
        self.file = label("", "caption")
        head.addWidget(self.file)
        lay.addLayout(head)
        self.view = ImageView(radius=10, placeholder="")
        self.view.setMinimumHeight(260)
        lay.addWidget(self.view, 1)
        self.tile_grid = TileGrid()
        self.view_name = "both"
        self.clip = None

    @property
    def tiles(self):
        return self.tile_grid.tiles

    def set_clip(self, view, clip):
        self.view_name, self.clip = view, clip
        self.caption.setText(VIEW_TITLES.get(view, "Camera") if clip.session else "Camera")
        self.icon.set_icon("video" if clip.kind == "video" else "image")
        self.file.setText(os.path.basename(clip.path))
        self.file.setToolTip(clip.path)

    def show_values(self, result, index, romberg=None):
        self.tile_grid.show_values(result, index, romberg)


# =====================================================================================================
# curves of the whole clip
# =====================================================================================================
class ParamCurves(QWidget):
    """Curve rows of the shown parameter groups, one column per camera view. Click = jump to that moment."""

    def __init__(self, on_seek, parent=None, row_height=None, toolbar=False):
        super().__init__(parent)
        from ui.plotting import PlotCanvas
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.canvas = PlotCanvas(self, figsize=(8, 3), min_size=(260, 120))
        if toolbar:
            from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
            lay.addWidget(NavigationToolbar2QT(self.canvas, self))
        lay.addWidget(self.canvas, 1)
        self._on_seek = on_seek
        self._lines = []
        self._rows = 0
        self.row_height = row_height
        self._pending = None
        self._last_draw = 0.0
        self._columns = []
        self._shown = []
        self.canvas.mpl_connect("button_press_event", self._clicked)
        self.canvas.layout_callback = self._layout
        self._ncols = 1
        self._titles = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._draw_cursor)
        theme.manager().changed.connect(lambda: self.set_data(self._columns, self._shown))

    def _layout(self, fig):
        """Fixed margins in pixels (tight_layout cannot fit many rows into a short chart)."""
        w = max(1.0, fig.get_figwidth() * fig.dpi)
        h = max(1.0, fig.get_figheight() * fig.dpi)
        left, right, bottom = 62.0 / w, 1.0 - 14.0 / w, min(0.4, 46.0 / h)
        top = 1.0 - min(0.3, (28.0 if self._titles else 10.0) / h)
        if top <= bottom:
            return
        n = max(1, self._ncols)
        gap = 74.0
        axis_w = max(10.0, (w * (right - left) - gap * (n - 1)) / n)
        rows = max(1, self._rows)
        axis_h = max(10.0, h * (top - bottom) / (rows * 1.0 + 0.32 * (rows - 1)))
        fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top, wspace=gap / axis_w,
                            hspace=min(1.0, 0.32 * max(1.0, 40.0 / axis_h)))

    @property
    def rows(self):
        return self._rows

    def set_row_height(self, px):
        self.row_height = int(px)
        self._fit_height()

    def _fit_height(self):
        if self.row_height:
            self.setFixedHeight(int(max(1, self._rows) * self.row_height + 58))

    def set_data(self, columns, shown):
        """columns: [(view, title, result or None)]; shown: parameter groups to draw."""
        self._columns, self._shown = list(columns), list(shown)
        fig = self.canvas.figure
        fig.clear()
        pal = theme.manager().plot_palette()
        fig.set_facecolor(pal["bg"])
        self._lines = []
        plans = []                         # per column: [(group title, [keys])]
        for col, (view, _title, result) in enumerate(self._columns):
            rows = []
            series = result["series"] if result is not None else None
            if series is not None and len(series["time"]) > 1:
                for group, gtitle, per_view in CURVE_ROWS:
                    if group not in shown:
                        continue
                    if group == "marching" and (col > 0 or not _marching_clip(result["clip"])):
                        continue                    # once, under the first video (like its tiles)
                    if group == "gait" and not _walking_clip(result["clip"]):
                        continue
                    views = ("front", "side") if view == "both" else (view,)
                    keys = []
                    for v in views:
                        keys += [k for k in per_view.get(v, []) if k not in keys]
                    keys = [k for k in keys if k + "_smooth" in series and np.isfinite(series[k + "_smooth"]).any()]
                    if keys:
                        rows.append((gtitle, keys))
            plans.append(rows)
        self._rows = max((len(p) for p in plans), default=0)
        self._fit_height()
        if not self._rows:
            self.canvas.draw_idle()
            return
        ncols = len(plans)
        self._ncols, self._titles = ncols, ncols > 1
        axes = fig.subplots(self._rows, ncols, sharex=True, squeeze=False)
        t_end = 0.0
        for c, rows in enumerate(plans):
            series = self._columns[c][2]["series"] if self._columns[c][2] is not None else None
            for r in range(self._rows):
                ax = axes[r][c]
                if r >= len(rows) or series is None:
                    ax.set_visible(False)
                    continue
                gtitle, keys = rows[r]
                t = series["time"]
                t_end = max(t_end, float(t[-1]) if len(t) else 0.0)
                ax.set_facecolor(pal["plot_bg"])
                ax.tick_params(colors=pal["muted"], labelsize=8)
                for spine in ax.spines.values():
                    spine.set_color(pal["spine"])
                ax.grid(True, color=pal["grid"], linewidth=0.6)
                for k in keys:
                    name = LEGEND.get(k) or ("Right" if k.startswith("right_") else "Left" if k.startswith("left_")
                                            else A.BY_KEY[k].title)
                    ax.plot(t, series[k + "_smooth"], color=CURVE_COLORS.get(k, pal["fg"]), linewidth=1.3, label=name)
                if any(A.BY_KEY[k].pos for k in keys):
                    ax.axhline(0.0, color=pal["spine"], linewidth=0.8)
                if "right_heel_cm" in keys:          # heel strikes
                    for side, color in (("right", RIGHT), ("left", LEFT)):
                        flag = series.get(side + "_heel_strike")
                        if flag is not None:
                            for i in np.nonzero(flag)[0]:
                                ax.axvline(t[i], color=color, linewidth=0.7, linestyle=":")
                ax.set_ylabel(gtitle, color=pal["muted"], fontsize=8)
                leg = ax.legend(loc="upper left", fontsize=7, ncol=4, frameon=False, borderaxespad=0.1,
                                handlelength=1.4)
                for text in leg.get_texts():
                    text.set_color(pal["fg"])
                if r == 0 and ncols > 1:
                    ax.set_title(self._columns[c][1], color=pal["fg"], fontsize=9)
                self._lines.append(ax.axvline(0.0, color=pal["accent"], linewidth=1.2))
            last = min(len(rows), self._rows) - 1
            if last >= 0:
                axes[last][c].set_xlabel("time (s)", color=pal["muted"], fontsize=8)
                axes[last][c].tick_params(labelbottom=True)
        for row in axes:
            for ax in row:
                if ax.get_visible() and t_end > 0:
                    ax.set_xlim(0.0, t_end)
        self.canvas.relayout()

    def set_time(self, seconds):
        """Move the cursor (redrawn at most ~6 times a second)."""
        if not self._lines:
            return
        self._pending = float(seconds)
        wait = 0.16 - (time.monotonic() - self._last_draw)
        if wait <= 0:
            self._draw_cursor()
        elif not self._timer.isActive():
            self._timer.start(int(wait * 1000) + 1)

    def _draw_cursor(self):
        if self._pending is None:
            return
        for line in self._lines:
            line.set_xdata([self._pending, self._pending])
        self._last_draw = time.monotonic()
        self.canvas.draw_idle()

    def _clicked(self, event):
        if event.xdata is None or event.button != 1:
            return
        tb = getattr(self.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return                          # zooming / panning in the big window
        self._on_seek(float(event.xdata))


class HeightGrip(QWidget):
    """A thin bar under the chart: drag it to make the curve rows taller or shorter."""

    def __init__(self, curves, on_done):
        super().__init__()
        self.curves, self.on_done = curves, on_done
        self.setFixedHeight(12)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setToolTip("Drag to make the curves taller or shorter")
        self._start = None

    def paintEvent(self, event):
        from PySide6.QtGui import QColor, QPainter
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QColor(theme.manager().t.muted)
        c.setAlpha(150)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        w = 46
        p.drawRoundedRect((self.width() - w) // 2, 4, w, 4, 2, 2)

    def mousePressEvent(self, event):
        self._start = (event.globalPosition().y(), self.curves.row_height or 130)

    def mouseMoveEvent(self, event):
        if self._start is None:
            return
        y0, h0 = self._start
        rows = max(1, self.curves.rows)
        h = int(min(600, max(60, h0 + (event.globalPosition().y() - y0) / rows)))
        self.curves.set_row_height(h)

    def mouseReleaseEvent(self, event):
        if self._start is not None:
            self._start = None
            self.on_done(self.curves.row_height)


class CurvesWindow(QDialog):
    """The curves in a window of their own: as big as the screen allows, with zoom and pan."""

    def __init__(self, page):
        super().__init__(page)
        self.setWindowTitle("Pose Analysis - curves")
        self.page = page
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 10, 10, 10)
        self.curves = ParamCurves(page.seek_time, self, row_height=None, toolbar=True)
        lay.addWidget(self.curves, 1)
        lay.addWidget(label("Zoom with the magnifier, move with the cross, Home = back to the whole clip. A plain click "
                            "jumps the videos to that moment.", "caption", wrap=True))
        self.resize(1200, 820)

    def refresh(self):
        self.curves.set_data(self.page.curve_columns(), self.page.shown_groups())


# =====================================================================================================
# header
# =====================================================================================================
class ClipHeader(QFrame):
    """Title, badges, facts and the buttons of the clip shown."""

    def __init__(self, page):
        super().__init__()
        self.setObjectName("Card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 14, 14)
        lay.setSpacing(8)
        top = QHBoxLayout()
        top.setSpacing(10)
        self.icon = IconLabel("video", "accent", 24)
        top.addWidget(self.icon)
        self.title = label("", "h2")
        top.addWidget(self.title)
        self.view_badge = badge("", "neutral")
        top.addWidget(self.view_badge)
        self.state = badge("", "neutral")
        top.addWidget(self.state)
        top.addStretch(1)
        lay.addLayout(top)
        self.meta = label("", "secondary", wrap=True)
        lay.addWidget(self.meta)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.analyse = button("  Analyse", icon="wand", variant="primary", icon_size=15,
                              tooltip="Find the person and their joints in every frame (OpenPose BODY_25)")
        self.cancel = button("  Cancel", icon="x", icon_size=14)
        self.export = button("  Export skeleton video", icon="video", icon_size=15,
                             tooltip="Write front_skeleton_<test>.mp4 / side_skeleton_<test>.mp4 next to the clips: "
                                     "the picture with the skeleton next to the skeleton alone with the values")
        self.params = button("  Parameters", icon="sliders-horizontal", icon_size=15,
                             tooltip="Choose the values and curves shown here (the CSV files always have all of them)")
        self.folder = button("  Open folder", icon="folder-open", icon_size=15)
        self.session = button("  Session", icon="sessions", icon_size=15, tooltip="Open the session in Data Retrieval")
        self.delete = button("  Delete analysis", icon="trash", variant="ghost", icon_size=15,
                             tooltip="Delete the analysis files of this clip (the videos themselves stay)")
        for b in (self.analyse, self.cancel, self.export, self.params, self.folder, self.session):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.delete)
        lay.addLayout(row)
        prog = QHBoxLayout()
        prog.setSpacing(10)
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        prog.addWidget(self.progress, 1)
        self.progress_text = label("", "caption")
        prog.addWidget(self.progress_text)
        self.progress_row = QWidget()
        self.progress_row.setObjectName("Transparent")
        self.progress_row.setLayout(prog)
        prog.setContentsMargins(0, 0, 0, 0)
        self.progress_row.setVisible(False)
        lay.addWidget(self.progress_row)
        self.analyse.clicked.connect(page.analyse_current)
        self.cancel.clicked.connect(page.cancel_current)
        self.export.clicked.connect(page.export_current)
        self.params.clicked.connect(page.parameters_menu)
        self.folder.clicked.connect(page.open_current_folder)
        self.session.clicked.connect(page.open_current_session)
        self.delete.clicked.connect(page.delete_current)


# =====================================================================================================
# the page
# =====================================================================================================
class PosePage(QWidget):
    TITLE = "Pose Analysis"
    SUBTITLE = "The front and side camera clips of every test, with the skeleton and joint angles found by OpenPose."

    def __init__(self, app):
        super().__init__()
        self.setObjectName("Page")
        self.app = app
        self.manager = getattr(app, "pose", None)
        self.base_directory = app.settings["base_directory"]
        self._data = None
        self._status = {}                  # clip key -> "done" | "none"
        self._items = {}                   # take key -> tree item
        self._takes = {}                   # take key -> Take
        self._take_of = {}                 # clip key -> take key
        self._outside = []                 # files opened with Open file... (this run only)
        self._scan_token = 0
        self._last_scan = 0.0
        self._dirty = True
        self._pending_select = None        # a session folder or a clip / take key to select after the next scan
        self.take = None                   # Take shown
        self.results = {}                  # clip key -> its analysis (pose/clips.load_result) or None
        self._romberg = {}                 # clip key -> eyes closed / open ratios
        self._result_token = 0
        self.readers = {}                  # clip key -> _Reader (twins share one)
        self.stills = {}                   # clip key -> picture of a still
        self.index = 0
        self.count = 0
        self.fps = 30.0
        self._play_t0 = None
        self._play_i0 = 0
        self._export = None                # TaskHandle of a skeleton-video export
        self._export_keys = []
        self._live_preview_at = 0.0
        self._curves_window = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(26, 22, 26, 18)
        outer.setSpacing(16)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label(self.TITLE, "h1"))
        titles.addWidget(label(self.SUBTITLE, "secondary"))
        outer.addLayout(titles)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        outer.addWidget(self.splitter, 1)

        # ---------------- browser ----------------
        browser = Card("Camera Clips", icon="camera", padding=12, spacing=10)
        browser.setMinimumWidth(260)
        self.refresh_btn = button("", icon="refresh", variant="ghost", size="sm", icon_size=15,
                                  tooltip="Look for new clips  (F5)")
        self.refresh_btn.clicked.connect(lambda: self.refresh(force=True))
        browser.actions.addWidget(self.refresh_btn)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search patients or dates")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._filter)
        browser.add(self.search)
        self.tree = QTreeWidget()
        self.tree.setObjectName("SessionTree")
        self.tree.setHeaderHidden(True)
        self.tree.setColumnCount(1)
        self.tree.setIndentation(16)
        self.tree.setMouseTracking(True)
        self.tree.setItemDelegate(TreeDelegate(self.tree))
        self.tree.setUniformRowHeights(True)
        self.tree.itemSelectionChanged.connect(self._selection_changed)
        browser.add(self.tree, 1)
        self.browser_empty = EmptyState("camera", "No camera clips yet",
                                        "Tests recorded with the cameras on appear here. Settings → Cameras & Pose "
                                        "chooses the cameras.")
        self.browser_empty.setVisible(False)
        browser.add(self.browser_empty, 1)
        self.count_label = label("", "caption")
        browser.add(self.count_label)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.all_btn = button("  Analyse all", icon="wand", variant="primary", icon_size=15,
                              tooltip="Analyse every clip that has no analysis yet, one after the other")
        self.all_btn.clicked.connect(self.analyse_all)
        row.addWidget(self.all_btn, 1)
        self.file_btn = button("  Open file…", icon="file", icon_size=15,
                               tooltip="Analyse any video or picture (it is not added to a session)")
        self.file_btn.clicked.connect(self.open_file)
        row.addWidget(self.file_btn, 1)
        browser.add_layout(row)
        self.splitter.addWidget(browser)

        # ---------------- display ----------------
        right = QWidget()
        right.setObjectName("Transparent")
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(14)

        self.model_card = Card("OpenPose model not installed", icon="alert", padding=14, spacing=8)
        self.model_text = label("", "secondary", wrap=True, selectable=True)
        self.model_card.add(self.model_text)
        mrow = QHBoxLayout()
        self.model_btn = button("  Get the model (105 MB)", icon="wand", variant="primary", icon_size=15,
                                tooltip="Copy it from another folder on this PC (Gait Pose Studio), else download it")
        self.model_btn.clicked.connect(self._fetch_model)
        mrow.addWidget(self.model_btn)
        self.model_progress = QProgressBar()
        self.model_progress.setTextVisible(False)
        self.model_progress.setFixedHeight(8)
        self.model_progress.setVisible(False)
        mrow.addWidget(self.model_progress, 1)
        self.model_progress_text = label("", "caption")
        mrow.addWidget(self.model_progress_text)
        mrow.addStretch(0)
        self.model_card.add_layout(mrow)
        self.model_card.setVisible(False)
        rl.addWidget(self.model_card)

        self.header = ClipHeader(self)
        self.header.setVisible(False)
        rl.addWidget(self.header)

        self.stack = QStackedWidget()
        rl.addWidget(self.stack, 1)
        self.placeholder = EmptyState("camera", "Select a clip",
                                      "Pick a patient → session → clip in the Camera Clips panel. Clips are analysed "
                                      "by themselves after a test when Settings → Cameras & Pose says so.")
        self.stack.addWidget(self.placeholder)

        self.clip_view = QWidget()
        self.clip_view.setObjectName("Transparent")
        cv_lay = QVBoxLayout(self.clip_view)
        cv_lay.setContentsMargins(0, 0, 0, 0)
        cv_lay.setSpacing(12)
        viewer_card = Card(padding=10, spacing=8)
        self.panel_row = QHBoxLayout()
        self.panel_row.setSpacing(12)
        self.panels = [ViewPanel(), ViewPanel()]
        for p in self.panels:
            self.panel_row.addWidget(p, 1)
        viewer_card.add_layout(self.panel_row, 1)
        self.tile_row = QHBoxLayout()            # the values: under the pictures, one grid per view
        self.tile_row.setSpacing(12)
        for p in self.panels:
            self.tile_row.addWidget(p.tile_grid, 1, Qt.AlignmentFlag.AlignTop)
        transport = QHBoxLayout()
        transport.setSpacing(10)
        self.play_btn = button("", icon="play", size="sm", icon_size=15, tooltip="Play / pause  (Space)")
        self.play_btn.clicked.connect(self.toggle_play)
        transport.addWidget(self.play_btn)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.valueChanged.connect(self._slider_moved)
        transport.addWidget(self.slider, 1)
        self.time_label = label("", "caption")
        self.time_label.setMinimumWidth(130)
        transport.addWidget(self.time_label)
        self.skeleton = ToggleSwitch("Skeleton", True)
        self.skeleton.toggled.connect(lambda _on: self._show(self.index))
        transport.addWidget(self.skeleton)
        viewer_card.add_layout(transport)
        viewer_card.add_layout(self.tile_row)
        cv_lay.addWidget(viewer_card)
        self.quality = label("", "secondary", wrap=True)
        cv_lay.addWidget(self.quality)
        self.curves_card = Card("Curves over the clip", icon="chart", padding=12, spacing=6,
                                subtitle="Smoothed. Click a curve to jump to that moment · drag the bar below the "
                                         "curves to make them taller.")
        self.enlarge_btn = button("  Enlarge", icon="external", variant="ghost", size="sm", icon_size=14,
                                  tooltip="Open the curves in a window of their own, with zoom")
        self.enlarge_btn.clicked.connect(self.open_curves_window)
        self.curves_card.actions.addWidget(self.enlarge_btn)
        self.curves = ParamCurves(self.seek_time, row_height=int(app_settings.get("pose_chart_row_height", 130)))
        self.curves_card.add(self.curves)
        self.grip = HeightGrip(self.curves, self._row_height_chosen)
        self.curves_card.add(self.grip)
        self.curves_empty = label("Nothing to draw: the parameters shown (Parameters) have no curves for this clip.",
                                  "caption", wrap=True)
        self.curves_card.add(self.curves_empty)
        cv_lay.addWidget(self.curves_card)
        cv_lay.addStretch(1)
        # a small screen scrolls instead of squeezing the pictures and the curves on top of each other
        self.clip_scroll = QScrollArea()
        self.clip_scroll.setWidgetResizable(True)
        self.clip_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.clip_scroll.setWidget(self.clip_view)
        self.stack.addWidget(self.clip_scroll)

        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([300, 1200])

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)

        if self.manager is not None:
            self.manager.changed.connect(self._job_changed)
            self.manager.progress.connect(self._job_progress)
            self.manager.preview.connect(self._job_preview)
            self.manager.library_changed.connect(self.mark_dirty)
            self.manager.model_changed.connect(self._refresh_model_card)
        theme.manager().changed.connect(self._repaint_tree)
        self._refresh_model_card()

    # ======================================================================== compatibility (one clip)
    @property
    def clip(self):
        """The first clip of the take shown (the front one), or None."""
        return self.take.first if self.take is not None else None

    @property
    def result(self):
        return self.results.get(self.take.first.key) if self.take is not None else None

    @property
    def tiles(self):
        return self.panels[0].tiles

    # ======================================================================== page hooks
    def on_shown(self):
        if self._dirty or time.monotonic() - self._last_scan > 20:
            self.refresh()
        self._refresh_model_card()

    def mark_dirty(self):
        self._dirty = True
        if self.isVisible():
            self.refresh()

    def set_base_directory(self, path):
        self.base_directory = path
        self._close_take()
        self.mark_dirty()

    def select_session(self, folder):
        """Show the clips of the session at `folder` (Data Collection / Data Retrieval -> Pose Analysis)."""
        self._pending_select = _norm(folder)
        self.refresh(force=True)

    def print_report(self):              # Ctrl+P from this page: nothing to print here
        self.app.set_status("Pose Analysis has no report - its tables are the CSV / Excel files of each clip.")

    def shutdown(self):
        self._timer.stop()
        if self._export is not None:
            self._export.cancel.set()
        self._close_readers()

    def settings_changed(self):
        """Settings -> Cameras & Pose changed what is shown."""
        if self.take is not None:
            self._layout_panels()
            self._refresh_curves()
            self._show(self.index)

    def exporting_clips(self):
        """Clips whose skeleton video is being written by this page (the Drive upload waits for them)."""
        if self._export is None:
            return []
        return [c for t in self._takes.values() for c in t.clips if c.key in self._export_keys]

    # ======================================================================== shown parameters
    def shown_groups(self):
        return C.shown_groups(lambda key, default=None: self.app.settings.get(key, app_settings.get(key, default)))

    def _set_group(self, key, on):
        name = "pose_show_" + key
        self.app.settings[name] = bool(on)
        app_settings.update(**{name: bool(on)})
        self.settings_changed()

    def parameters_menu(self):
        menu = QMenu(self)
        shown = set(self.shown_groups())
        for key, title, _views, _default in A.GROUPS:
            act = QAction(title, menu)
            act.setCheckable(True)
            act.setChecked(key in shown)
            act.toggled.connect(lambda on, key=key: self._set_group(key, on))
            menu.addAction(act)
        menu.addSeparator()
        note = menu.addAction("The CSV files always have every parameter")
        note.setEnabled(False)
        more = menu.addAction("Settings → Cameras & Pose…")
        more.triggered.connect(lambda: self.app.open_settings("Cameras & Pose") if hasattr(self.app, "open_settings")
                               else None)
        b = self.header.params
        menu.exec(b.mapToGlobal(b.rect().bottomLeft()))

    def _row_height_chosen(self, px):
        self.app.settings["pose_chart_row_height"] = int(px)
        app_settings.update(pose_chart_row_height=int(px))

    def open_curves_window(self):
        if self._curves_window is None:
            self._curves_window = CurvesWindow(self)
        self._curves_window.refresh()
        self._curves_window.show()
        self._curves_window.raise_()

    # ======================================================================== scanning
    def refresh(self, force=False):
        self._scan_token += 1
        token = self._scan_token
        base = self.base_directory
        self.refresh_btn.setEnabled(False)

        def done(data):
            if token != self._scan_token:
                return
            self.refresh_btn.setEnabled(True)
            self._dirty = False
            self._last_scan = time.monotonic()
            self._fill(data)

        def failed(detail):
            if token == self._scan_token:
                self.refresh_btn.setEnabled(True)
                self.app.set_status(f"The camera clips could not be listed: {detail}", "error")

        workers.run_task(scan_clips, base, on_done=done, on_error=failed, owner=self)

    def _fill(self, data):
        self._data = data
        tree = self.tree
        expanded = set()
        for i in range(tree.topLevelItemCount()):
            it = tree.topLevelItem(i)
            if it.isExpanded():
                expanded.add(it.text(0))
            for j in range(it.childCount()):
                if it.child(j).isExpanded():
                    expanded.add((it.text(0), it.child(j).text(0)))
        selected = self._pending_select or (self.take.key if self.take is not None else None)
        tree.blockSignals(True)
        tree.clear()
        self._items = {}
        self._takes = {}
        self._take_of = {}
        m = theme.manager()
        bold = QFont(tree.font())
        bold.setWeight(QFont.Weight.DemiBold)
        select_item = None

        def matches(take):
            return selected and (selected == take.key or take.has(selected))

        n_takes = n_sessions = 0
        for patient, found in data or []:
            p_item = QTreeWidgetItem([patient])
            p_item.setData(0, ROLE, ("patient", patient))
            p_item.setIcon(0, icons.get("user", m.t.text2, 16))
            p_item.setFont(0, bold)
            tree.addTopLevelItem(p_item)
            total = 0
            for ref, takes, states in found:
                n_sessions += 1
                s_text = _session_text(ref)
                s_item = QTreeWidgetItem([s_text])
                s_item.setData(0, ROLE, ("session", ref))
                s_item.setData(0, COUNT_ROLE, str(len(takes)))
                s_item.setIcon(0, icons.get(KIND_ICON.get(ref.kind, "footprint"), m.t.text2, 16))
                s_item.setToolTip(0, f"{C.KIND_TITLES.get(ref.kind, ref.kind)} · {ref.label}\n{ref.path}")
                p_item.addChild(s_item)
                for take in takes:
                    for c in take.clips:
                        self._status[c.key] = states.get(c.key, "none")
                    item = self._take_item(take)
                    s_item.addChild(item)
                    total += 1
                    if matches(take) or (selected == _norm(ref.path) and select_item is None):
                        if select_item is None or matches(take):
                            select_item = item
                if (patient, s_text) in expanded or (select_item is not None and select_item.parent() is s_item):
                    s_item.setExpanded(True)
            n_takes += total
            p_item.setData(0, COUNT_ROLE, str(total))
            if patient in expanded:
                p_item.setExpanded(True)
        if self._outside:
            o_item = QTreeWidgetItem(["Other files"])
            o_item.setData(0, ROLE, ("patient", ""))
            o_item.setIcon(0, icons.get("file", m.t.text2, 16))
            o_item.setFont(0, bold)
            o_item.setData(0, COUNT_ROLE, str(len(self._outside)))
            tree.addTopLevelItem(o_item)
            for take in self._outside:
                for c in take.clips:
                    self._status[c.key] = C.status(c)
                item = self._take_item(take)
                o_item.addChild(item)
                if matches(take):
                    select_item = item
            o_item.setExpanded(True)
            n_takes += len(self._outside)
        tree.blockSignals(False)
        empty = not n_takes
        tree.setVisible(not empty)
        self.browser_empty.setVisible(empty)
        if data is None:
            self.browser_empty.set("Data folder not found", f"{self.base_directory}\nSettings → General chooses it.",
                                   "folder")
        else:
            self.browser_empty.set("No camera clips yet", "Tests recorded with the cameras on appear here. "
                                   "Settings → Cameras & Pose chooses the cameras.", "camera")
        self.count_label.setText(f"{n_sessions} session{'s' if n_sessions != 1 else ''} · {n_takes} clip"
                                 f"{'s' if n_takes != 1 else ''}" if n_takes else "")
        self._refresh_all_button()
        self._filter(self.search.text())
        pending = self._pending_select
        self._pending_select = None
        if select_item is not None:
            parent = select_item.parent()
            while parent is not None:
                parent.setExpanded(True)
                parent = parent.parent()
            tree.setCurrentItem(select_item)
            tree.scrollToItem(select_item)
            take = select_item.data(0, ROLE)[1]
            if pending is not None or self.take is None or self.take.key != take.key:
                self.open_take(take)
            else:
                self.take = take                 # same files, fresh facts
                self._refresh_header()
        elif self.take is not None and not self.take.exists:
            self._close_take()

    def _take_item(self, take):
        m = theme.manager()
        item = QTreeWidgetItem([_clip_text(take.first)])
        item.setData(0, ROLE, ("take", take))
        item.setIcon(0, icons.get("video" if take.kind == "video" else "image", m.t.muted, 15))
        item.setToolTip(0, take.view_text + "\n" + "\n".join(c.path for c in take.clips))
        item.setData(0, STATUS_ROLE, self._dot(take))
        self._items[take.key] = item
        self._takes[take.key] = take
        for c in take.clips:
            self._take_of[c.key] = take.key
        return item

    def _take_state(self, take):
        """'running' | 'queued' | 'failed' | 'done' | 'partial' | 'none'"""
        states = [self.manager.state(c.key) if self.manager is not None else None for c in take.clips]
        for s in ("running", "queued", "failed"):
            if s in states:
                return s
        done = [self._status.get(c.key) == "done" for c in take.clips]
        return "done" if all(done) else "partial" if any(done) else "none"

    def _dot(self, take):
        state = self._take_state(take)
        return {"running": "running", "queued": "queued", "failed": "partial", "done": "processed"}.get(state, "none")

    def _update_item(self, key):
        tkey = self._take_of.get(key, key)
        item = self._items.get(tkey)
        take = self._takes.get(tkey)
        if item is not None and take is not None:
            item.setData(0, STATUS_ROLE, self._dot(take))

    def _repaint_tree(self):
        m = theme.manager()

        def walk(item):
            kind, value = item.data(0, ROLE) or (None, None)
            if kind == "patient":
                item.setIcon(0, icons.get("user" if value else "file", m.t.text2, 16))
            elif kind == "session":
                item.setIcon(0, icons.get(KIND_ICON.get(value.kind, "footprint"), m.t.text2, 16))
            elif kind == "take":
                item.setIcon(0, icons.get("video" if value.kind == "video" else "image", m.t.muted, 15))
            for i in range(item.childCount()):
                walk(item.child(i))

        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))

    def _filter(self, text):
        text = (text or "").strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            p_item = self.tree.topLevelItem(i)
            p_match = not text or text in p_item.text(0).lower()
            any_child = False
            for j in range(p_item.childCount()):
                s_item = p_item.child(j)
                show = p_match or text in s_item.text(0).lower()
                s_item.setHidden(not show)
                any_child = any_child or show
            p_item.setHidden(not (p_match or any_child))

    def _selection_changed(self):
        items = self.tree.selectedItems()
        if not items:
            return
        kind, value = items[0].data(0, ROLE) or (None, None)
        if kind == "take":
            if self.take is None or self.take.key != value.key:
                self.open_take(value)
        elif kind == "session" and items[0].childCount():
            items[0].setExpanded(True)
            self.tree.setCurrentItem(items[0].child(0))
        elif kind == "patient":
            items[0].setExpanded(True)

    def _waiting_clips(self):
        return [c for t in self._takes.values() for c in t.clips if self._status.get(c.key) != "done"
                and (self.manager is None or self.manager.state(c.key) not in ("queued", "running"))]

    def _refresh_all_button(self):
        waiting = self._waiting_clips()
        self.all_btn.setEnabled(bool(waiting) and self.manager is not None)
        self.all_btn.setToolTip(f"Analyse the {len(waiting)} video{'s' if len(waiting) != 1 else ''} that have no "
                                f"analysis yet, one after the other" if waiting else "Every clip is analysed.")

    # ======================================================================== the take shown
    def open_take(self, take):
        self.pause()
        self._close_readers()
        self.take = take
        self.results = {}
        self._romberg = {}
        self.index = 0
        self.count = 1
        first = take.first
        self.fps = float(first.fps or 30.0)
        for _view, clip in take.panels():
            if clip.kind == "video":
                twin = next((r for k, r in self.readers.items()
                             if clip.same_as and os.path.basename(self._clip(k).path) == clip.same_as), None)
                reader = twin if twin is not None else _Reader(clip.path)
                self.readers[clip.key] = reader
            else:
                try:
                    self.stills[clip.key] = M.imread(clip.path)
                except Exception:
                    self.stills[clip.key] = None
        main = self.readers.get(first.key)
        if first.kind == "video" and main is not None and main.ok:
            self.count = max(1, main.count or int(first.frames or 1))
            self.fps = float(first.fps or main.fps)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, self.count - 1))
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        video = take.kind == "video"
        for w in (self.play_btn, self.slider):
            w.setVisible(video)
        self.header.setVisible(True)
        self.stack.setCurrentWidget(self.clip_scroll)
        self._layout_panels()
        self._refresh_curves()
        self._refresh_header()
        self._show(0)
        self._load_results()

    def _clip(self, key):
        if self.take is not None:
            for c in self.take.clips:
                if c.key == key:
                    return c
        take = self._takes.get(self._take_of.get(key, ""))
        return next((c for c in take.clips if c.key == key), None) if take is not None else None

    def _layout_panels(self):
        take = self.take
        if take is None:
            return
        panels = take.panels()
        shown = self.shown_groups()
        two = len(panels) > 1
        for i, panel in enumerate(self.panels):
            if i < len(panels):
                view, clip = panels[i]
                panel.set_clip(view, clip)
                panel.tile_grid.set_tiles(tile_specs(view, shown, clip, first=(i == 0)), clip, columns=3 if two else 6)
                panel.setVisible(True)
            else:
                panel.setVisible(False)
                panel.tile_grid.setVisible(False)

    def curve_columns(self):
        if self.take is None:
            return []
        return [(view, VIEW_TITLES.get(view, "Camera"), self.results.get(clip.key))
                for view, clip in self.take.panels()]

    def _refresh_curves(self):
        video = self.take is not None and self.take.kind == "video"
        self.curves_card.setVisible(video)
        if not video:
            return
        self.curves.set_data(self.curve_columns(), self.shown_groups())
        has = self.curves.rows > 0
        self.curves.setVisible(has)
        self.grip.setVisible(has)
        self.enlarge_btn.setEnabled(has)
        self.curves_empty.setVisible(not has and any(r is not None for r in self.results.values()))
        if self._curves_window is not None and self._curves_window.isVisible():
            self._curves_window.refresh()
        self.curves.set_time(self.index / self.fps if self.fps else 0.0)

    def _close_readers(self):
        seen = set()
        for reader in self.readers.values():
            if id(reader) not in seen:
                seen.add(id(reader))
                reader.close()
        self.readers = {}
        self.stills = {}

    def _close_take(self):
        self.pause()
        self._close_readers()
        self.take = None
        self.results = {}
        self.header.setVisible(False)
        self.stack.setCurrentWidget(self.placeholder)

    def _load_results(self):
        take = self.take
        self._result_token += 1
        token = self._result_token
        if take is None:
            return

        def work():
            out, romberg, upgraded = {}, {}, False
            for clip in take.clips:
                idle = self.manager is None or self.manager.state(clip.key) is None
                r = C.load_result(clip, upgrade=idle)          # old tables are rewritten only when no job runs
                out[clip.key] = r
                if r is not None:
                    upgraded = upgraded or bool(r.get("upgraded"))
                    try:
                        romberg[clip.key] = C.romberg_of(clip) if clip.name == "EyesClosed" else {}
                    except Exception:
                        romberg[clip.key] = {}
            return out, romberg, upgraded

        def done(res):
            out, romberg, upgraded = res
            if token != self._result_token or self.take is None or self.take.key != take.key:
                return
            self.results = out
            self._romberg = romberg
            for clip in take.clips:
                self._status[clip.key] = "done" if out.get(clip.key) is not None else "none"
            self._update_item(take.key)
            self._refresh_curves()
            self._refresh_header()
            self._show(self.index)
            if upgraded and take.session and hasattr(self.app, "sync_cloud_session"):
                self.app.sync_cloud_session(take.session, "pose tables")   # 1.2 tables written from old keypoints

        workers.run_task(work, on_done=done, owner=self,
                         on_error=lambda d: self.app.set_status(f"The analysis could not be read: {d}", "error"))

    def _refresh_header(self):
        take = self.take
        h = self.header
        if take is None:
            return
        clip = take.first
        h.icon.set_icon("video" if take.kind == "video" else "image")
        h.title.setText(_clip_text(clip) if clip.session else os.path.basename(clip.path))
        set_badge(h.view_badge, take.view_text if clip.session else "Camera", "neutral")
        state = self._take_state(take)
        job = None
        if self.manager is not None:
            job = next((self.manager.job(c.key) for c in take.clips
                        if self.manager.state(c.key) in ("running", "queued", "failed")), None)
        if state == "running":
            paused = job is not None and job.paused
            set_badge(h.state, "Waiting for the test to finish" if paused else "Analysing",
                      "warning" if paused else "accent")
        elif state == "queued":
            set_badge(h.state, "Waiting to be analysed", "neutral")
        elif state == "failed":
            set_badge(h.state, "Analysis failed", "warning")
        elif state == "done":
            set_badge(h.state, "Analysed", "success")
        elif state == "partial":
            set_badge(h.state, "Partly analysed", "warning")
        else:
            set_badge(h.state, "Not analysed", "neutral")
        done = state == "done"
        facts = []
        if clip.session:
            parts = os.path.normpath(clip.session).split(os.sep)
            facts.append(" / ".join(parts[-3:]))
        if take.kind == "video":
            seconds = (self.count / self.fps) if self.fps else 0
            facts.append(f"{_fmt_time(seconds)} · {self.count} frames · {self.fps:.0f} fps")
        else:
            facts.append("still picture")
        sources = []
        for c in take.clips:
            if c.source and c.source not in sources:
                sources.append(c.source)
        facts += sources
        info = (self.result or {}).get("info") or {}
        if info.get("seconds"):
            facts.append(f"analysed in {info['seconds']:.0f} s · {info.get('speed_label', '')} · "
                         f"{info.get('ms_per_pass', 0):.0f} ms a frame")
        shared = any(((self.results.get(c.key) or {}).get("info") or {}).get("keypoints_from") for c in take.clips)
        if shared:
            facts.append("one camera: OpenPose ran once for both files")
        h.meta.setText("   ·   ".join(x for x in facts if x))
        busy = state in ("queued", "running")
        h.analyse.setVisible(not busy)
        h.analyse.setText("  Analyse again" if done else ("  Try again" if state == "failed" else "  Analyse"))
        h.analyse.setEnabled(self.manager is not None)
        h.cancel.setVisible(busy)
        exporting = self._export is not None and any(k in self._export_keys for k in take.keys)
        h.export.setVisible(take.kind == "video")
        analysed = [c for c in take.clips if self.results.get(c.key) is not None]
        h.export.setEnabled(bool(analysed) and not busy and not exporting)
        names = [os.path.basename(c.skeleton_file() or c.files()["skeleton"]) for c in take.clips]
        h.export.setToolTip("Write " + " and ".join(names) + " next to the clips: the picture with the skeleton next "
                            "to the skeleton alone with the values shown here")
        h.export.setText("  Exporting…" if exporting else "  Export skeleton video")
        h.session.setVisible(bool(clip.session))
        h.delete.setVisible(bool(analysed) and not busy)
        if state == "failed" and job is not None:
            h.progress_row.setVisible(True)
            h.progress.setRange(0, 1)
            h.progress.setValue(0)
            h.progress_text.setText(job.error[:120])
            h.progress_text.setToolTip(job.error)
        elif busy:
            h.progress_row.setVisible(True)
            running = None
            if self.manager is not None:
                running = next((self.manager.job(c.key) for c in take.clips
                                if self.manager.state(c.key) == "running"), None)
            j = running or job
            if j is not None and j.total:
                h.progress.setRange(0, max(1, j.total))
                h.progress.setValue(j.done)
            else:
                h.progress.setRange(0, 0)               # busy, size unknown
            h.progress_text.setText(self._job_text(j, "running" if running is not None else state))
        elif not exporting:
            h.progress_row.setVisible(False)
        texts = []
        for view, c in take.panels():
            r = self.results.get(c.key)
            if r is not None:
                prefix = "" if len(take.clips) == 1 else ("Front: " if view == "front" else "Side: ")
                texts.append(prefix + C.headline(r))
        if texts:
            text = "  ".join(texts)
            if clip.session:
                text += "  " + C.TRUST["both" if len(take.clips) > 1 else clip.view]
            if any(not np.isfinite(r["series"].get("context", {}).get("px_per_cm", np.nan))
                   for r in self.results.values() if r is not None):
                text += "  Values in cm need the patient's height in the session details."
            self.quality.setText(text)
            self.quality.setVisible(True)
            low = [r for r in self.results.values() if r is not None and r["quality"].get("detection_pct", 100) < 60]
            self.quality.setToolTip("The person was missed in many frames: check that the whole body is in the picture "
                                    "and well lit." if low else "")
        elif busy:
            self.quality.setText("The skeleton appears here as the clip is analysed.")
            self.quality.setVisible(True)
        else:
            self.quality.setText("Not analysed yet - press Analyse. Fast / Balanced / Most accurate: Settings → "
                                 "Cameras & Pose." if self.manager is not None else "")
            self.quality.setVisible(True)
        self._refresh_all_button()

    def _job_text(self, job, state):
        if state == "queued":
            ahead = self.manager.queued_count() if self.manager is not None else 0
            return f"waiting · {ahead} in the queue" if ahead > 1 else "waiting"
        if job is None:
            return ""
        if job.paused:
            return "waits while the test is recorded"
        view = f"{job.clip.view} · " if job.clip.view in ("front", "side") else ""
        if getattr(job, "stage", "") == "skeleton":
            return f"{view}skeleton video {int(100 * job.done / max(1, job.total))} %"
        if not job.total:
            return f"{view}loading the network…"
        pct = int(100 * job.done / max(1, job.total))
        speed = ""
        if job.started and job.done:
            rate = job.done / max(0.1, time.monotonic() - job.started)
            left = (job.total - job.done) / max(rate, 1e-6)
            speed = f" · {rate:.0f} frames/s · about {_fmt_time(left)} left"
        return f"{view}{pct} %{speed}"

    # ---- frames
    def _index_of(self, clip, index):
        """This clip's frame at the time of frame `index` of the first clip (cameras may differ in frame rate)."""
        fps = float(clip.fps or self.fps or 30.0)
        if abs(fps - self.fps) < 1e-6:
            return int(index)
        return int(round(index / self.fps * fps))

    def _frame(self, clip, index):
        if clip.kind != "video":
            return self.stills.get(clip.key)
        reader = self.readers.get(clip.key)
        return reader.read(index) if reader is not None else None

    def _show(self, index, frames=None):
        take = self.take
        if take is None:
            return
        index = int(min(max(index, 0), max(0, self.count - 1)))
        self.index = index
        cache = {}
        for i, (view, clip) in enumerate(take.panels()):
            panel = self.panels[i]
            ci = self._index_of(clip, index)
            reader = self.readers.get(clip.key)
            frame = None
            if frames is not None:
                frame = frames.get(clip.key)
            if frame is None:
                key = (id(reader), ci) if reader is not None else (clip.key, ci)
                frame = cache.get(key)
                if frame is None:
                    frame = self._frame(clip, ci)
                    cache[key] = frame
            result = self.results.get(clip.key)
            if frame is None:
                panel.view.set_image(None)
                panel.view.set_placeholder("This clip cannot be read." if clip.kind == "video" else "")
            else:
                h = frame.shape[0]
                target = min(h, SHOW_H)
                if result is not None and self.skeleton.isChecked() and ci < len(result["kps"]):
                    spec = result["spec"]
                    xy = result["series"]["xy"][ci]
                    kp = np.concatenate([xy, np.ones((spec["n"], 1))], axis=1)
                    img = M.compose(frame, kp, spec, None, target_h=target, split=False)
                elif target != h:
                    scale = target / float(h)
                    img = cv2.resize(frame, (max(2, int(frame.shape[1] * scale)), target), interpolation=cv2.INTER_AREA)
                else:
                    img = frame
                panel.view.set_image(qimage_from_bgr(img))
            panel.show_values(result, ci, self._romberg.get(clip.key))
        if take.kind == "video":
            self.slider.blockSignals(True)
            self.slider.setValue(index)
            self.slider.blockSignals(False)
            self.time_label.setText(f"{_fmt_time(index / self.fps)} / {_fmt_time(self.count / self.fps)}   "
                                    f"#{index + 1}")
            self.curves.set_time(index / self.fps)
            if self._curves_window is not None and self._curves_window.isVisible():
                self._curves_window.curves.set_time(index / self.fps)
        else:
            self.time_label.setText("")

    def _job_preview(self, key, index, frame, kp):
        """A frame the analysis just finished: show it with its skeleton while the user is not playing."""
        if self.take is None or not self.take.has(key) or self._timer.isActive() or self.results.get(key) is not None:
            return
        now = time.monotonic()
        if now - self._live_preview_at < 0.15:
            return
        self._live_preview_at = now
        try:
            spec = MODELS["BODY_25"]
            target = min(frame.shape[0], SHOW_H)
            img = M.compose(frame, kp, spec, None, target_h=target, split=False)
            for i, (_view, clip) in enumerate(self.take.panels()):
                if clip.key == key or (clip.same_as and os.path.basename(self._clip(key).path) == clip.same_as
                                       and self.results.get(clip.key) is None):
                    self.panels[i].view.set_image(qimage_from_bgr(img))
            if self.take.kind == "video":
                self.slider.blockSignals(True)
                self.slider.setValue(int(index))
                self.slider.blockSignals(False)
                self.index = int(index)
                self.time_label.setText(f"{_fmt_time(index / self.fps)} / {_fmt_time(self.count / self.fps)}   "
                                        f"#{int(index) + 1}")
        except Exception:
            pass

    # ---- playback
    def toggle_play(self):
        if self._timer.isActive():
            self.pause()
        else:
            self.play()

    def play(self):
        if self.take is None or self.take.kind != "video":
            return
        main = self.readers.get(self.take.first.key)
        if main is None or not main.ok:
            return
        if self.index >= self.count - 1:
            self.index = 0
        self._play_t0 = time.monotonic()
        self._play_i0 = self.index
        self._timer.start(max(10, int(1000 / max(1.0, self.fps) / 2)))
        icons.bind(self.play_btn, "pause", role="text", size=15)

    def pause(self):
        if self._timer.isActive():
            self._timer.stop()
        icons.bind(self.play_btn, "play", role="text", size=15)

    def _tick(self):
        target = self._play_i0 + int((time.monotonic() - self._play_t0) * self.fps)
        if target >= self.count:
            self._show(self.count - 1)
            self.pause()
            return
        if target <= self.index:
            return
        frames, seen = {}, {}
        for _view, clip in self.take.panels():
            reader = self.readers.get(clip.key)
            if reader is None:
                continue
            if id(reader) in seen:
                frames[clip.key] = seen[id(reader)]
                continue
            frame = reader.skip_to(self._index_of(clip, target))
            if frame is None and clip is self.take.first:
                self.pause()
                return
            seen[id(reader)] = frames[clip.key] = frame
        self._show(target, frames)

    def seek(self, index):
        playing = self._timer.isActive()
        self._show(index)
        if playing:
            self._play_t0 = time.monotonic()
            self._play_i0 = self.index

    def seek_time(self, seconds):
        self.seek(int(round(float(seconds) * self.fps)))

    def _slider_moved(self, value):
        self.seek(int(value))

    def keyPressEvent(self, event):
        if self.take is not None and self.take.kind == "video":
            if event.key() == Qt.Key.Key_Space:
                self.toggle_play()
                return
            if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
                self.pause()
                step = 1 if event.key() == Qt.Key.Key_Right else -1
                if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    step *= max(1, int(self.fps))
                self._show(self.index + step)
                return
        super().keyPressEvent(event)

    # ======================================================================== actions
    def analyse_current(self):
        take = self.take
        if take is None or self.manager is None:
            return
        if not self.manager.model_ready():
            self._refresh_model_card()
            self.app.set_status("The OpenPose model is not installed yet - Get the model first.", "warning")
            return
        again = any(self._status.get(c.key) == "done" for c in take.clips)
        for c in take.clips:
            self.manager.forget(c.key)
        if self.manager.queue(list(take.clips), first=True, again=True):
            if again:
                self.results = {}
                self._refresh_curves()
            self._refresh_header()
            self.app.set_status(f"Pose analysis queued: {_clip_text(take.first)}")

    def cancel_current(self):
        if self.take is not None and self.manager is not None:
            for c in self.take.clips:
                self.manager.cancel(c.key)

    def analyse_all(self):
        if self.manager is None:
            return
        if not self.manager.model_ready():
            self._refresh_model_card()
            self.app.set_status("The OpenPose model is not installed yet - Get the model first.", "warning")
            return
        clips = [c for t in self._takes.values() for c in t.clips if self._status.get(c.key) != "done"]
        n = self.manager.queue(clips)
        busy = sum(1 for c in clips if self.manager.state(c.key) in ("queued", "running"))
        if n:
            text, state = f"{n} video{'s' if n != 1 else ''} queued for pose analysis.", "success"
        elif busy:
            text, state = "Those clips are being analysed already.", "idle"
        else:
            text, state = "Every clip is analysed already.", "idle"
        self.app.set_status(text, state)
        self._refresh_all_button()

    def open_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Open a video or picture", self.base_directory or "",
            "Videos and pictures (*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.webm *.jpg *.jpeg *.png *.bmp *.tif *.tiff);;"
            "All files (*)")
        if not path:
            return
        clip = C.outside_clip(path)
        if clip is None:
            QMessageBox.information(self, "Not a video or picture", "This file is neither a video nor a picture.")
            return
        if all(t.key != clip.key for t in self._outside):
            self._outside.append(C.Take([clip]))
        self._pending_select = clip.key
        self._fill(self._data)

    def open_current_folder(self):
        take = self.take
        if take is None:
            return
        clip = take.first
        folder = os.path.dirname(clip.path) if clip.session else (clip.out_dir if os.path.isdir(clip.out_dir)
                                                                  else os.path.dirname(clip.path))
        self._open_folder(folder)

    def open_current_session(self):
        if self.take is not None and self.take.session and hasattr(self.app, "show_session"):
            self.app.show_session(self.take.session)

    def delete_current(self):
        take = self.take
        if take is None:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Delete analysis")
        box.setText(f"Delete the pose analysis of {_clip_text(take.first)}?")
        box.setInformativeText("Its keypoints, tables (CSV / Excel) and skeleton videos are deleted - for the front and "
                               "the side file. The videos themselves stay and can be analysed again.")
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        box.setDefaultButton(QMessageBox.StandardButton.No)
        if box.exec() != QMessageBox.StandardButton.Yes:
            return
        for c in take.clips:
            C.delete_result(c)
            if self.manager is not None:
                self.manager.forget(c.key)
            self._status[c.key] = "none"
        self.results = {}
        self._update_item(take.key)
        self._refresh_curves()
        self._refresh_header()
        self._show(self.index)
        self.app.set_status("Pose analysis deleted.", "success")

    def export_current(self):
        take = self.take
        if take is None or take.kind != "video" or self._export is not None:
            return
        todo = [(c, self.results[c.key]) for c in take.clips if self.results.get(c.key) is not None]
        if not todo:
            return
        h = self.header
        keys = [c.key for c, _r in todo]
        groups = self.shown_groups()

        def progress(done, total, _text=""):
            if self.take is not None and self.take.key == take.key:
                h.progress_row.setVisible(True)
                h.progress.setRange(0, max(1, total))
                h.progress.setValue(done)
                h.progress_text.setText(f"exporting {int(100 * done / max(1, total))} %")

        def work(cancel=None, progress=None):
            paths = []
            total = sum(len(r["kps"]) for _c, r in todo)
            offset = 0
            for _clip, result in todo:
                n = len(result["kps"])

                def each(d, _t, offset=offset):
                    if progress:
                        progress(offset + d, total)

                paths.append(C.export_skeleton_video(result, cancel=cancel, on_progress=each, groups=groups))
                offset += n
            return paths

        def finished(paths):
            self._export, self._export_keys = None, []
            self._refresh_header()
            paths = [p for p in paths or [] if p and os.path.isfile(p)]
            if paths:
                folder = os.path.dirname(paths[0])
                self.app.toast("Skeleton video saved" if len(paths) == 1 else "Skeleton videos saved", "success",
                               actions=[("Open folder", lambda: self._open_folder(folder))], detail="\n".join(paths))
                self.app.set_status("Skeleton video saved: " + ", ".join(os.path.basename(p) for p in paths), "success")
                if take.session and hasattr(self.app, "sync_cloud_session"):
                    self.app.sync_cloud_session(take.session, "skeleton video")

        def failed(detail):
            self._export, self._export_keys = None, []
            self._refresh_header()
            self.app.set_status(f"The skeleton video could not be written: {detail}", "error")

        self._export_keys = keys
        self._export = workers.run_task(work, on_done=finished, on_error=failed, on_progress=progress, owner=self)
        self._refresh_header()

    @staticmethod
    def _open_folder(folder):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    # ======================================================================== manager signals
    def _job_changed(self, key):
        job = self.manager.job(key) if self.manager is not None else None
        state = self.manager.state(key) if self.manager is not None else None
        clip = self._clip(key)
        if state is None and clip is not None:                   # finished, cancelled or forgotten: the files
            self._status[key] = C.status(clip)
        self._update_item(key)
        if self.take is not None and self.take.has(key):
            if state is None and self._status.get(key) == "done" and (self.results.get(key) is None or job is None):
                self._load_results()
            self._refresh_header()
        else:
            self._refresh_all_button()

    def _job_progress(self, key, done, total):
        if self.take is None or not self.take.has(key):
            return
        h = self.header
        h.progress_row.setVisible(True)
        h.progress.setRange(0, max(1, total))
        h.progress.setValue(done)
        h.progress_text.setText(self._job_text(self.manager.job(key), "running"))

    # ======================================================================== model files
    def _refresh_model_card(self):
        mgr = self.manager
        missing = mgr is not None and not mgr.model_ready()
        self.model_card.setVisible(missing)
        if not missing:
            return
        fetching = mgr.fetching_model()
        self.model_btn.setEnabled(not fetching)
        self.model_text.setText(
            "Pose analysis needs the OpenPose BODY_25 model file (pose_iter_584000.caffemodel, about 105 MB). "
            "Create Desktop Shortcut.bat fetches it; it can also be fetched here - from a Gait Pose Studio folder "
            "on this PC if there is one, otherwise from the internet.\n\n" + mgr.model_help())

    def _fetch_model(self):
        mgr = self.manager
        if mgr is None:
            return
        self.model_progress.setVisible(True)
        self.model_progress.setRange(0, 0)
        self.model_progress_text.setText("looking for a copy on this PC…")

        def progress(name, done, total):
            if total:
                self.model_progress.setRange(0, 1000)
                self.model_progress.setValue(int(1000 * done / total))
                self.model_progress_text.setText(f"{name[:26]}  {done >> 20} / {total >> 20} MB")
            else:
                self.model_progress_text.setText(f"{name[:26]}  {done >> 20} MB")

        def done(ok, message):
            self.model_progress.setVisible(False)
            self.model_progress_text.setText("")
            self._refresh_model_card()
            if ok:
                self.app.toast("OpenPose model ready", "success")
                self.app.set_status("The OpenPose model is ready - clips can be analysed.", "success")
            else:
                self.app.set_status(f"The OpenPose model could not be fetched: {message}", "error")

        mgr.fetch_model(on_progress=progress, on_done=done)
        self._refresh_model_card()
