"""
ui/postural_view.py

Postural session in Data Retrieval - four tabs, same features as before:

  CG Variation        Convex Hull / Lines / Points / Advanced View; scroll
                      zoom at the cursor, drag pan (never beyond +/-300 mm),
                      Reset to Center, White plots, Lock Zoom, Zoom step.
                      NEW: sway metrics (area, path length, velocity,
                      Romberg quotient) from the same samples.
  Videos              both phases side by side, each with Play/Pause and a
                      seek bar; Play both / Pause both / Restart both.
  Mid-Frame Overview  frame slider (starts in the middle), Show toggles for
                      Frame / COP / MAX / Static Info, hover read-out of the
                      pressure under the pointer (from the raw frame).
  Pressure            max / average pressure per frame, eyes open vs closed,
                      computed in the background (now in parallel) and cached;
                      x fixed at 0..number of frames, y zoom/pan only within
                      0..1.5x the largest value; hover shows both eyes.

Heavy work (CSV/frames/maps/curves/videos) never runs on the GUI thread.
"""

import os
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import QPoint, Qt, QTimer
from PySide6.QtGui import QImage, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QGridLayout, QHBoxLayout, QSlider, QStackedWidget, QTabWidget, QVBoxLayout, QWidget,
)

import app_settings
from core import charts
from core import pressure as P
from core import sessions as S
from core import sway as SW
from ui import icons, theme, workers
from ui.plotting import BlitCursor, PlotCanvas, ViewControls, ZoomPan, _fit_within
from ui.video_player import VideoPlayer
from ui.static_info_tab import StaticInfoTab
from ui.adc_readout import RecordingADC, adc_line, frame_number, pending_line
from ui.widgets import (
    Card, EmptyState, ImageView, KeyValueTable, LegendStrip, LoadingPanel, StatTile, ToggleSwitch,
    WrapToolbar, button, hide_hover_tips, hover_tip, label, load_qimage,
)

EYE_TITLE = {"open": "Eyes Open", "closed": "Eyes Closed"}


def _set_white_plots(on):
    app_settings.update(plots_white=bool(on))
    theme.manager().set_plots_white(bool(on))


# ============================================================
# CG VARIATION
# ============================================================

class CGTab(QWidget):

    MAX_ZOOM_OUT_MM = 150.0

    def __init__(self):
        super().__init__()
        self.dev = {"open": None, "close": None}
        self.fps = {"open": None, "close": None}
        self.sides = {}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)

        bar = WrapToolbar()
        self.t_convex = ToggleSwitch("Convex Hull", True)
        self.t_lines = ToggleSwitch("Lines", True)
        self.t_points = ToggleSwitch("Points", False)
        self.t_adv = ToggleSwitch("Advanced View", False)
        for t in (self.t_convex, self.t_lines, self.t_points, self.t_adv):
            bar.left_layout.addWidget(t)
            t.toggled.connect(self.redraw)
        bar.left_layout.addStretch(1)
        self.controls = ViewControls(_set_white_plots, show_lock=True, reset_text="Reset view")
        self.controls.reset.connect(self.reset_view)
        self.controls.lock_changed.connect(self._sync_lock)
        bar.right_layout.addWidget(self.controls)
        lay.addWidget(bar)

        plots = QHBoxLayout()
        plots.setSpacing(12)
        for side, title in (("open", "Eyes Open – CG Variation"), ("close", "Eyes Closed – CG Variation")):
            card = Card(title, icon="target", padding=10, spacing=4)
            canvas = PlotCanvas(figsize=(4, 4), pad=0.6)
            card.add(canvas, 1)
            plots.addWidget(card, 1)
            self.sides[side] = {"canvas": canvas, "card": card, "ax": None, "view_ready": False}
        lay.addLayout(plots, 1)
        # one shared legend under both plots (drawn by Qt: never covers data, costs nothing when panning)
        self.legend = LegendStrip()
        lay.addWidget(self.legend)

        for key, other in (("open", "close"), ("close", "open")):
            self.sides[key]["zoom"] = ZoomPan(
                self.sides[key]["canvas"], lambda k=key: self.sides[k]["ax"], self.controls.zoom_step,
                max_limit=self.MAX_ZOOM_OUT_MM, lock=self.controls.locked,
                get_linked_ax=lambda o=other: self.sides[o]["ax"], linked_canvas=self.sides[other]["canvas"],
                get_bounds=lambda: {"x": (-self.MAX_ZOOM_OUT_MM, self.MAX_ZOOM_OUT_MM), "y": (-self.MAX_ZOOM_OUT_MM, self.MAX_ZOOM_OUT_MM)},
            )

        # sway metrics strip
        strip = QHBoxLayout()
        strip.setSpacing(12)
        self.metric_tiles = {}
        for key, caption, unit, icon in (
            ("hull_area_mm2", "Sway area (hull)", "mm²", "hull"),
            ("ellipse95_area_mm2", "95 % ellipse", "mm²", "target"),
            ("path_length_mm", "Path length", "mm", "activity"),
            ("mean_velocity_mm_s", "Mean velocity", "mm/s", "gauge"),
        ):
            tile = StatTile(caption, "", icon, stacked=True)
            tile.value.setProperty("role", "h3")
            self.metric_tiles[key] = (tile, unit)
            strip.addWidget(tile)
        lay.addLayout(strip)

        # rebuilding both figures takes a moment: do it just after the click, so the
        # switch repaints first and several quick changes cost only one rebuild
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(15)
        self._redraw_timer.timeout.connect(self._redraw_now)
        theme.manager().changed.connect(self.redraw)

    def load(self, dev_open, dev_close, fps_open=None, fps_close=None):
        self.dev = {"open": dev_open, "close": dev_close}
        self.fps = {"open": fps_open, "close": fps_close}
        for side in self.sides.values():
            side["view_ready"] = False
            side["ax"] = None
        self.redraw()
        self._metrics()

    def metrics(self):
        out = {}
        for side in ("open", "close"):
            d = self.dev[side]
            out[side] = SW.sway_metrics(d["x"], d["y"], self.fps[side]) if d else SW.sway_metrics([], [])
        return out

    def _metrics(self):
        m = self.metrics()
        for key, (tile, unit) in self.metric_tiles.items():
            eo, ec = m["open"].get(key), m["close"].get(key)
            dec = 2 if key == "mean_velocity_mm_s" else 1
            fmt = lambda v: "–" if v is None else f"{v:.{dec}f}"
            ratio = SW.romberg(eo, ec)
            tile.set_value(f"{fmt(eo)} → {fmt(ec)}",
                           f"{unit}  ·  EC/EO {ratio:.2f}" if ratio is not None else unit)
            tile.setToolTip("Eyes open → eyes closed.  EC/EO = Romberg quotient.")

    def redraw(self, *_):
        self._redraw_timer.start()

    def _update_legend(self):
        m = theme.manager()
        points, lines, convex = self.t_points.isChecked(), self.t_lines.isChecked(), self.t_convex.isChecked()
        kind = "dot" if points or not lines else "line"
        items = [(kind, m.accent, "Eyes open CG"), (kind, m.contrast, "Eyes closed CG")]
        if lines and points:
            items.append(("line", m.t.text2, "CG path"))
        if convex:
            items.append(("patch", m.t.text2, "Convex hull (sway area)"))
        items.append(("cross", m.t.text, "Frame centre"))
        self.legend.set_items(items)

    def _redraw_now(self):
        self._update_legend()
        if self.dev["open"] is None:
            return
        self._draw_side("open", True)
        # the second figure is built on the next event-loop turn, so the
        # window keeps responding while both plots are prepared
        QTimer.singleShot(0, lambda: self._draw_side("close", False))

    def _draw_side(self, side, is_open):
        if self.dev.get(side) is None:
            return
        pal = theme.manager().plot_palette()
        s = self.sides[side]
        old = s["ax"]
        old_lims = (old.get_xlim(), old.get_ylim()) if old is not None and s["view_ready"] else None
        canvas = s["canvas"]
        main, _r, _b = charts.build_cg_figure(
            canvas.figure, self.dev[side], pal, advanced=self.t_adv.isChecked(),
            show_convex=self.t_convex.isChecked(), show_lines=self.t_lines.isChecked(),
            show_points=self.t_points.isChecked(), is_open=is_open, legend=False)
        s["ax"] = main
        if old_lims is not None:
            main.set_xlim(old_lims[0])
            main.set_ylim(old_lims[1])
        else:
            # first view: fitted to the data (both eyes on the same scale); zoom out freely from here
            fit = charts.cg_fit_limits(self.dev).get(side)
            if fit:
                main.set_xlim(fit[0])
                main.set_ylim(fit[1])
        s["view_ready"] = True
        canvas.set_background(pal["bg"])
        canvas.request_layout()

    def _zoom_all(self, zoom_in=True):
        # The same zoom factor is applied to both eyes; Lock Zoom also keeps them
        # synchronised during wheel/pan interaction.
        for side in ("open", "close"):
            handler = self.sides[side].get("zoom")
            if handler is not None:
                handler.zoom_by(zoom_in)

    def reset_view(self):
        """Back to the default view: fitted to the data (see charts.cg_fit_limits)."""
        fit = charts.cg_fit_limits(self.dev)
        for side, s in self.sides.items():
            ax = s["ax"]
            if ax is None or side not in fit:
                continue
            ax.set_xlim(fit[side][0])
            ax.set_ylim(fit[side][1])
            s["canvas"].draw_idle()

    def reset_view_to_center(self):
        """Older name, kept for callers."""
        self.reset_view()

    def _sync_lock(self, on):
        a, b = self.sides["open"]["ax"], self.sides["close"]["ax"]
        if on and a is not None and b is not None:
            b.set_xlim(a.get_xlim())
            b.set_ylim(a.get_ylim())
            self.sides["close"]["canvas"].draw_idle()

    def report_state(self):
        lims = {}
        for side, s in self.sides.items():
            ax = s["ax"]
            lims[side] = (tuple(ax.get_xlim()), tuple(ax.get_ylim())) if ax is not None else None
        return {
            "convex": self.t_convex.isChecked(), "lines": self.t_lines.isChecked(),
            "points": self.t_points.isChecked(), "advanced": self.t_adv.isChecked(), "limits": lims,
        }


# ============================================================
# CG ALONG FRAMES
# ============================================================

def _oriented(lims, like):
    """`lims` in the same direction (normal / inverted) as the limits `like`."""
    lo, hi = sorted((float(lims[0]), float(lims[1])))
    return (hi, lo) if like[0] > like[1] else (lo, hi)


def _swap_axes_link(other_ax, xlim, ylim):
    """Lock Zoom for the A-P / M-L pair: A-P's x (sample) is M-L's y and A-P's y (deviation) is M-L's x.
    Keeps the target axis direction (M-L's sample axis runs downwards)."""
    other_ax.set_xlim(_oriented(ylim, other_ax.get_xlim()))
    other_ax.set_ylim(_oriented(xlim, other_ax.get_ylim()))


class CGAlongFramesTab(QWidget):
    """A-P and M-L CG deviation against the original sample/frame index."""

    def __init__(self):
        super().__init__()
        self.dev = {"open": None, "close": None}
        self.zoom = {}
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        bar = WrapToolbar()
        bar.left_layout.addWidget(label("CG position across recorded frames", "secondary"))
        bar.left_layout.addStretch(1)
        self.controls = ViewControls(_set_white_plots, show_lock=True, reset_text="Reset view")
        bar.right_layout.addWidget(self.controls)
        lay.addWidget(bar)
        row = QHBoxLayout(); row.setSpacing(12)
        self.plots = {}
        # Build both plot entries first.  ZoomPan receives the linked canvas
        # during construction, so the counterpart must already exist.
        for key, title, ylabel in (("ap", "Antero-Posterior vs Sample", "Antero-Posterior (mm)"),
                                   ("ml", "Medio-Lateral vs Sample", "Medio-Lateral (mm)")):
            card = Card(title, icon="chart", padding=10, spacing=4)
            canvas = PlotCanvas(figsize=(5, 3), pad=0.7)
            card.add(canvas, 1); row.addWidget(card, 1)
            self.plots[key] = {"canvas": canvas, "ax": None, "title": title, "ylabel": ylabel, "view_ready": False}

        for key in ("ap", "ml"):
            other = "ml" if key == "ap" else "ap"
            canvas = self.plots[key]["canvas"]
            # A-P: sample on x, deviation on y.  M-L is transposed: deviation on x, sample on y.
            # Normal wheel/buttons zoom only the deviation axis (A-P: y, M-L: x). Ctrl+wheel
            # temporarily enables both axes. The sample/frame axis is never allowed outside the
            # recorded data range. Lock Zoom links the two deviation axes and the two sample axes.
            self.plots[key]["zoom"] = ZoomPan(
                canvas,
                lambda k=key: self.plots[k]["ax"],
                self.controls.zoom_step,
                axes="x" if key == "ml" else "y",
                lock=self.controls.locked,
                get_linked_ax=lambda o=other: self.plots[o]["ax"],
                linked_canvas=self.plots[other]["canvas"],
                lock_axes="xy",
                link_apply=_swap_axes_link,
                get_bounds=lambda k=key: (
                    {"y": (0.0, float(max(self._frame_count(k), 1)))} if k == "ml"
                    else {"x": (0.0, float(max(self._frame_count(k), 1)))}
                ),
            )
        lay.addLayout(row, 1)
        self.controls.reset.connect(self.reset_view)
        self.controls.lock_changed.connect(self._sync_lock)
        theme.manager().changed.connect(self.redraw)

    def _frame_count(self, key):
        counts = []
        for d in self.dev.values():
            if d is None:
                continue
            arr = d["y"] if key == "ap" else d["x"]
            counts.append(len(arr))
        return max(counts, default=1)

    def load(self, dev_open, dev_close):
        self.dev = {"open": dev_open, "close": dev_close}
        for p in self.plots.values():
            p["view_ready"] = False
        self.redraw()

    def redraw(self, *_):
        if self.dev["open"] is None and self.dev["close"] is None:
            return
        pal = theme.manager().plot_palette()
        for key in ("ap", "ml"):
            p = self.plots[key]
            old = p["ax"]
            old_lims = (old.get_xlim(), old.get_ylim()) if old is not None and p["view_ready"] else None
            p["canvas"].figure.clf(); fig = p["canvas"].figure; fig.set_facecolor(pal["bg"])
            ax = fig.add_subplot(111)
            transposed = key == "ml"          # M-L: deviation on x, sample / frame on y
            for eye, color in (("open", pal["accent"]), ("close", pal["contrast"])):
                d = self.dev[eye]
                if not d: continue
                y = d["y"] if key == "ap" else d["x"]
                x = np.arange(len(y))
                if len(y):
                    name = "Eyes Open" if eye == "open" else "Eyes Closed"
                    if transposed:
                        ax.plot(y, x, color=color, linewidth=1.15, label=name)
                    else:
                        ax.plot(x, y, color=color, linewidth=1.15, label=name)
            if transposed:
                ax.axvline(0, color=pal["spine"], linewidth=0.8)
                charts.style_axes(ax, pal, title=p["title"], xlabel=p["ylabel"], ylabel="Sample / Frame")
                ax.legend(loc="best", fontsize=8)
            else:
                ax.axhline(0, color=pal["spine"], linewidth=0.8)
                charts.style_axes(ax, pal, title=p["title"], xlabel="Sample / Frame", ylabel=p["ylabel"])
                ax.legend(loc="upper right", fontsize=8)
            frame_count = self._frame_count(key)
            s_bounds = (0.0, float(max(frame_count, 1)))
            if old_lims is not None:
                if transposed:
                    ax.set_xlim(old_lims[0])
                    ax.set_ylim(_fit_within(old_lims[1], s_bounds))
                else:
                    ax.set_xlim(_fit_within(old_lims[0], s_bounds))
                    ax.set_ylim(old_lims[1])
            else:
                all_y = [d["y"] if key == "ap" else d["x"] for d in self.dev.values() if d is not None]
                vals = np.concatenate([v for v in all_y if len(v)]) if any(len(v) for v in all_y) else np.array([0.0])
                span = max(float(np.max(np.abs(vals))) * 1.15, 10.0)
                if transposed:
                    ax.set_xlim(-span, span)
                    ax.set_ylim(s_bounds[1], s_bounds[0])     # sample index runs downwards
                else:
                    ax.set_xlim(s_bounds)
                    ax.set_ylim(-span, span)
            p["ax"] = ax; p["view_ready"] = True; p["canvas"].set_background(pal["bg"]); p["canvas"].request_layout()

    def _zoom_all(self, zoom_in=True):
        for p in self.plots.values():
            z = p.get("zoom")
            if z is not None:
                z.zoom_by(zoom_in)

    def _sync_lock(self, on):
        """Lock Zoom on: M-L's deviation axis (x) takes A-P's deviation axis (y); sample axes match."""
        if not on:
            return
        a = self.plots["ap"]["ax"]
        b = self.plots["ml"]["ax"]
        if a is not None and b is not None:
            _swap_axes_link(b, a.get_xlim(), a.get_ylim())
            self.plots["ml"]["canvas"].draw_idle()

    def reset_view(self):
        for key, p in self.plots.items():
            ax = p["ax"]
            if ax is not None:
                n = max(self._frame_count(key), 1)
                if key == "ml":
                    ax.set_xlim(-150, 150)
                    ax.set_ylim(n, 0)
                else:
                    ax.set_xlim(0, n)
                    ax.set_ylim(-150, 150)
                p["canvas"].draw_idle()

# ============================================================
# VIDEOS
# ============================================================

class VideosTab(QWidget):

    def __init__(self):
        super().__init__()
        self.players = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        bar = QHBoxLayout()
        bar.setSpacing(10)
        self.both = button("  Play both", icon="play", variant="primary", icon_size=14)
        self.both.clicked.connect(self.toggle_both)
        self.restart = button("  Restart both", icon="restart", icon_size=15)
        self.restart.clicked.connect(self.restart_both)
        bar.addWidget(self.both)
        bar.addWidget(self.restart)
        bar.addWidget(label("Play both continues each video from its own seek position.", "muted"))
        bar.addStretch(1)
        lay.addLayout(bar)
        self.row = QHBoxLayout()
        self.row.setSpacing(12)
        self.cards = []
        for title in ("Eyes Open", "Eyes Closed"):
            card = Card(title, icon="video", padding=12, spacing=8)
            self.cards.append(card)
            self.row.addWidget(card, 1)
        lay.addLayout(self.row, 1)
        self.paths = (None, None)
        self.built = False

    def set_videos(self, open_video, close_video):
        self.release()
        self.paths = (open_video, close_video)
        self.built = False

    def ensure_built(self):
        if self.built:
            return
        self.built = True
        for card, path in zip(self.cards, self.paths):
            while card.body.count():
                item = card.body.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            player = VideoPlayer(path)
            player.stateChanged.connect(self._sync)
            card.add(player, 1)
            self.players.append(player)
        usable = [p for p in self.players if p.ok]
        self.both.setEnabled(bool(usable))
        self.restart.setEnabled(bool(usable))
        self._sync()

    def _usable(self):
        return [p for p in self.players if p.ok]

    def _sync(self):
        playing = any(p.is_playing for p in self.players)
        self.both.setText("  Pause both" if playing else "  Play both")
        icons.bind(self.both, "pause" if playing else "play", role="on-accent", size=14)

    def toggle_both(self):
        usable = self._usable()
        if any(p.is_playing for p in usable):
            for p in usable:
                p.pause()
        else:
            for p in usable:
                p.play()

    def restart_both(self):
        usable = self._usable()
        for p in usable:
            p.pause()
            p.restart()
        for p in usable:
            p.play()

    def release(self):
        for p in self.players:
            try:
                p.release()
            except RuntimeError:
                pass
        self.players = []


# ============================================================
# MID-FRAME OVERVIEW
# ============================================================

class _LRU(OrderedDict):
    def __init__(self, limit):
        super().__init__()
        self.limit = limit

    def put(self, key, value):
        self[key] = value
        self.move_to_end(key)
        while len(self) > self.limit:
            self.popitem(last=False)

    def get_(self, key):
        if key in self:
            self.move_to_end(key)
            return self[key]
        return None


class OverviewTab(QWidget):

    ROWS = ("Frame", "COP", "COP 4Q", "MAX")
    REPORT_KEY = {"Frame": "normal", "COP": "cop", "COP 4Q": "cop4q", "MAX": "max"}

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.files = None
        self.weight = None
        self.subject = None
        self.index = 0
        self.slider_max = 0
        self.images = _LRU(72)          # path -> QImage
        self.maps = _LRU(10)            # raw path -> pressure maps (hover)
        self._pending_images = set()
        self._pending_maps = set()
        self.adc = RecordingADC()       # v30: raw ADC matrices of the recording (hover)
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(12)
        self._render_timer.timeout.connect(self._render)
        self._stats_timer = QTimer(self)
        self._stats_timer.setSingleShot(True)
        self._stats_timer.setInterval(90)
        self._stats_timer.timeout.connect(lambda: self._render_stats(self.index))
        self.built = False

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
        self.slider.valueChanged.connect(self._slider_moved)
        self.value_label = label("0 / 0", "h3")
        self.value_label.setMinimumWidth(90)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        top.addWidget(self.prev_btn)
        top.addWidget(self.slider, 1)
        top.addWidget(self.next_btn)
        top.addWidget(self.value_label)
        self.prev_btn.clicked.connect(lambda: self.slider.setValue(self.slider.value() - 1))
        self.next_btn.clicked.connect(lambda: self.slider.setValue(self.slider.value() + 1))
        lay.addLayout(top)

        toggles = QHBoxLayout()
        toggles.setSpacing(16)
        toggles.addWidget(label("Show", "muted"))
        self.show = {}
        for name in ("Frame", "COP", "COP 4Q", "MAX", "Static Info"):
            t = ToggleSwitch(name, name != "Frame")
            t.toggled.connect(self._apply_layout)
            self.show[name] = t
            toggles.addWidget(t)
        toggles.addStretch(1)
        toggles.addWidget(label("Hover an image to read the pressure and the ADC value at that point.", "caption"))
        lay.addLayout(toggles)

        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(12)
        lay.addWidget(self.grid_host, 1)

        self.cards = {}
        self.image_views = {}
        self.info_cards = {}
        self.info_tables = {}
        for r, eye in enumerate(("open", "closed")):
            info = Card(f"Static Info – {EYE_TITLE[eye]}", icon="list", padding=12, spacing=6)
            info.setMinimumWidth(250)
            info.setMaximumWidth(300)
            table = KeyValueTable(compact=True)
            info.add(table)
            info.body.addStretch(1)
            self.info_cards[eye] = info
            self.info_tables[eye] = table
            self.grid.addWidget(info, r, 0)
            for c, row_label in enumerate(self.ROWS, start=1):
                card = Card(f"{row_label}  ·  {EYE_TITLE[eye]}", padding=8, spacing=4)
                v = ImageView(placeholder="–")
                v.setCursor(Qt.CursorShape.CrossCursor)
                v.hovered.connect(lambda fx, fy, gp, rl=row_label, e=eye, vv=v: self._hover(vv, rl, e, fx, fy, gp))
                v.left.connect(lambda vv=v: hover_tip(vv).hide())
                card.add(v, 1)
                self.cards[(row_label, eye)] = card
                self.image_views[(row_label, eye)] = v
                self.grid.addWidget(card, r, c)
        self.empty = EmptyState("image", "No frame images found for this timestamp.", "")
        self.empty.setVisible(False)
        lay.addWidget(self.empty, 1)
        self._apply_layout()

    # ------------------------------------------------------------
    def _active_eyes(self):
        """Spot Marching is a single-phase capture; Postural has open and closed phases."""
        path = str(getattr(self.files, "path", "") or "").replace("\\\\", "/").lower()
        return ("open",) if ("spot_marching" in path or "spot marching" in path) else ("open", "closed")

    def _configure_phase_layout(self):
        single = len(self._active_eyes()) == 1
        active_label = "Spot Marching"
        for eye in ("open", "closed"):
            visible = (eye == "open") or not single
            self.info_cards[eye].setVisible(visible)
            self.info_cards[eye].set_title(f"Static Info – {active_label if single else EYE_TITLE[eye]}")
            self.grid.removeWidget(self.info_cards[eye])
            self.grid.addWidget(self.info_cards[eye], 0 if eye == "open" else 1, 0)
            for c, row_label in enumerate(self.ROWS, start=1):
                card = self.cards[(row_label, eye)]
                card.setVisible(visible)
                card.set_title(f"{row_label}  ·  {active_label if single else EYE_TITLE[eye]}")
                self.grid.removeWidget(card)
                self.grid.addWidget(card, 0 if eye == "open" else 1, c)
        self.grid.setRowStretch(0, 1)
        self.grid.setRowStretch(1, 0 if single else 1)
        self._apply_layout()          # re-apply the Show toggles (Frame is off by default)

    # ------------------------------------------------------------
    def set_session(self, files):
        self.files = files
        self.weight = files.weight_kg if files else None
        self.subject = files.subject if files else None
        self._configure_phase_layout()
        self.images.clear()
        self.maps.clear()
        self.adc.set_session(files.path if files else None)
        self.built = False

    def ensure_built(self):
        if self.built or self.files is None:
            return
        self.built = True
        count = self.files.frame_count()
        self.slider_max = max(count - 1, 0)
        has = count > 0
        self.grid_host.setVisible(has)
        self.empty.setVisible(not has)
        self.slider.setEnabled(has)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(self.slider_max, 1) if has else 0)
        self.index = self.slider_max // 2
        self.slider.setValue(self.index)
        self.slider.blockSignals(False)
        if has:
            self._schedule()

    def _slider_moved(self, value):
        self.index = min(int(value), self.slider_max)
        self._schedule()

    def _schedule(self):
        self.value_label.setText(f"{self.index} / {self.slider_max}")
        if not self._render_timer.isActive():
            self._render_timer.start()

    def _apply_layout(self, *_):
        info_on = self.show["Static Info"].isChecked()
        for eye in self._active_eyes():
            self.info_cards[eye].setVisible(info_on)
        for c, row_label in enumerate(self.ROWS, start=1):
            on = self.show[row_label].isChecked()
            for eye in self._active_eyes():
                self.cards[(row_label, eye)].setVisible(on)
            self.grid.setColumnStretch(c, 1 if on else 0)
        if self.built:
            self._schedule()

    # ------------------------------------------------------------
    def _path(self, row_label, eye, idx=None):
        return self.files.image_path(row_label, eye, self.index if idx is None else idx)

    def _render(self):
        if self.files is None:
            return
        idx = self.index
        want = []
        for row_label in self.ROWS:
            for eye in self._active_eyes():
                path = self._path(row_label, eye, idx)
                view = self.image_views[(row_label, eye)]
                self.view.report_frames[(self.REPORT_KEY[row_label], eye)] = path
                if path is None:
                    view.set_image(None)
                    view.set_placeholder("Image not found.")
                    continue
                img = self.images.get_(path)
                if img is not None:
                    view.set_image(img)
                elif self.show[row_label].isChecked():
                    want.append(path)
        if want:
            self._load_images(want, idx)
        self._stats_timer.start()          # info tables once the slider settles
        # prefetch neighbours so stepping is instant
        nb = [self._path(rl, e, j) for j in (idx - 1, idx + 1) if 0 <= j <= self.slider_max
              for rl in self.ROWS if self.show[rl].isChecked() for e in self._active_eyes()]
        nb = [p for p in nb if p and p not in self.images and p not in self._pending_images]
        if nb:
            self._load_images(nb, None)

    def _load_images(self, paths, idx):
        paths = [p for p in paths if p not in self._pending_images]
        if not paths:
            return
        self._pending_images.update(paths)

        def work():
            if idx is not None and self.index != idx:
                return []                  # slider already moved on - skip
            return [(p, load_qimage(p)) for p in paths]

        def done(result):
            for p in paths:
                self._pending_images.discard(p)
            for p, img in result:
                if img is not None:
                    self.images.put(p, img)
            if self.index == idx or idx is None:
                self._paint_current()

        def failed(_err):
            for p in paths:
                self._pending_images.discard(p)

        workers.run_task(work, on_done=done, on_error=failed, owner=self)

    def _paint_current(self):
        for row_label in self.ROWS:
            for eye in self._active_eyes():
                path = self._path(row_label, eye)
                img = self.images.get_(path) if path else None
                if img is not None:
                    self.image_views[(row_label, eye)].set_image(img)

    def _render_stats(self, idx):
        stats_cache = self.view.stats_cache
        feet_cache = self._feet_cache()
        for eye in self._active_eyes():
            raw = self._path("Frame", eye, idx)
            if raw is None:
                self._fill_info(eye, None)
                continue
            if raw in stats_cache:
                self._fill_info(eye, stats_cache[raw], feet=feet_cache.get(raw))
                if raw not in self.maps or raw not in feet_cache:
                    self._compute_maps(raw, eye, idx)      # hover read-out + left/right areas
            else:
                self._fill_info(eye, None, pending=True)
                self._compute_maps(raw, eye, idx)

    def _feet_cache(self):
        cache = getattr(self.view, "feet_cache", None)
        if cache is None:
            cache = {}
            try:
                self.view.feet_cache = cache
            except Exception:
                pass
        return cache

    def unit_changed(self):
        if self.built and self.files is not None:
            self._render_stats(self.index)

    def _fill_info(self, eye, stats, pending=False, feet=None):
        """Populate the static-info card for the currently selected raw frame."""
        unit = app_settings.pressure_unit()
        rows = []
        rows.append(("subject", "Subject", str(self.subject) if self.subject is not None else "–"))
        rows.append(("weight_kg", "Weight (kg)", P.format_value(self.weight)))
        if stats is None:
            value_map = {key: ("..." if pending else "–") for _, key, _ in P.INFO_FIELDS if key not in {"subject", "weight_kg"}}
        else:
            value_map = {key: P.format_value(P.info_value(stats, key), P.info_decimals(key))
                         for _, key, _ in P.INFO_FIELDS}
        for text, key in P.visible_info_fields(unit):
            if key in {"subject", "weight_kg"}:
                continue
            rows.append((key, text, value_map.get(key, "–")))
            if key == "contact_area_cm2":
                # per-foot areas: the same values Spot Marching uses (left / right image half)
                for foot in ("left", "right"):
                    v = feet.get(foot) if feet else None
                    rows.append((f"{foot}_area", f"  {foot.title()} foot area (cm²)",
                                 P.format_value(v) if v is not None else ("..." if pending or stats is not None else "–")))
        self.info_tables[eye].set_rows(rows)

    def _compute_maps(self, raw, eye, idx):
        if raw in self._pending_maps:
            return
        self._pending_maps.add(raw)
        weight = self.weight

        def work():
            maps = P.compute_pressure_maps(raw, weight)
            # Keep the raw frame as the visual base. The four COP points are
            # calculated from this same raw pressure map, never from a saved
            # COP overlay image.
            info = P.region_static_info(maps) if maps is not None else None
            feet = ({f: info["individual"][f]["contact_area_cm2"] for f in ("left", "right")} if info else None)
            return maps, P.stats_from_pressure_maps(maps), feet

        def done(result):
            self._pending_maps.discard(raw)
            maps, stats, feet = result
            self.maps.put(raw, maps)
            self.view.stats_cache[raw] = stats
            if feet is not None:
                self._feet_cache()[raw] = feet
            if self.index == idx:
                self._fill_info(eye, stats, feet=feet)

        def failed(_e):
            self._pending_maps.discard(raw)

        workers.run_task(work, on_done=done, on_error=failed, owner=self)


    def _hover(self, view, row_label, eye, fx, fy, gpos):
        """Show the pressure value under the pointer using the raw frame map."""
        raw = self._path("Frame", eye)
        maps = self.maps.get_(raw) if raw else None
        unit = app_settings.pressure_unit()
        ul = app_settings.pressure_unit_label(unit)
        head = (f"<span style='color:#9fb0c8'>{EYE_TITLE[eye]} · "
                f"{row_label} · frame {self.index}</span>")
        if maps is None:
            if raw is not None:
                self._compute_maps(raw, eye, self.index)
            note = "..." if raw else "no pressure data"
            html = f"{head}<br>{note}"
        else:
            px = min(max(int(fx * maps["width"]), 0), maps["width"] - 1)
            py = min(max(int(fy * maps["height"]), 0), maps["height"] - 1)
            if maps["valid"][py, px]:
                reading = (f"<span style='font-size:12pt; font-weight:600'>"
                           f"{P.format_pressure(P.map_value(maps, unit, py, px), unit)} {ul}</span>")
            else:
                reading = (f"<span style='font-size:12pt; font-weight:600'>0 {ul}</span> "
                           f"<span style='color:#9fb0c8'>(no contact)</span>")
            html = (f"{head}<br>{reading}{self._adc_line(eye, raw, fx, fy)}<br>"
                    f"<span style='color:#9fb0c8'>at "
                    f"({fx * maps['mat_width_cm']:.1f}, {fy * maps['mat_height_cm']:.1f}) cm on the mat</span>")
        hover_tip(view).show_text(gpos, html)

    def _adc_line(self, eye, raw, fx, fy):
        """Raw ADC of the sensor cell under the pointer, from the frame's matrix in continuous_*.csv."""
        matrix = self.adc.matrix(eye, frame_number(raw, self.index), owner=self)
        if matrix is None:
            return pending_line() if self.adc.is_loading(eye) else ""
        return adc_line(matrix, fx, fy, self.adc.threshold)



# ============================================================
# PRESSURE
# ============================================================

class PressureTab(QWidget):

    def __init__(self, view):
        super().__init__()
        self.view = view
        self.files = None
        self.data = None
        self.task = None
        self.plots = {}
        self.built = False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack)

        self.loading = LoadingPanel("Computing pressure curves…", with_progress=True)
        self.loading.detail.setText("The rest of the app stays usable meanwhile.")
        self.stack.addWidget(self.loading)
        self.message = EmptyState("alert", "", "")
        self.stack.addWidget(self.message)

        self.plots_page = QWidget()
        pl = QVBoxLayout(self.plots_page)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(12)
        bar = WrapToolbar()
        self.t_lines = ToggleSwitch("Lines", True)
        self.t_points = ToggleSwitch("Points", False)
        for t in (self.t_lines, self.t_points):
            bar.left_layout.addWidget(t)
            t.toggled.connect(self.redraw)
        bar.left_layout.addStretch(1)
        self.controls = ViewControls(_set_white_plots, show_lock=True, reset_text="Reset view")
        self.controls.reset.connect(self.reset_view)
        self.controls.lock_changed.connect(self._sync_lock)
        bar.right_layout.addWidget(self.controls)
        pl.addWidget(bar)
        row = QHBoxLayout()
        row.setSpacing(12)
        for key in ("max", "avg"):
            card = Card("", icon="chart", padding=10, spacing=4)
            canvas = PlotCanvas(figsize=(4, 3), pad=0.7)
            card.add(canvas, 1)
            row.addWidget(card, 1)
            cursor = BlitCursor(canvas)
            self.plots[key] = {"card": card, "canvas": canvas, "ax": None, "cursor": cursor, "view_ready": False}

        for key in ("max", "avg"):
            other = "avg" if key == "max" else "max"
            canvas = self.plots[key]["canvas"]
            self.plots[key]["zoom"] = ZoomPan(
                canvas,
                lambda k=key: self.plots[k]["ax"],
                self.controls.zoom_step,
                axes="y",
                lock=self.controls.locked,
                get_linked_ax=lambda o=other: self.plots[o]["ax"],
                linked_canvas=self.plots[other]["canvas"],
                lock_axes="xy",
                # Normal wheel zooms only vertically. Ctrl+wheel enables
                # both axes, but X is always constrained to 0..frame_count.
                get_bounds=lambda k=key: {
                    "x": (0.0, float(max(len(self.data["x"]) if self.data is not None else 1, 1))),
                    "y": self.plots[k].get("limits", ((0.0, 1.0), (0.0, 1.0)))[1],
                },
            )
            canvas.mpl_connect("motion_notify_event", lambda e, k=key: self._on_motion(e, k))
            canvas.mpl_connect("figure_leave_event", lambda e: self._hide())
        pl.addLayout(row, 1)
        strip = QHBoxLayout()
        strip.setSpacing(12)
        self.summary = {}
        for key, caption in (("max_open", "Peak · eyes open"), ("max_closed", "Peak · eyes closed"),
                             ("avg_open", "Average · eyes open"), ("avg_closed", "Average · eyes closed")):
            tile = StatTile(caption, "", "gauge", stacked=True)
            tile.value.setProperty("role", "h3")
            self.summary[key] = tile
            strip.addWidget(tile)
        pl.addLayout(strip)
        self.stack.addWidget(self.plots_page)
        theme.manager().changed.connect(self.redraw)

    def _zoom_all(self, zoom_in=True):
        for p in self.plots.values():
            z = p.get("zoom")
            if z is not None: z.zoom_by(zoom_in)

    def set_session(self, files):
        if self.task is not None:
            self.task.cancel_task()
            self.task = None
        self.files = files
        self.data = None
        self.built = False
        for p in self.plots.values():
            p["view_ready"] = False

    def ensure_built(self):
        if self.built or self.files is None:
            return
        self.built = True
        files = self.files
        weight = files.weight_kg
        n = files.raw_frame_count()
        if n == 0 or weight is None:
            self.message.set(title="Not enough data to compute pressure curves",
                             text="Missing frame images or subject weight.")
            self.stack.setCurrentWidget(self.message)
            return
        cached = self.view.page.pressure_cache.get(self.view.pressure_key())
        if cached is not None:
            self._show(cached)
            return
        self.loading.title.setText(f"Computing pressure curves for {n} frames per eye…")
        self.loading.set_progress(0, 2 * n)
        self.stack.setCurrentWidget(self.loading)
        self.task = self.view.compute_pressure(on_progress=self._progress, on_done=self._show, on_error=self._error)

    def _progress(self, done, total, _text=""):
        self.loading.set_progress(done, total, f"{done} / {total} images")

    def _error(self, err):
        self.message.set(title="Could not compute pressure curves", text=str(err))
        self.stack.setCurrentWidget(self.message)

    def _show(self, data):
        self.task = None
        if data is None:
            return
        self.data = data
        self.stack.setCurrentWidget(self.plots_page)
        for p in self.plots.values():
            p["view_ready"] = False
        self.redraw()

    def _series(self):
        unit = app_settings.pressure_unit()
        s = self.data["series"]
        return unit, {
            "max": (s["open"]["max"][unit], s["closed"]["max"][unit]),
            "avg": (s["open"]["avg"][unit], s["closed"]["avg"][unit]),
        }

    def redraw(self, *_):
        if self.data is None:
            return
        self._draw_plot("max", "Maximum Pressure")
        QTimer.singleShot(0, lambda: self._draw_plot("avg", "Average Pressure"))
        self._summary()

    def _draw_plot(self, key, title):
        if self.data is None:
            return
        pal = theme.manager().plot_palette()
        unit, series = self._series()
        ul = app_settings.pressure_unit_label(unit)
        x = self.data["x"]
        p = self.plots[key]
        open_y, closed_y = series[key]
        p["card"].set_title(f"{title} ({ul})")
        p["limits"] = charts.pressure_default_limits(len(x), open_y, closed_y)
        if p.get("unit") != unit:
            p["view_ready"] = False
        p["unit"] = unit
        old = p["ax"]
        old_ylim = old.get_ylim() if old is not None and p["view_ready"] else None
        fig = p["canvas"].figure
        fig.clf()
        fig.set_facecolor(pal["bg"])
        ax = fig.add_subplot(111)
        charts.draw_pressure_curve(ax, x, open_y, closed_y, pal, self.t_lines.isChecked(),
                                   self.t_points.isChecked(), title=None, unit_label=ul)
        ax.set_xlim(p["limits"][0])
        ax.set_ylim(old_ylim if old_ylim is not None else p["limits"][1])
        p["view_ready"] = True
        p["ax"] = ax
        p["cursor"].reset([ax], pal["fg"])
        p["canvas"].set_background(pal["bg"])
        p["canvas"].request_layout()

    def _sync_lock(self, on):
        """Synchronize the Maximum/Average pressure plot views when Lock Zoom is enabled."""
        if not on:
            return
        a = self.plots["max"]["ax"]
        b = self.plots["avg"]["ax"]
        if a is not None and b is not None:
            b.set_xlim(a.get_xlim())
            b.set_ylim(a.get_ylim())
            self.plots["avg"]["canvas"].draw_idle()

    def _summary(self):
        unit, series = self._series()
        ul = app_settings.pressure_unit_label(unit)

        def stat(a):
            a = np.asarray(a, float)
            a = a[np.isfinite(a)]
            return (float(a.mean()), float(a.std())) if a.size else (None, None)

        d = P.UNIT_DECIMALS.get(unit, 2)
        for key, arr in (("max_open", series["max"][0]), ("max_closed", series["max"][1]),
                         ("avg_open", series["avg"][0]), ("avg_closed", series["avg"][1])):
            mean, sd = stat(arr)
            self.summary[key].set_value("–" if mean is None else f"{mean:.{d}f} ± {sd:.{d}f}",
                                        "" if mean is None else f"{ul}  ·  mean ± SD")

    def hideEvent(self, e):
        if self.data is not None:
            self._hide()
        super().hideEvent(e)

    def reset_view(self):
        for p in self.plots.values():
            if p["ax"] is None:
                continue
            p["ax"].set_xlim(0.0, float(max(len(self.data["x"]) if self.data is not None else 1, 1)))
            p["ax"].set_ylim(p["limits"][1])
            p["canvas"].draw_idle()

    def unit_changed(self):
        if self.data is not None:
            self.redraw()

    def _hide(self):
        for p in self.plots.values():
            p["cursor"].move(None)
        tip = hover_tip(self)
        tip.hide()

    def _on_motion(self, event, key):
        p = self.plots[key]
        n = len(self.data["x"]) if self.data else 0
        if self.data is None or event.inaxes is not p["ax"] or event.xdata is None or n == 0:
            self._hide()
            return
        frame = int(round(event.xdata))
        if frame < 0 or frame >= n:
            self._hide()
            return
        for q in self.plots.values():
            q["cursor"].move(frame)
        unit, series = self._series()
        ul = app_settings.pressure_unit_label(unit)

        def f(v, d=P.UNIT_DECIMALS.get(unit, 2)):
            return "n/a" if v is None or not np.isfinite(v) else f"{v:.{d}f}"

        pal = theme.manager()
        eo = (series["max"][0][frame], series["avg"][0][frame])
        ec = (series["max"][1][frame], series["avg"][1][frame])
        html = (
            f"<b>Frame {frame}</b>"
            f"<table cellspacing='0' cellpadding='2' style='margin-top:3px'>"
            f"<tr><td></td><td style='color:#9fb0c8'>max</td><td style='color:#9fb0c8'>&nbsp;avg</td></tr>"
            f"<tr><td style='color:{pal.accent}'>● Eyes Open&nbsp;&nbsp;</td><td align='right'>{f(eo[0])}</td>"
            f"<td align='right'>&nbsp;{f(eo[1])}</td></tr>"
            f"<tr><td style='color:{pal.contrast}'>● Eyes Closed&nbsp;&nbsp;</td><td align='right'>{f(ec[0])}</td>"
            f"<td align='right'>&nbsp;{f(ec[1])}</td></tr></table>"
            f"<span style='color:#9fb0c8'>{ul}</span>"
        )
        canvas = p["canvas"]
        dpr = canvas.devicePixelRatioF() or 1.0
        local = QPoint(int(event.x / dpr), int(canvas.height() - event.y / dpr))
        hover_tip(canvas).show_text(canvas.mapToGlobal(local), html)

    def report_state(self):
        out = {"lines": self.t_lines.isChecked(), "points": self.t_points.isChecked(), "ylim": {}}
        for key, p in self.plots.items():
            if p["ax"] is not None and p["view_ready"]:
                out["ylim"][key] = tuple(p["ax"].get_ylim())
        out["unit"] = app_settings.pressure_unit()
        return out


# ============================================================
# POSTURAL VIEW
# ============================================================

class PosturalView(QWidget):

    def __init__(self, page):
        super().__init__()
        self.page = page
        self.files = None
        self.path = None
        self.stats_cache = {}          # raw frame path -> stats (shared by overview + pressure)
        self.report_frames = {}        # (normal|cop|max, eye) -> path shown in the overview
        self.report_stats = {}         # eye -> stats of the shown frame
        self.fps = {"open": None, "close": None}
        self._token = 0

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.stack = QStackedWidget()
        lay.addWidget(self.stack)
        self.loading = LoadingPanel("Loading session…")
        self.stack.addWidget(self.loading)
        self.error = EmptyState("alert", "Postural CG variation CSV(s) not found", "")
        self.stack.addWidget(self.error)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.cg = CGTab()
        self.cg_frames = CGAlongFramesTab()
        self.videos = VideosTab()
        self.overview = OverviewTab(self)
        self.static_info = StaticInfoTab(self, postural=True)
        self.pressure = PressureTab(self)
        for w, text, icon in ((self.cg, "CG Variation", "target"), (self.cg_frames, "CG Along Frames", "chart"),
                              (self.videos, "Videos", "video"), (self.overview, "Mid-Frame Overview", "grid"),
                              (self.static_info, "Static Info", "list"), (self.pressure, "Pressure", "chart")):
            self.tabs.addTab(w, text)
        self._tab_icons = ("target", "chart", "video", "grid", "list", "chart")
        self._refresh_tab_icons()
        theme.manager().changed.connect(self._refresh_tab_icons)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.stack.addWidget(self.tabs)

    def _refresh_tab_icons(self):
        m = theme.manager()
        for i, name in enumerate(self._tab_icons):
            self.tabs.setTabIcon(i, icons.get(name, m.t.text2, 16, checked_color=m.accent_text))

    def load(self, path):
        self._token += 1
        token = self._token
        self.path = path
        self.stack.setCurrentWidget(self.loading)
        self.report_frames = {}
        self.report_stats = {}
        self.stats_cache = self.page.stats_cache_for(path)
        self.videos.set_videos(None, None)
        self.overview.set_session(None)
        self.pressure.set_session(None)

        def work():
            files = S.load_postural_files(path)
            dev_open = S.read_deviation_csv(files.open_csv)
            dev_close = S.read_deviation_csv(files.close_csv)
            fps = {"open": S.video_fps(files.open_video), "close": S.video_fps(files.close_video)}
            return files, dev_open, dev_close, fps

        def done(result):
            if token != self._token:
                return
            files, dev_open, dev_close, fps = result
            self.files = files
            self.fps = fps
            missing = [p for p, d in ((files.open_csv, dev_open), (files.close_csv, dev_close)) if d is None]
            if missing:
                self.error.set(text="\n".join(missing))
                self.stack.setCurrentWidget(self.error)
                self.page.postural_loaded(files)
                return
            self.stack.setCurrentWidget(self.tabs)
            self.cg.load(dev_open, dev_close, fps["open"], fps["close"])
            self.cg_frames.load(dev_open, dev_close)
            self.videos.set_videos(files.open_video, files.close_video)
            self.overview.set_session(files)
            self.static_info.load(files)
            self.pressure.set_session(files)
            self._tab_changed(self.tabs.currentIndex())
            self.page.postural_loaded(files)

        def failed(err):
            if token != self._token:
                return
            self.error.set(title="Could not load this session", text=str(err))
            self.stack.setCurrentWidget(self.error)
            self.page.postural_loaded(None)

        workers.run_task(work, on_done=done, on_error=failed, owner=self)

    def _tab_changed(self, index):
        hide_hover_tips()
        widget = self.tabs.widget(index)
        if widget is self.cg_frames:
            self.cg_frames.redraw()
        elif widget is self.videos:
            self.videos.ensure_built()
        elif widget is self.overview:
            self.overview.ensure_built()
        elif widget is self.pressure:
            self.pressure.ensure_built()

    def unit_changed(self):
        self.overview.unit_changed()
        self.pressure.unit_changed()

    # ---- pressure series (shared by the Pressure tab and the report)
    def pressure_key(self):
        f = self.files
        return (os.path.abspath(f.path), f.raw_frame_count(), f.weight_kg) if f else None

    def compute_pressure(self, on_progress=None, on_done=None, on_error=None):
        files = self.files
        key = self.pressure_key()
        cache = self.page.pressure_cache
        stats_cache = self.stats_cache
        n = files.raw_frame_count()
        open_paths = files.raw_frame_paths("open")[:n]
        closed_paths = files.raw_frame_paths("closed")[:n]
        weight = files.weight_kg

        def work(progress=None, cancel=None):
            return P.series_for_frames(open_paths, closed_paths, weight, progress=progress,
                                       cancel_event=cancel, cache=stats_cache)

        def done(data):
            if data is not None:
                cache[key] = data
            if on_done:
                on_done(data)

        return workers.run_task(work, on_done=done, on_error=on_error, on_progress=on_progress, owner=self)

    def report_payload(self):
        if self.files is None:
            return None
        f = self.files
        return {
            "kind": "postural",
            "path": self.path,
            "files": f,
            "info": f.info,
            "subject": f.subject,
            "weight_kg": f.weight_kg,
            "dev": dict(self.cg.dev),
            "fps": dict(self.fps),
            "cg_state": self.cg.report_state(),
            "sway": self.cg.metrics(),
            "frames": dict(self.report_frames),
            "frame_index": self.overview.index if self.overview.built else None,
            "frame_stats": dict(self.report_stats),
            "pressure": self.page.pressure_cache.get(self.pressure_key()),
            "pressure_state": self.pressure.report_state(),
        }

    def shutdown(self):
        self.videos.release()
        if self.pressure.task is not None:
            self.pressure.task.cancel_task()
