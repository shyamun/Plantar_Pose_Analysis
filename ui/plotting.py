"""
ui/plotting.py

Interactive matplotlib inside Qt.

    PlotCanvas        FigureCanvasQTAgg that re-lays itself out (tight
                      layout) only on resize / redraw - not on every pan
                      frame - so zooming and panning stay fluid.
    ZoomPan           scroll to zoom at the cursor, drag to pan, bounds,
                      axis restriction, Lock Zoom mirroring (port of the old
                      plot_tools.attach_zoom_pan).
    BlitCursor        vertical hover line drawn with blitting (no full
                      redraw per mouse move).
    ViewControls      Reset / White plots / Lock Zoom / Zoom step row.
"""

from PySide6.QtCore import QEvent, QTimer, Qt, Signal
from PySide6.QtGui import QNativeGestureEvent
from PySide6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QSizePolicy, QWidget

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ui import theme
from ui.widgets import ToggleSwitch, button


def _subplot_params(fig):
    p = fig.subplotpars
    return (p.left, p.right, p.bottom, p.top, p.wspace, p.hspace)


class PlotCanvas(FigureCanvasQTAgg):

    def __init__(self, parent=None, figsize=(4, 3), pad=0.9, min_size=(260, 200)):
        fig = Figure(figsize=figsize, dpi=100)
        super().__init__(fig)
        if parent is not None:
            self.setParent(parent)
        self._pad = pad
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(*min_size)
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._layout_timer = QTimer(self)
        self._layout_timer.setSingleShot(True)
        self._layout_timer.setInterval(40)
        self._layout_timer.timeout.connect(self.relayout)
        self.layout_callback = None      # optional: custom layout function(fig)
        self._zoom_handler = None
        self._mouse_handler = None
        self._native_gesture_handler = None

    def relayout(self, draw=True):
        fig = self.figure
        try:
            if self.layout_callback is not None:
                self.layout_callback(fig)
            elif fig.axes:
                # tight_layout measures the tick labels of the previous layout. When that
                # moves the axes, their ticks can change too (e.g. a new "150" right at
                # the edge, which then gets clipped), so repeat until the layout settles
                # (usually 1-2 passes).
                before = _subplot_params(fig)
                for _ in range(3):
                    fig.tight_layout(pad=self._pad)
                    after = _subplot_params(fig)
                    if max(abs(a - b) for a, b in zip(before, after)) < 0.002:
                        break
                    before = after
        except Exception:
            pass
        if draw:
            self.draw_idle()

    def request_layout(self):
        """Lay out + draw once, shortly (coalesces resizes and redraws into one draw)."""
        self._layout_timer.start()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._layout_timer.start()

    def set_zoom_handler(self, handler):
        """Install a direct Qt wheel handler for reliable zooming."""
        self._zoom_handler = handler

    def wheelEvent(self, event):
        if self._zoom_handler is not None and self._zoom_handler(event):
            event.accept()
            return
        super().wheelEvent(event)

    def set_mouse_handler(self, handler):
        self._mouse_handler = handler

    def set_native_gesture_handler(self, handler):
        self._native_gesture_handler = handler

    def mousePressEvent(self, event):
        if self._mouse_handler is not None and self._mouse_handler("press", event):
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._mouse_handler is not None and self._mouse_handler("move", event):
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._mouse_handler is not None and self._mouse_handler("release", event):
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def event(self, event):
        if event.type() == QEvent.Type.NativeGesture and self._native_gesture_handler is not None:
            if self._native_gesture_handler(event):
                event.accept()
                return True
        return super().event(event)

    def set_background(self, color):
        self.figure.set_facecolor(color)
        self.setStyleSheet(f"background: {color};")


# ============================================================
# ZOOM / PAN
# ============================================================

def _clamp(limits, max_limit):
    return [max(min(v, max_limit), -max_limit) for v in limits]


def _fit_within(limits, bounds):
    """Keep a view range inside bounds (never wider; shifted back if panned past an edge)."""
    a, b = limits
    inverted = a > b
    lo, hi = min(a, b), max(a, b)
    b_lo, b_hi = min(bounds), max(bounds)
    span = hi - lo
    if span >= b_hi - b_lo:
        lo, hi = b_lo, b_hi
    elif lo < b_lo:
        lo, hi = b_lo, b_lo + span
    elif hi > b_hi:
        lo, hi = b_hi - span, b_hi
    return (hi, lo) if inverted else (lo, hi)


class ZoomPan:
    """
    Scroll-to-zoom (centered on the mouse) and left-drag panning for the Axes
    returned by get_ax(). Views are clamped to +/- max_limit. When
    lock_var() is true every change is mirrored onto get_linked_ax().

    axes        "xy", "x" or "y" - which axis zoom/pan may change
    get_bounds  optional () -> {"x": (lo, hi), "y": (lo, hi)} hard view limits
    """

    def __init__(self, canvas, get_ax, zoom_step, max_limit=float("inf"), lock=None,
                 get_linked_ax=None, linked_canvas=None, lock_axes="xy", axes="xy", get_bounds=None,
                 on_change=None, link_apply=None):
        self.link_apply = link_apply        # optional (other_ax, xlim, ylim): custom mirroring onto the linked Axes
        self.canvas = canvas
        self.get_ax = get_ax
        self.zoom_step = zoom_step          # callable -> float
        self.max_limit = max_limit
        self.lock = lock                    # callable -> bool
        self.get_linked_ax = get_linked_ax
        self.linked_canvas = linked_canvas
        self.lock_axes = lock_axes
        self.axes = axes
        self.get_bounds = get_bounds
        self.on_change = on_change
        canvas.set_zoom_handler(self._qt_wheel)
        canvas.set_mouse_handler(self._qt_mouse)
        canvas.set_native_gesture_handler(self._qt_native_gesture)
        self.pan = {"dragging": False, "axes": self.axes}
        canvas.mpl_connect("scroll_event", self._on_scroll)
        canvas.mpl_connect("button_press_event", self._on_press)
        canvas.mpl_connect("motion_notify_event", self._on_motion)
        canvas.mpl_connect("button_release_event", self._on_release)

    def _restrict(self, ax, xlim, ylim, axes=None):
        active_axes = self.axes if axes is None else axes
        if "x" not in active_axes:
            xlim = ax.get_xlim()
        if "y" not in active_axes:
            ylim = ax.get_ylim()
        bounds = self.get_bounds() if self.get_bounds is not None else None
        if bounds:
            if bounds.get("x") is not None and "x" in active_axes:
                xlim = _fit_within(xlim, bounds["x"])
            if bounds.get("y") is not None and "y" in active_axes:
                ylim = _fit_within(ylim, bounds["y"])
        return list(xlim), list(ylim)

    def _apply(self, ax, xlim, ylim):
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        self.canvas.draw_idle()
        if self.lock is not None and self.lock() and self.get_linked_ax is not None:
            other = self.get_linked_ax()
            if other is not None and self.linked_canvas is not None and self.link_apply is not None:
                self.link_apply(other, xlim, ylim)
                self.linked_canvas.draw_idle()
            elif other is not None and self.linked_canvas is not None:
                if "x" in self.lock_axes:
                    other.set_xlim(xlim)
                if "y" in self.lock_axes:
                    other.set_ylim(ylim)
                self.linked_canvas.draw_idle()
        if self.on_change is not None:
            self.on_change()

    def _zoom_at(self, xdata, ydata, scale, axes=None):
        ax = self.get_ax()
        if ax is None:
            return False
        active_axes = self.axes if axes is None else axes
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        if x1 == x0 or y1 == y0:
            return False
        relx = (x1 - xdata) / (x1 - x0)
        rely = (y1 - ydata) / (y1 - y0)
        # Build both ranges, then _restrict() restores any axis that is not
        # active. This gives the required behavior: normal scroll/buttons can
        # be vertical-only, while Ctrl+scroll can enable both axes.
        new_w = (x1 - x0) * scale
        new_h = (y1 - y0) * scale
        xlim = _clamp([xdata - new_w * (1 - relx), xdata + new_w * relx], self.max_limit)
        ylim = _clamp([ydata - new_h * (1 - rely), ydata + new_h * rely], self.max_limit)
        xlim, ylim = self._restrict(ax, xlim, ylim, active_axes)
        self._apply(ax, xlim, ylim)
        return True

    def zoom_by(self, zoom_in=True):
        ax = self.get_ax()
        if ax is None:
            return
        factor = float(self.zoom_step())
        if factor <= 1.0:
            factor = 1.2
        scale = 1.0 / factor if zoom_in else factor
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        self._zoom_at((x0 + x1) / 2.0, (y0 + y1) / 2.0, scale)

    def _qt_pos_to_display(self, pos):
        """Qt logical widget position -> matplotlib display coordinates (physical px, origin bottom-left)."""
        try:
            dpr = float(self.canvas.devicePixelRatioF())
        except Exception:
            dpr = 1.0
        # Matplotlib's renderer uses physical pixels on HiDPI displays.
        return float(pos.x()) * dpr, float(self.canvas.height() - pos.y()) * dpr

    def _qt_pos_to_data(self, pos):
        ax = self.get_ax()
        if ax is None:
            return None
        # Convert the Qt logical position into the same coordinate space as
        # Axes.bbox/transData, then convert to data coordinates.
        mx, my = self._qt_pos_to_display(pos)
        if not ax.bbox.contains(mx, my):
            return None
        try:
            return ax.transData.inverted().transform((mx, my))
        except Exception:
            return None

    def _qt_wheel(self, event):
        ax = self.get_ax()
        if ax is None:
            return False
        pt = self._qt_pos_to_data(event.position())
        if pt is None:
            return False
        delta = event.angleDelta().y()
        # Windows Precision Touchpads often report only pixelDelta.  Do not
        # require angleDelta, otherwise two-finger scrolling appears dead.
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta == 0:
            return False
        factor = float(self.zoom_step())
        if factor <= 1.0:
            factor = 1.2
        # Mouse wheels arrive in 120-unit steps; touchpads can arrive as small
        # pixel deltas. Use a smooth exponential scale for touchpads so many
        # tiny events behave like one continuous zoom rather than 1.2x per pixel.
        raw = float(delta)
        if abs(event.angleDelta().y()) > 0:
            steps = raw / 120.0
        else:
            steps = raw / 120.0
        import math
        scale = factor ** (-steps)
        if abs(scale - 1.0) < 1e-4:
            return False
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        active_axes = "xy" if ctrl else self.axes
        return self._zoom_at(float(pt[0]), float(pt[1]), scale, active_axes)

    def _qt_native_gesture(self, event):
        # Precision touchpads may expose pinch as a native Zoom gesture rather
        # than a wheel. Treat pinch as a two-axis zoom centred under the gesture.
        try:
            if event.gestureType() != Qt.NativeGestureType.ZoomNativeGesture:
                return False
        except Exception:
            return False
        pt = self._qt_pos_to_data(event.position())
        if pt is None:
            return False
        value = float(event.value())
        if abs(value) < 1e-5:
            return False
        # Native gesture values are incremental. Keep the response smooth and
        # deliberately conservative so a fast pinch cannot jump past bounds.
        import math
        scale = math.exp(-value * 0.8)
        return self._zoom_at(float(pt[0]), float(pt[1]), scale, "xy")

    def _qt_mouse(self, kind, event):
        ax = self.get_ax()
        if ax is None:
            return False
        if kind == "press":
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            disp = self._qt_pos_to_display(event.position())
            if not ax.bbox.contains(*disp):
                return False
            ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            active_axes = "xy" if ctrl else self.axes
            self.canvas.setFocus(Qt.FocusReason.MouseFocusReason)
            self.pan = {
                "dragging": True,
                "axes": active_axes,
                "start_disp": disp,
                # The pan is measured with the view as it was when the button went down.
                # (v27 converted every move with the view the drag had already shifted, so
                # every other step cancelled out: the plot followed at half speed in jerks,
                # and it stopped as soon as the pointer left the plot area.)
                "inv": ax.transData.inverted().frozen(),
                "start_xlim": ax.get_xlim(),
                "start_ylim": ax.get_ylim(),
            }
            self.canvas.setCursor(Qt.CursorShape.ClosedHandCursor)
            return True
        if kind == "move" and self.pan.get("dragging"):
            # anywhere: Qt keeps sending moves while the button is held, even outside the plot
            inv = self.pan["inv"]
            sx, sy = inv.transform(self.pan["start_disp"])
            cx, cy = inv.transform(self._qt_pos_to_display(event.position()))
            dx, dy = float(cx - sx), float(cy - sy)
            axes = self.pan.get("axes", self.axes)
            xlim = [self.pan["start_xlim"][0] - dx, self.pan["start_xlim"][1] - dx]
            ylim = [self.pan["start_ylim"][0] - dy, self.pan["start_ylim"][1] - dy]
            xlim, ylim = self._restrict(ax, xlim, ylim, axes)
            self._apply(ax, xlim, ylim)
            return True
        if kind == "release":
            if event.button() == Qt.MouseButton.LeftButton and self.pan.get("dragging"):
                self.pan["dragging"] = False
                self.canvas.unsetCursor()
                return True
        return False

    def _on_scroll(self, event):
        ax = self.get_ax()
        if ax is None or event.inaxes is not ax or event.xdata is None or event.ydata is None:
            return
        try:
            factor = float(self.zoom_step())
        except (TypeError, ValueError):
            factor = 1.2
        if factor <= 1.0:
            factor = 1.2
        if event.button == "up":
            scale = 1.0 / factor
        elif event.button == "down":
            scale = factor
        else:
            return
        key = str(getattr(event, "key", "") or "").lower()
        ctrl = "control" in key or "ctrl" in key
        active_axes = "xy" if ctrl else self.axes
        self._zoom_at(event.xdata, event.ydata, scale, active_axes)

    def _on_press(self, event):
        return
        ax = self.get_ax()
        if ax is None or event.inaxes is not ax or event.button != 1:
            return
        self.canvas.setFocus(Qt.FocusReason.MouseFocusReason)
        # Normal drag follows the same axis rule as normal wheel zoom.
        # Ctrl+drag permits horizontal movement as well, still constrained
        # by the hard X/Y bounds.
        key = str(getattr(event, "key", "") or "").lower()
        active_axes = "xy" if "control" in key or "ctrl" in key else self.axes
        self.pan.update(
            dragging=True, axes=active_axes,
            start_pixel=(event.x, event.y),
            start_xlim=ax.get_xlim(),
            start_ylim=ax.get_ylim(),
            inv=ax.transData.inverted(),
        )
        self.canvas.setCursor(Qt.CursorShape.ClosedHandCursor)

    def _on_motion(self, event):
        return
        ax = self.get_ax()
        if ax is None or not self.pan["dragging"]:
            return
        sx, sy = self.pan["inv"].transform(self.pan["start_pixel"])
        cx, cy = self.pan["inv"].transform((event.x, event.y))
        dx, dy = cx - sx, cy - sy
        xlim = _clamp([self.pan["start_xlim"][0] - dx, self.pan["start_xlim"][1] - dx], self.max_limit)
        ylim = _clamp([self.pan["start_ylim"][0] - dy, self.pan["start_ylim"][1] - dy], self.max_limit)
        xlim, ylim = self._restrict(ax, xlim, ylim, self.pan.get("axes", self.axes))
        self._apply(ax, xlim, ylim)

    def _on_release(self, event):
        return
        if self.pan["dragging"]:
            self.pan["dragging"] = False
            self.canvas.unsetCursor()


# ============================================================
# BLITTED HOVER LINE
# ============================================================

class BlitCursor:
    """A vertical dashed line per Axes, moved with blitting."""

    def __init__(self, canvas):
        self.canvas = canvas
        self.lines = []
        self.background = None
        self.visible = False
        canvas.mpl_connect("draw_event", self._on_draw)

    def reset(self, axes_list, color):
        self.lines = []
        for ax in axes_list:
            line = ax.axvline(0, color=color, alpha=0.6, linewidth=1.1, linestyle=(0, (4, 3)),
                              animated=True, visible=False)
            self.lines.append(line)
        self.background = None

    def _on_draw(self, event):
        # called inside the canvas' paint: grab the clean background, then draw
        # the visible cursor straight into the buffer (no blit -> no recursive repaint)
        try:
            self.background = self.canvas.copy_from_bbox(self.canvas.figure.bbox)
        except Exception:
            self.background = None
        if self.visible:
            for line in self.lines:
                if line.get_visible():
                    line.axes.draw_artist(line)

    def _blit(self):
        if self.background is None:
            return
        self.canvas.restore_region(self.background)
        for line in self.lines:
            if line.get_visible():
                line.axes.draw_artist(line)
        self.canvas.blit(self.canvas.figure.bbox)

    def move(self, x):
        self.visible = x is not None
        for line in self.lines:
            if x is None:
                line.set_visible(False)
            else:
                line.set_xdata([x, x])
                line.set_visible(True)
        self._blit()


# ============================================================
# VIEW CONTROLS ROW
# ============================================================

class ViewControls(QWidget):
    """[Reset to Center]  (o) White plots  (o) Lock Zoom  Zoom step [1.20]"""

    reset = Signal()
    lock_changed = Signal(bool)

    def __init__(self, on_white_changed, show_lock=True, reset_text="Reset to Center", parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        self.reset_button = button(reset_text, icon="center", size="sm", icon_size=14)
        self.reset_button.clicked.connect(self.reset.emit)
        lay.addWidget(self.reset_button)
        self.white = ToggleSwitch("White plots", theme.manager().plots_white)
        self.white.toggled.connect(on_white_changed)
        lay.addWidget(self.white)
        self.lock = ToggleSwitch("Lock Zoom", False)
        self.lock.toggled.connect(self.lock_changed.emit)
        self.lock.setVisible(show_lock)
        lay.addWidget(self.lock)
        cap = QLabel("Zoom step")
        cap.setProperty("role", "secondary")
        lay.addWidget(cap)
        self.step = QDoubleSpinBox()
        self.step.setRange(1.05, 2.0)
        self.step.setSingleStep(0.05)
        self.step.setDecimals(2)
        self.step.setValue(1.2)
        self.step.setFixedWidth(92)
        lay.addWidget(self.step)
        theme.manager().changed.connect(self._sync_white)

    def _sync_white(self):
        white = theme.manager().plots_white
        if self.white.isChecked() != white:
            self.white.blockSignals(True)
            self.white.setChecked(white)
            self.white.blockSignals(False)

    def zoom_step(self):
        return self.step.value()

    def locked(self):
        return self.lock.isChecked()
