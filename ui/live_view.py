"""
ui/live_view.py

QtCaptureHost - what the new GUI hands to static_module /
posturography_module as `parent_frame` (see capture_host.py).

The capture modules build their own matplotlib figure (imshow of the 16x16
matrix with jet colours, a colorbar, a title and a status text) and drive
it with FuncAnimation - 20 updates/s for Postural, ~33/s for Static. A full
matplotlib redraw of that figure takes 60-120 ms, so drawing it 20-33 times
a second kept the GUI thread permanently busy (sluggish buttons, dropped
frames).

Here the figure gets a LiveCanvas instead of an on-screen matplotlib canvas:
    * FuncAnimation runs exactly as before (Qt timer, same interval, the
      module's update function - ADC threshold (v29), noise floor, gaussian
      smoothing, dynamic colour scaling (core/render.py) and the phase
      logic - is untouched)
    * after each update the LiveHeatmapView paints the figure's CURRENT
      state (image data, colour limits, colormap, title, status text,
      colorbar) with numpy/OpenCV + QPainter in a few milliseconds
    * the figure is still a real matplotlib figure: fig.savefig() (manual
      snapshot, 's' / space) renders it with matplotlib's default white look,
      so every file written to disk is unchanged
"""

import contextlib

import numpy as np
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath
from PySide6.QtWidgets import QSizePolicy, QVBoxLayout, QWidget

from matplotlib.backend_bases import KeyEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qt import TimerQT

from ui import theme
from ui.widgets import button

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


class _ButtonAdapter:
    """Gives a QPushButton the tiny Tk-style API the capture modules use."""

    def __init__(self, qbutton):
        self.qbutton = qbutton

    def config(self, state=None, **_ignored):
        if state is not None:
            try:
                self.qbutton.setEnabled(state != "disabled")
            except RuntimeError:
                pass

    configure = config


# ============================================================
# CANVAS (timers + events for matplotlib, painting delegated to Qt)
# ============================================================

class LiveCanvas(FigureCanvasAgg):
    """Agg canvas (so savefig works unchanged) with Qt timers; draw_idle -> fast Qt paint."""

    _timer_cls = TimerQT

    def __init__(self, figure, view):
        super().__init__(figure)
        self.view = view

    def draw_idle(self, *args, **kwargs):
        try:
            self.view.update()
        except RuntimeError:
            pass


_LUT_CACHE = {}


def _lut(cmap):
    key = getattr(cmap, "name", str(cmap))
    lut = _LUT_CACHE.get(key)
    if lut is None:
        lut = (cmap(np.linspace(0, 1, 256))[:, :3] * 255.0 + 0.5).astype(np.uint8)
        _LUT_CACHE[key] = lut
    return lut


def _ticks(vmin, vmax):
    from matplotlib.ticker import MaxNLocator
    try:
        locs = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(vmin, vmax)
    except Exception:
        return []
    eps = (vmax - vmin) * 1e-9
    return [v for v in locs if vmin - eps <= v <= vmax + eps]


def _fmt_tick(v):
    return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:g}"


class LiveHeatmapView(QWidget):
    """Paints the capture module's figure state (first image axes + colorbar + texts)."""

    def __init__(self, figure, parent=None):
        super().__init__(parent)
        self.figure = figure
        self.canvas = None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 320)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        theme.manager().changed.connect(self.update)

    # ---- matplotlib artists
    def _parts(self):
        fig = self.figure
        main = next((ax for ax in fig.axes if ax.images), None)
        if main is None:
            return None
        im = main.images[0]
        cax = next((ax for ax in fig.axes if ax is not main), None)
        texts = [t for t in main.texts if t.get_visible() and t.get_text()]
        return main, im, cax, texts

    # ---- painting
    def paintEvent(self, event):
        pal = theme.manager().plot_palette()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(pal["bg"]))
        parts = self._parts()
        if parts is None:
            p.end()
            return
        main, im, cax, texts = parts
        fg = QColor(pal["fg"])
        muted = QColor(pal["muted"])

        base = QFont(theme.UI_FONT_FAMILY or self.font().family())
        w, h = self.width(), self.height()
        title = main.get_title()
        title_h = 34 if title else 8
        bar_w, bar_gap, label_w = 16, 12, 64 if cax is not None else 0
        right_reserve = (bar_w + bar_gap + label_w) if cax is not None else 0
        side = int(max(80, min(w - 32 - right_reserve, h - title_h - 24)))
        group_w = side + right_reserve
        x0 = (w - group_w) / 2.0
        y0 = title_h + max(0, (h - title_h - 16 - side) / 2.0)
        target = QRectF(x0, y0, side, side)

        # title
        if title:
            f = QFont(base)
            f.setPointSizeF(11)
            f.setWeight(QFont.Weight.DemiBold)
            p.setFont(f)
            p.setPen(fg)
            p.drawText(QRectF(0, y0 - title_h, w, title_h - 6), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, title)

        # heatmap (same normalisation + colormap as imshow; cubic up-sampling like "bicubic")
        vmin, vmax = im.get_clim()
        arr = np.ma.filled(np.ma.asarray(im.get_array(), dtype=np.float32), 0.0)
        scale = (vmax - vmin) if vmax > vmin else 1.0
        norm = (arr - vmin) / scale
        dpr = self.devicePixelRatioF() or 1.0
        px = int(min(max(side * dpr, 16), 1400))
        interp = str(im.get_interpolation() or "").lower()
        if cv2 is not None and interp not in ("nearest", "none", "antialiased"):
            up = cv2.resize(norm.astype(np.float32), (px, px), interpolation=cv2.INTER_CUBIC)
        elif cv2 is not None:
            up = cv2.resize(norm.astype(np.float32), (px, px), interpolation=cv2.INTER_NEAREST)
        else:
            reps = max(1, px // max(arr.shape))
            up = np.kron(norm, np.ones((reps, reps), dtype=np.float32))
        idx = np.clip((up * 256.0).astype(np.int32), 0, 255)
        rgb = _lut(im.get_cmap())[idx]
        if getattr(im, "origin", "upper") == "lower":
            rgb = rgb[::-1]
        rgb = np.ascontiguousarray(rgb)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
        clip = QPainterPath()
        clip.addRoundedRect(target, 6, 6)
        p.save()
        p.setClipPath(clip)
        p.drawImage(target, qimg)
        p.restore()

        # status text(s) inside the axes, e.g. "PHASE 1: EYES OPEN (5.4s)"
        for t in texts:
            tx, ty = t.get_position()
            if t.get_transform() is not main.transAxes:
                continue
            f = QFont(base)
            f.setPointSizeF(max(8.0, float(t.get_fontsize()) * 0.95))
            f.setWeight(QFont.Weight.Bold if str(t.get_fontweight()) in ("bold", "700", "heavy") else QFont.Weight.Normal)
            p.setFont(f)
            fm = p.fontMetrics()
            lines = t.get_text().split("\n")
            tw = max(fm.horizontalAdvance(line) for line in lines) + 26
            th = fm.height() * len(lines) + 14
            cx = target.left() + tx * target.width()
            cy = target.bottom() - ty * target.height()
            box = QRectF(cx - tw / 2, cy - th / 2, tw, th)
            bbox = t.get_bbox_patch()
            if bbox is not None:
                fc = bbox.get_facecolor()
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor.fromRgbF(fc[0], fc[1], fc[2], fc[3]))
                p.drawRoundedRect(box, 8, 8)
            c = t.get_color()
            try:
                from matplotlib.colors import to_rgba
                r, g, b, a = to_rgba(c)
                p.setPen(QColor.fromRgbF(r, g, b, a))
            except Exception:
                p.setPen(QColor("#ffffff"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, t.get_text())

        # colorbar with ticks and label
        if cax is not None:
            bx = target.right() + bar_gap
            bar = QRectF(bx, target.top(), bar_w, target.height())
            lut = _lut(im.get_cmap())
            grad = np.ascontiguousarray(np.repeat(lut[::-1][:, None, :], 2, axis=1))
            gimg = QImage(grad.data, 2, 256, grad.strides[0], QImage.Format.Format_RGB888)
            p.drawImage(bar, gimg)
            p.setPen(muted)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(bar)
            f = QFont(base)
            f.setPointSizeF(8.5)
            p.setFont(f)
            p.setPen(fg)
            for v in _ticks(vmin, vmax):
                y = bar.bottom() - (v - vmin) / scale * bar.height()
                p.drawLine(int(bar.right()), int(y), int(bar.right() + 4), int(y))
                p.drawText(QRectF(bar.right() + 7, y - 9, 44, 18), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                           _fmt_tick(v))
            ylabel = cax.get_ylabel()
            if ylabel:
                p.save()
                p.translate(bar.right() + label_w - 2, bar.center().y())
                p.rotate(-90)
                f2 = QFont(base)
                f2.setPointSizeF(8.5)
                p.setFont(f2)
                p.setPen(muted)
                p.drawText(QRectF(-bar.height() / 2, -16, bar.height(), 18), Qt.AlignmentFlag.AlignCenter, ylabel)
                p.restore()
        p.end()

    # ---- keyboard -> matplotlib key_press_event (the modules' 's' / space shortcut)
    def keyPressEvent(self, event):
        text = event.text()
        if self.canvas is not None and text:
            key = " " if event.key() == Qt.Key.Key_Space else text
            try:
                KeyEvent("key_press_event", self.canvas, key)._process()
            except Exception:
                pass
            event.accept()
            return
        super().keyPressEvent(event)


# ============================================================
# HOST
# ============================================================

class QtCaptureHost:

    def __init__(self, container: QWidget):
        self.container = container
        self.layout = container.layout()
        if self.layout is None:
            self.layout = QVBoxLayout(container)
            self.layout.setContentsMargins(0, 0, 0, 0)
            self.layout.setSpacing(10)
        self.canvas = None
        self.view = None
        self.figure = None
        self.capture_button = None

    # ---- API used by the capture modules
    def add_capture_button(self, text, command):
        btn = button("  Capture snapshot", icon="camera", variant="primary", size="lg", icon_size=18)
        btn.setToolTip("Capture the current frame  (S or Space)")
        btn.clicked.connect(lambda: command())
        self.capture_button = btn
        self.layout.addWidget(btn)      # stays below the view (view is inserted at 0)
        return _ButtonAdapter(btn)

    def embed_figure(self, fig):
        view = LiveHeatmapView(fig)
        canvas = LiveCanvas(fig, view)
        view.canvas = canvas
        self.layout.insertWidget(0, view, 1)
        self.view, self.canvas, self.figure = view, canvas, fig
        view.setFocus()
        return canvas

    def plain_figure(self, fig):
        # the on-screen view paints itself; the figure keeps matplotlib's
        # default look, so a snapshot saved from it is unaffected by the theme
        return contextlib.nullcontext(fig)

    # ---- GUI side
    def focus_canvas(self):
        if self.view is not None:
            try:
                self.view.setFocus()
            except RuntimeError:
                pass

    def clear(self):
        """Remove the live view/button and release the figure."""
        for w in (self.view, self.capture_button):
            if w is not None:
                try:
                    w.setParent(None)
                    w.deleteLater()
                except RuntimeError:
                    pass
        if self.figure is not None:
            try:
                import matplotlib.pyplot as plt
                plt.close(self.figure)
            except Exception:
                pass
        self.canvas = self.view = self.figure = self.capture_button = None
