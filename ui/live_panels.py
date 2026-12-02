"""
ui/live_panels.py - what the Live View shows besides a running test (Plantar Pose Analysis).

    MatPreview     the pressure mat while NO test is running: the same picture a test shows (jet colours,
                   gaussian, ADC threshold, colour bar - core/render.py), a "not recording" chip, or
                   "Pressure mat not connected" with the reason. Can carry the 3-2-1 countdown on top.
    CameraView     one camera panel: the live picture, a REC mark while a test records it, or
                   "Camera not connected".
    CameraColumn   the front panel above the side panel.
    IdlePanel      the idle page of the Live View: the old "Ready when you are" text when mat live data is
                   switched off (or a message has to be shown), the MatPreview when it is on.

Nothing here opens a device: the widgets only show what core/mat_hub.py and core/camera.py report.
"""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QStackedLayout, QVBoxLayout, QWidget

from core import render as RND
from ui import theme
from ui.live_view import _fmt_tick, _lut, _ticks
from ui.widgets import EmptyState

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

READY_TITLE = "Ready when you are"
MAT_TITLE = "Plantar Pressure Distribution (Live)"
BAR_LABEL = "Pressure Intensity (ADC Value)"


def _font(widget, size, bold=False):
    f = QFont(theme.UI_FONT_FAMILY or widget.font().family())
    f.setPointSizeF(size)
    if bold:
        f.setWeight(QFont.Weight.DemiBold)
    return f


def _chip(p, widget, center, text, size=9.5, fill=QColor(0, 0, 0, 178), fg=QColor("#ffffff"), dot=None):
    """Rounded label centred on `center` (QPointF), with an optional coloured dot in front. Returns its box."""
    p.setFont(_font(widget, size, bold=True))
    fm = p.fontMetrics()
    lead = 14 if dot is not None else 0
    w, h = fm.horizontalAdvance(text) + 26 + lead, fm.height() + 12
    box = QRectF(center.x() - w / 2.0, center.y() - h / 2.0, w, h)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(fill)
    p.drawRoundedRect(box, 8, 8)
    if dot is not None:
        p.setBrush(dot)
        p.drawEllipse(QPointF(box.left() + 15, box.center().y()), 4.5, 4.5)
    p.setPen(fg)
    p.drawText(QRectF(box.left() + 13 + lead, box.top(), w - 26 - lead, h), Qt.AlignmentFlag.AlignCenter, text)
    return box


def _message(p, widget, area, title, detail, pal, symbol="!"):
    """Centred 'not connected' style message inside area."""
    fg, muted = QColor(pal["fg"]), QColor(pal["muted"])
    cy = area.center().y()
    ring = QRectF(area.center().x() - 22, cy - 62, 44, 44)
    p.setPen(QPen(muted, 2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawEllipse(ring)
    p.setFont(_font(widget, 15, bold=True))
    p.drawText(ring, Qt.AlignmentFlag.AlignCenter, symbol)
    p.setPen(fg)
    p.setFont(_font(widget, 12.5, bold=True))
    p.drawText(QRectF(area.left() + 12, cy - 8, area.width() - 24, 26), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, title)
    if detail:
        p.setPen(muted)
        p.setFont(_font(widget, 9.5))
        width = min(area.width() - 32, 460)
        p.drawText(QRectF(area.center().x() - width / 2.0, cy + 22, width, 70),
                   int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop) | int(Qt.TextFlag.TextWordWrap), detail)


# =====================================================================================================
# Mat
# =====================================================================================================
class MatPreview(QWidget):
    """The live mat while no test is running."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._snap = {"state": "off", "matrix": None, "text": "", "detail": "", "fps": 0.0}
        self._countdown = None              # (text, caption) drawn over the picture
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 320)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        theme.manager().changed.connect(self.update)

    def set_snapshot(self, snap):
        self._snap = snap or self._snap
        self.update()

    def state(self):
        return self._snap.get("state", "off")

    def set_countdown(self, text=None, caption=""):
        self._countdown = None if text is None else (str(text), caption or "")
        self.update()

    def paintEvent(self, event):
        from matplotlib import cm
        pal = theme.manager().plot_palette()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(pal["bg"]))
        fg, muted = QColor(pal["fg"]), QColor(pal["muted"])
        w, h = self.width(), self.height()
        snap = self._snap
        state = snap.get("state", "off")
        matrix = snap.get("matrix")
        title_h = 34
        bar_w, bar_gap, label_w = 16, 12, 64
        reserve = bar_w + bar_gap + label_w
        rows, cols = (matrix.shape[:2] if matrix is not None and getattr(matrix, "ndim", 0) == 2 else (16, 16))
        avail_w, avail_h = max(80.0, w - 32.0 - reserve), max(80.0, h - title_h - 24.0)
        scale = min(avail_w / cols, avail_h / rows)
        tw, th = cols * scale, rows * scale
        x0 = (w - (tw + reserve)) / 2.0
        y0 = title_h + max(0.0, (h - title_h - 16 - th) / 2.0)
        target = QRectF(x0, y0, tw, th)

        p.setFont(_font(self, 11, bold=True))
        p.setPen(fg)
        p.drawText(QRectF(0, y0 - title_h, w, title_h - 6), Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignBottom, MAT_TITLE)

        clip = QPainterPath()
        clip.addRoundedRect(target, 6, 6)
        live = state in ("live", "demo") and matrix is not None
        vmin, vmax = 0.0, float(RND.DEFAULT_VMAX)
        lut = _lut(cm.jet)
        if live:
            smoothed = RND.smoothed_matrix(np.asarray(matrix, dtype=np.float64))
            vmax = float(RND.display_vmax(smoothed))
            norm = (smoothed / (vmax if vmax > 0 else 1.0)).astype(np.float32)
            dpr = self.devicePixelRatioF() or 1.0
            pw = int(min(max(tw * dpr, 16), 1400))
            ph = int(min(max(th * dpr, 16), 1400))
            if cv2 is not None:
                up = cv2.resize(norm, (pw, ph), interpolation=cv2.INTER_CUBIC)
            else:  # pragma: no cover
                up = np.kron(norm, np.ones((max(1, ph // rows), max(1, pw // cols)), dtype=np.float32))
            rgb = np.ascontiguousarray(lut[np.clip((up * 256.0).astype(np.int32), 0, 255)][::-1])   # origin = lower
            qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888)
            p.save()
            p.setClipPath(clip)
            p.drawImage(target, qimg)
            p.restore()
            chip = "DEMO MAT - not recording" if state == "demo" else "LIVE - not recording"
            if self._countdown is None:
                _chip(p, self, QPointF(target.center().x(), target.top() + 0.07 * target.height()), chip, 10.5)
            if state == "live":
                p.setPen(muted)
                p.setFont(_font(self, 8.5))
                fps = snap.get("fps") or 0.0
                note = "%s%s" % (snap.get("text") or "", (" · %.0f frames/s" % fps) if fps >= 1 else "")
                p.drawText(QRectF(target.left(), target.bottom() + 3, target.width(), 16),
                           Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, note)
        else:
            p.save()
            p.setClipPath(clip)
            p.fillRect(target, QColor(theme.mix(pal["bg"], pal["fg"], 0.06)))
            p.restore()
            p.setPen(QPen(QColor(theme.mix(pal["bg"], pal["fg"], 0.18)), 1))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(target, 6, 6)
            if self._countdown is None:
                if state == "connecting":
                    _message(p, self, target, snap.get("text") or "Connecting to the pressure mat",
                             snap.get("detail") or "", pal, symbol="...")
                else:
                    _message(p, self, target, snap.get("text") or "Pressure mat not connected",
                             snap.get("detail") or "", pal)

        # colour bar (as in a test's live view)
        bx = target.right() + bar_gap
        bar = QRectF(bx, target.top(), bar_w, target.height())
        grad = np.ascontiguousarray(np.repeat(lut[::-1][:, None, :], 2, axis=1))
        gimg = QImage(grad.data, 2, 256, grad.strides[0], QImage.Format.Format_RGB888)
        p.setOpacity(1.0 if live else 0.35)
        p.drawImage(bar, gimg)
        p.setPen(muted)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRect(bar)
        p.setFont(_font(self, 8.5))
        p.setPen(fg)
        span = (vmax - vmin) if vmax > vmin else 1.0
        for v in _ticks(vmin, vmax):
            y = bar.bottom() - (v - vmin) / span * bar.height()
            p.drawLine(int(bar.right()), int(y), int(bar.right() + 4), int(y))
            p.drawText(QRectF(bar.right() + 7, y - 9, 44, 18), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, _fmt_tick(v))
        p.save()
        p.translate(bar.right() + label_w - 2, bar.center().y())
        p.rotate(-90)
        p.setPen(muted)
        p.drawText(QRectF(-bar.height() / 2, -16, bar.height(), 18), Qt.AlignmentFlag.AlignCenter, BAR_LABEL)
        p.restore()
        p.setOpacity(1.0)

        if self._countdown is not None:
            text, caption = self._countdown
            box = QRectF(target.center().x() - 120, target.center().y() - 96, 240, 192)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(box, 18, 18)
            p.setPen(QColor("#ffffff"))
            p.setFont(_font(self, 62, bold=True))
            p.drawText(QRectF(box.left(), box.top() + 10, box.width(), 118), Qt.AlignmentFlag.AlignCenter, text)
            p.setFont(_font(self, 10.5))
            p.setPen(QColor(255, 255, 255, 215))
            p.drawText(QRectF(box.left() + 10, box.top() + 128, box.width() - 20, 50),
                       int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop) | int(Qt.TextFlag.TextWordWrap), caption)
        p.end()


# =====================================================================================================
# Cameras
# =====================================================================================================
class CameraView(QWidget):
    """One camera panel."""

    def __init__(self, view, title, parent=None):
        super().__init__(parent)
        self.view = view
        self.title = title
        self._snap = {"state": "unused", "frame": None, "number": 0, "fps": 0.0, "label": "", "error": "", "size": None}
        self._image = None
        self._image_key = None
        self._recording = False
        self._note = ""
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(200, 130)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)
        theme.manager().changed.connect(self.update)

    def set_snapshot(self, snap, recording=False, note=""):
        changed = (snap.get("number") != self._snap.get("number") or snap.get("state") != self._snap.get("state")
                   or recording != self._recording or note != self._note)
        self._snap, self._recording, self._note = snap, bool(recording), note or ""
        if changed:
            self.update()

    def state(self):
        return self._snap.get("state", "unused")

    def _picture(self, frame, number, target):
        """QImage of the frame, already about the size it is drawn at (made once per camera picture)."""
        dpr = self.devicePixelRatioF() or 1.0
        fh, fw = frame.shape[:2]
        scale = min(target.width() * dpr / fw, target.height() * dpr / fh, 1.0)
        size = (max(2, int(fw * scale)), max(2, int(fh * scale)))
        key = (number, size)
        if key != self._image_key:
            small = frame if scale >= 1.0 or cv2 is None else cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            rgb = np.ascontiguousarray(small[:, :, ::-1])
            self._image = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
            self._image_key = key
        return self._image

    def paintEvent(self, event):
        pal = theme.manager().plot_palette()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(pal["bg"]))
        area = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        clip = QPainterPath()
        clip.addRoundedRect(area, 8, 8)
        snap = self._snap
        state, frame = snap.get("state"), snap.get("frame")
        p.save()
        p.setClipPath(clip)
        if state == "live" and frame is not None:
            p.fillRect(area, QColor("#0b0d10"))
            fh, fw = frame.shape[:2]
            scale = min(area.width() / fw, area.height() / fh)
            tw, th = fw * scale, fh * scale
            target = QRectF(area.center().x() - tw / 2.0, area.center().y() - th / 2.0, tw, th)
            p.drawImage(target, self._picture(frame, snap.get("number"), target))
        else:
            p.fillRect(area, QColor(theme.mix(pal["bg"], pal["fg"], 0.06)))
        p.restore()
        p.setPen(QPen(QColor(theme.mix(pal["bg"], pal["fg"], 0.18)), 1))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(area, 8, 8)

        if not (state == "live" and frame is not None):
            if state == "unused":
                _message(p, self, area, "%s not used" % self.title, "Choose a camera for this view in Settings.", pal, symbol="-")
            elif state in ("connecting", "off"):
                _message(p, self, area, "Connecting to the camera", snap.get("label") or "", pal, symbol="...")
            else:
                _message(p, self, area, "Camera not connected", snap.get("error") or snap.get("label") or "", pal)

        # title (top left), REC (top right), source (bottom left)
        p.setFont(_font(self, 9, bold=True))
        fm = p.fontMetrics()
        tw = fm.horizontalAdvance(self.title) + 20
        box = QRectF(area.left() + 8, area.top() + 8, tw, fm.height() + 8)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(box, 6, 6)
        p.setPen(QColor("#ffffff"))
        p.drawText(box, Qt.AlignmentFlag.AlignCenter, self.title)
        if self._recording and state == "live":
            _chip(p, self, QPointF(area.right() - 40, area.top() + 8 + box.height() / 2.0), "REC", 9,
                  fill=QColor(0, 0, 0, 165), dot=QColor(theme.DANGER))
        if state == "live" and frame is not None:
            size = snap.get("size") or (frame.shape[1], frame.shape[0])
            fps = snap.get("fps") or 0.0
            note = "%s · %d×%d%s" % (snap.get("label") or "", size[0], size[1], (" · %.0f fps" % fps) if fps >= 1 else "")
            if self._note:
                note += " · " + self._note
            p.setFont(_font(self, 8))
            fm = p.fontMetrics()
            nb = QRectF(area.left() + 8, area.bottom() - fm.height() - 14, min(fm.horizontalAdvance(note) + 16, area.width() - 16), fm.height() + 6)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 140))
            p.drawRoundedRect(nb, 5, 5)
            p.setPen(QColor(255, 255, 255, 225))
            p.drawText(nb.adjusted(8, 0, -6, 0), Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                       fm.elidedText(note, Qt.TextElideMode.ElideRight, int(nb.width() - 14)))
        p.end()


class CameraColumn(QWidget):
    """Front camera above side camera."""

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.front = CameraView("front", "Front camera")
        self.side = CameraView("side", "Side camera")
        lay.addWidget(self.front, 1)
        lay.addWidget(self.side, 1)
        self.setMinimumWidth(240)

    def refresh(self, hub, recording=False):
        """Show the newest pictures of the hub's cameras (call it from a GUI timer)."""
        shared = hub.shared()
        for panel in (self.front, self.side):
            snap = hub.snapshot(panel.view)
            panel.set_snapshot(snap, recording=recording and snap["state"] == "live",
                               note="also the %s view" % ("side" if panel.view == "front" else "front") if shared else "")

    def states(self):
        return self.front.state(), self.side.state()


# =====================================================================================================
# Idle page of the Live View
# =====================================================================================================
class IdlePanel(QWidget):
    """EmptyState ("Ready when you are" / a message) or the live MatPreview.

    set(title=, text=, icon=) is the EmptyState call the collection page already makes; the live mat is
    shown instead whenever live data is on and the message is the ordinary "ready" one.
    """

    def __init__(self, icon="footprint", title=READY_TITLE, text="", parent=None):
        super().__init__(parent)
        self._lay = QStackedLayout(self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self.empty = EmptyState(icon, title, text)
        self.preview = MatPreview()
        self._lay.addWidget(self.empty)
        self._lay.addWidget(self.preview)
        self._live = False
        self._ready = title == READY_TITLE
        self._counting = False
        self._apply()

    # -- EmptyState API
    def set(self, title=None, text=None, icon=None):
        self.empty.set(title=title, text=text, icon=icon)
        if title is not None:
            self._ready = title == READY_TITLE
        self._apply()

    # -- live mat
    def set_live(self, on):
        self._live = bool(on)
        self._apply()

    def live_shown(self):
        """True when the mat preview (not the text) is what the user sees on this page."""
        return self._lay.currentWidget() is self.preview

    def show_snapshot(self, snap):
        self.preview.set_snapshot(snap)

    def countdown(self, text=None, caption=""):
        """Draw the countdown over the live mat (None = remove it). False when the live mat is not shown."""
        self._counting = text is not None and self._live
        self._apply()
        self.preview.set_countdown(text if self._counting else None, caption)
        return self._counting

    def _apply(self):
        show_live = self._live and (self._ready or self._counting)
        self._lay.setCurrentWidget(self.preview if show_live else self.empty)
