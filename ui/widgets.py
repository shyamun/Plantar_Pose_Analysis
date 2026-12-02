"""
ui/widgets.py

Reusable building blocks: cards, stat tiles, toggle switches, segmented
controls, an image view with pointer read-out, hover bubble, toasts,
spinner, empty states, loading overlay.
"""

from PySide6.QtCore import (
    QEasingCurve, QEvent, QObject, QPoint, QPropertyAnimation, QRect, QRectF, QSize, Qt, QTimer,
    QVariantAnimation, Signal,
)
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractButton, QAbstractScrollArea, QAbstractSlider, QAbstractSpinBox, QApplication, QComboBox, QScrollBar,
    QTabBar, QButtonGroup, QFrame, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout,
    QLabel, QProgressBar, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from ui import icons, theme


# ============================================================
# MOUSE WHEEL MUST NEVER CHANGE A VALUE
# ============================================================

class WheelGuard(QObject):
    """Scrolling the mouse wheel over a number box, drop-down, slider or tab bar must never change it.

    The wheel is passed on to the scroll area the widget sits in, so the page still scrolls - the
    value stays exactly as it was. attach(root) guards every such widget below `root` (and any that
    are created later, e.g. a combo box's pop-up is left alone: its list scrolls normally).
    """

    GUARDED = (QAbstractSpinBox, QComboBox, QAbstractSlider, QTabBar)

    def attach(self, root):
        for cls in self.GUARDED:
            for w in root.findChildren(cls):
                self.guard(w)
        return self

    def guard(self, widget):
        if isinstance(widget, QScrollBar):          # scroll bars themselves must keep working
            return
        widget.installEventFilter(self)
        # a combo box / spin box must not grab keyboard focus just because the wheel passed over it
        if widget.focusPolicy() == Qt.FocusPolicy.WheelFocus:
            widget.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel and isinstance(obj, self.GUARDED) and not isinstance(obj, QScrollBar):
            parent = obj.parentWidget()
            while parent is not None and not isinstance(parent, QAbstractScrollArea):
                parent = parent.parentWidget()
            if parent is not None:
                bar = parent.verticalScrollBar()
                dy = event.angleDelta().y()
                if dy and bar.maximum() > bar.minimum():
                    lines = QApplication.wheelScrollLines()
                    bar.setValue(bar.value() - int(round(dy / 120.0 * lines * bar.singleStep())))
            event.accept()
            return True                              # consumed: the value / current tab never changes
        return False


# ============================================================
# SMALL HELPERS
# ============================================================

def repolish(widget):
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)
    widget.update()


def label(text="", role=None, parent=None, wrap=False, selectable=False):
    lab = QLabel(text, parent)
    if role:
        lab.setProperty("role", role)
    if wrap:
        lab.setWordWrap(True)
    if selectable:
        lab.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return lab


def badge(text, kind="neutral"):
    lab = QLabel(text)
    lab.setProperty("badge", kind)
    lab.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    return lab


def set_badge(lab, text, kind):
    lab.setText(text)
    lab.setProperty("badge", kind)
    repolish(lab)


def button(text="", icon=None, variant=None, size=None, role="text", icon_size=16, tooltip=None,
           checkable=False, parent=None):
    btn = QPushButton(text, parent)
    if variant:
        btn.setProperty("variant", variant)
    if size:
        btn.setProperty("size", size)
    if icon:
        if role == "text":
            role = {"primary": "on-accent", "success": "success", "danger": "danger"}.get(variant, "text")
        icons.bind(btn, icon, role=role, size=icon_size)
    if tooltip:
        btn.setToolTip(tooltip)
    btn.setCheckable(checkable)
    btn.setCursor(Qt.CursorShape.PointingHandCursor)
    return btn


def divider(vertical=False):
    line = QFrame()
    line.setObjectName("VDivider" if vertical else "Divider")
    return line


class IconLabel(QLabel):
    """A QLabel showing an icon that follows the theme colours."""

    def __init__(self, name, role="muted", size=18, parent=None):
        super().__init__(parent)
        self._name, self._role, self._size = name, role, size
        self.setFixedSize(size, size)
        self._refresh()
        theme.manager().changed.connect(self._refresh)

    def set_icon(self, name, role=None):
        self._name = name
        if role:
            self._role = role
        self._refresh()

    def _refresh(self):
        self.setPixmap(icons.pixmap(self._name, icons._role_color(self._role), self._size))


# ============================================================
# CARD
# ============================================================

class Card(QFrame):
    """Rounded panel with an optional header (icon, title, subtitle, actions)."""

    def __init__(self, title=None, icon=None, subtitle=None, parent=None, padding=16, spacing=12,
                 flat=False):
        super().__init__(parent)
        self.setObjectName("CardFlat" if flat else "Card")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(padding, padding - 2 if title else padding, padding, padding)
        outer.setSpacing(spacing)

        self.header = None
        self.title_label = None
        self.subtitle_label = None
        self.actions = None
        if title is not None:
            self.header = QHBoxLayout()
            self.header.setSpacing(10)
            if icon:
                self.icon_label = IconLabel(icon, role="accent", size=18)
                self.header.addWidget(self.icon_label, 0, Qt.AlignmentFlag.AlignVCenter)
            texts = QVBoxLayout()
            texts.setSpacing(0)
            self.title_label = QLabel(title)
            self.title_label.setObjectName("CardTitle")
            texts.addWidget(self.title_label)
            if subtitle:
                self.subtitle_label = QLabel(subtitle)
                self.subtitle_label.setObjectName("CardSubtitle")
                texts.addWidget(self.subtitle_label)
            self.header.addLayout(texts, 1)
            self.actions = QHBoxLayout()
            self.actions.setSpacing(6)
            self.header.addLayout(self.actions)
            outer.addLayout(self.header)

        self.body = QVBoxLayout()
        self.body.setSpacing(spacing)
        self.body.setContentsMargins(0, 0, 0, 0)
        outer.addLayout(self.body, 1)

    def add(self, widget, stretch=0, alignment=None):
        if alignment is not None:
            self.body.addWidget(widget, stretch, alignment)
        else:
            self.body.addWidget(widget, stretch)
        return widget

    def add_layout(self, layout, stretch=0):
        self.body.addLayout(layout, stretch)
        return layout

    def set_title(self, text):
        if self.title_label is not None:
            self.title_label.setText(text)

    def set_subtitle(self, text):
        if self.subtitle_label is not None:
            self.subtitle_label.setText(text)


# ============================================================
# STAT TILE / KEY-VALUE TABLE
# ============================================================

class StatTile(QFrame):
    """Caption + big value (+ unit). stacked=True puts the unit / note on its own
    line under the value, so four tiles still fit side by side on a laptop screen."""

    def __init__(self, caption, unit="", icon=None, parent=None, stacked=False):
        super().__init__(parent)
        self.setObjectName("CardFlat")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 11, 14, 12)
        lay.setSpacing(3)
        top = QHBoxLayout()
        top.setSpacing(6)
        if icon:
            top.addWidget(IconLabel(icon, role="muted", size=14))
        self.caption = label(caption.upper(), "overline")
        top.addWidget(self.caption, 1)
        lay.addLayout(top)
        row = QHBoxLayout()
        row.setSpacing(5)
        self.value = label("–", "stat")
        self.unit = label(unit, "caption" if stacked else "statunit")
        row.addWidget(self.value, 0, Qt.AlignmentFlag.AlignBaseline)
        if not stacked:
            row.addWidget(self.unit, 0, Qt.AlignmentFlag.AlignBaseline)
        row.addStretch(1)
        lay.addLayout(row)
        if stacked:
            lay.addWidget(self.unit)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_value(self, text, unit=None):
        self.value.setText(text)
        if unit is not None:
            self.unit.setText(unit)

    def set_caption(self, text):
        self.caption.setText(text.upper())


class ElidedLabel(QLabel):
    """A label that shortens its text with '…' when space is tight instead of being
    cut off (full text in the tooltip unless one is set)."""

    def __init__(self, text="", role=None, mode=Qt.TextElideMode.ElideMiddle, parent=None):
        super().__init__(parent)
        if role:
            self.setProperty("role", role)
        self._full = ""
        self._mode = mode
        self.setText(text)

    def setText(self, text):
        self._full = text or ""
        self.updateGeometry()
        self._elide()

    def full_text(self):
        return self._full

    def sizeHint(self):
        hint = super().sizeHint()
        return QSize(self.fontMetrics().horizontalAdvance(self._full) + 2, hint.height())

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        return QSize(min(60, self.sizeHint().width()), hint.height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._elide()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() in (e.Type.FontChange, e.Type.StyleChange):
            self._elide()

    def _elide(self):
        shown = self.fontMetrics().elidedText(self._full, self._mode, max(0, self.width()))
        if shown != super().text():
            super().setText(shown)


class LegendStrip(QWidget):
    """A one-line legend painted by Qt (no matplotlib redraw cost, never covers data).
    items: [(kind, colour, text)] with kind "dot", "patch", "line" or "cross"."""

    GLYPH = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items = []
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        theme.manager().changed.connect(self.update)

    def set_items(self, items):
        self.items = list(items)
        self.updateGeometry()
        self.update()

    def _content_width(self):
        fm = self.fontMetrics()
        return sum(self.GLYPH + 6 + fm.horizontalAdvance(t) for _k, _c, t in self.items) + 18 * max(0, len(self.items) - 1)

    def sizeHint(self):
        return QSize(self._content_width(), max(20, self.fontMetrics().height() + 6))

    def minimumSizeHint(self):
        return QSize(0, self.sizeHint().height())

    def paintEvent(self, e):
        if not self.items:
            return
        t = theme.manager().t
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        fm = self.fontMetrics()
        x = max(0.0, (self.width() - self._content_width()) / 2.0)
        cy = self.height() / 2.0
        g = self.GLYPH
        for kind, colour, text in self.items:
            c = QColor(colour)
            if kind == "dot":
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(c)
                p.drawEllipse(QRectF(x + g / 2 - 4, cy - 4, 8, 8))
            elif kind == "patch":
                fill = QColor(c)
                fill.setAlphaF(0.25)
                p.setPen(QPen(c, 1.2))
                p.setBrush(fill)
                p.drawRoundedRect(QRectF(x, cy - 5, g, 10), 2, 2)
            elif kind == "line":
                p.setPen(QPen(c, 2.0))
                p.drawLine(QPoint(int(x), int(cy)), QPoint(int(x + g), int(cy)))
            else:   # cross
                p.setPen(QPen(c, 2.0))
                p.drawLine(QPoint(int(x + 2), int(cy - 4)), QPoint(int(x + g - 2), int(cy + 4)))
                p.drawLine(QPoint(int(x + 2), int(cy + 4)), QPoint(int(x + g - 2), int(cy - 4)))
            x += g + 6
            p.setPen(QColor(t.text2))
            p.drawText(QRectF(x, 0, fm.horizontalAdvance(text) + 2, self.height()),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, text)
            x += fm.horizontalAdvance(text) + 18
        p.end()


class KeyValueTable(QWidget):
    """Two-column (or n-pair) table of labels and values with hairline rows."""

    def __init__(self, pairs_per_row=1, parent=None, compact=False):
        super().__init__(parent)
        self.pairs_per_row = pairs_per_row
        self.compact = compact
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(14)
        self.grid.setVerticalSpacing(2 if compact else 4)
        self.values = {}
        self._widgets = []

    def set_rows(self, rows):
        """rows: [(key, label, value_text)]"""
        for w in self._widgets:
            w.setParent(None)
            w.deleteLater()
        self._widgets = []
        self.values = {}
        for index, (key, text, value) in enumerate(rows):
            r, pair = divmod(index, self.pairs_per_row)
            k = label(text, "kv-key")
            v = label(value, "kv-value")
            v.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            if self.compact:
                f = k.font()
                f.setPointSizeF(f.pointSizeF() - 0.5)
                k.setFont(f)
                v.setFont(f)
            self.grid.addWidget(k, r, pair * 2)
            self.grid.addWidget(v, r, pair * 2 + 1)
            self.values[key] = v
            self._widgets += [k, v]
        for c in range(self.pairs_per_row * 2):
            self.grid.setColumnStretch(c, 3 if c % 2 == 0 else 2)

    def set_value(self, key, text):
        if key in self.values:
            self.values[key].setText(text)


# ============================================================
# TOGGLE SWITCH
# ============================================================

class ToggleSwitch(QAbstractButton):
    """Animated on/off switch with a text label (a nicer checkbox)."""

    TRACK_W, TRACK_H = 34, 19

    def __init__(self, text="", checked=False, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setText(text)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pos = 1.0 if checked else 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setDuration(140)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)
        self.toggled.connect(self._start_anim)
        theme.manager().changed.connect(self.update)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def _on_anim(self, value):
        self._pos = float(value)
        self.update()

    def _start_anim(self, checked):
        self._anim.stop()
        self._anim.setStartValue(self._pos)
        self._anim.setEndValue(1.0 if checked else 0.0)
        self._anim.start()

    def setChecked(self, checked):   # noqa: N802 - Qt API
        super().setChecked(checked)
        self._pos = 1.0 if checked else 0.0
        self.update()

    def sizeHint(self):
        fm = self.fontMetrics()
        text_w = fm.horizontalAdvance(self.text()) + 10 if self.text() else 0
        return QSize(self.TRACK_W + text_w + 2, max(self.TRACK_H + 4, fm.height() + 4))

    def hitButton(self, pos):
        return self.rect().contains(pos)

    def paintEvent(self, event):
        m = theme.manager()
        t = m.t
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        y = (self.height() - self.TRACK_H) / 2
        track = QRectF(1, y, self.TRACK_W, self.TRACK_H)
        off = QColor(t.track if t.dark else t.border2)
        on = QColor(m.accent)
        if not self.isEnabled():
            on.setAlphaF(0.4)
            off.setAlphaF(0.5)
        color = QColor(
            int(off.red() + (on.red() - off.red()) * self._pos),
            int(off.green() + (on.green() - off.green()) * self._pos),
            int(off.blue() + (on.blue() - off.blue()) * self._pos),
            int(off.alpha() + (on.alpha() - off.alpha()) * self._pos),
        )
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(color)
        p.drawRoundedRect(track, self.TRACK_H / 2, self.TRACK_H / 2)
        knob_d = self.TRACK_H - 5
        x = track.left() + 2.5 + (self.TRACK_W - knob_d - 5) * self._pos
        p.setBrush(QColor("#ffffff"))
        p.drawEllipse(QRectF(x, y + 2.5, knob_d, knob_d))
        if self.text():
            p.setPen(QColor(t.text if self.isEnabled() else t.muted))
            r = QRect(int(self.TRACK_W + 10), 0, self.width() - self.TRACK_W - 10, self.height())
            p.drawText(r, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.text())
        p.end()


# ============================================================
# SEGMENTED CONTROL
# ============================================================

class SegmentedControl(QFrame):
    changed = Signal(str)

    def __init__(self, options, value=None, parent=None):
        """options: [(key, text)] or [(key, text, icon)]"""
        super().__init__(parent)
        self.setObjectName("SegmentBar")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons = {}
        for opt in options:
            key, text = opt[0], opt[1]
            b = QPushButton(text)
            b.setObjectName("Segment")
            b.setCheckable(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            if len(opt) > 2 and opt[2]:
                icons.bind(b, opt[2], role="secondary", size=15)
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[key] = b
            b.clicked.connect(lambda _=False, k=key: self.changed.emit(k))
        self.set_value(value if value is not None else options[0][0], emit=False)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

    def value(self):
        for key, b in self.buttons.items():
            if b.isChecked():
                return key
        return None

    def set_value(self, key, emit=False):
        if key in self.buttons:
            self.buttons[key].setChecked(True)
            if emit:
                self.changed.emit(key)


# ============================================================
# IMAGE VIEW (fit, rounded, pointer read-out)
# ============================================================

class ImageView(QWidget):
    """Shows an image scaled to fit (aspect kept); reports the pointer position."""

    hovered = Signal(float, float, QPoint)   # fx, fy in [0,1) of the image, global position
    left = Signal()

    def __init__(self, parent=None, radius=10, placeholder="", square=False):
        super().__init__(parent)
        self._pixmap = None
        self._scaled = None
        self._scaled_for = None
        self._target = QRectF()
        self._radius = radius
        self._placeholder = placeholder
        self._square = square
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(80, 80)
        theme.manager().changed.connect(self.update)

    def has_image(self):
        return self._pixmap is not None

    def set_image(self, image):
        """QImage, QPixmap, or None."""
        if image is None:
            self._pixmap = None
        elif isinstance(image, QPixmap):
            self._pixmap = image
        else:
            self._pixmap = QPixmap.fromImage(image)
        self._scaled = None
        self._scaled_for = None
        self.update()

    def set_placeholder(self, text):
        self._placeholder = text
        if self._pixmap is None:
            self.update()

    def image_rect(self):
        return QRectF(self._target)

    def _compute_target(self):
        if self._pixmap is None:
            return QRectF()
        w, h = self.width(), self.height()
        pw, ph = self._pixmap.width(), self._pixmap.height()
        dpr = self._pixmap.devicePixelRatio() or 1.0
        pw, ph = pw / dpr, ph / dpr
        if pw <= 0 or ph <= 0:
            return QRectF()
        scale = min(w / pw, h / ph)
        tw, th = pw * scale, ph * scale
        return QRectF((w - tw) / 2.0, (h - th) / 2.0, tw, th)

    def resizeEvent(self, event):
        self._scaled = None
        super().resizeEvent(event)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        t = theme.manager().t
        if self._pixmap is None:
            if self._placeholder:
                p.setPen(QColor(t.muted))
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self._placeholder)
            p.end()
            return

        self._target = self._compute_target()
        target = self._target
        dpr = self.devicePixelRatioF()
        size = QSize(max(1, int(target.width() * dpr)), max(1, int(target.height() * dpr)))
        if self._scaled is None or self._scaled_for != size:
            self._scaled = self._pixmap.scaled(size, Qt.AspectRatioMode.IgnoreAspectRatio,
                                               Qt.TransformationMode.SmoothTransformation)
            self._scaled.setDevicePixelRatio(dpr)
            self._scaled_for = size

        if self._radius:
            path = QPainterPath()
            path.addRoundedRect(target, self._radius, self._radius)
            p.setClipPath(path)
        p.drawPixmap(target.topLeft(), self._scaled)
        p.end()

    def mouseMoveEvent(self, event):
        if self._pixmap is None or self._target.isEmpty():
            return
        pos = event.position()
        fx = (pos.x() - self._target.left()) / self._target.width()
        fy = (pos.y() - self._target.top()) / self._target.height()
        if 0 <= fx < 1 and 0 <= fy < 1:
            self.hovered.emit(fx, fy, event.globalPosition().toPoint())
        else:
            self.left.emit()

    def leaveEvent(self, event):
        self.left.emit()
        super().leaveEvent(event)

    def hideEvent(self, event):
        self.left.emit()
        super().hideEvent(event)


def qimage_from_bgr(array):
    """numpy BGR/gray uint8 array -> QImage (deep copy, safe to hand between threads)."""
    import numpy as np
    if array is None:
        return None
    if array.ndim == 2:
        h, w = array.shape
        arr = np.ascontiguousarray(array)
        return QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_Grayscale8).copy()
    h, w = array.shape[:2]
    arr = np.ascontiguousarray(array[:, :, :3])
    return QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_BGR888).copy()


def load_qimage(path, max_side=None):
    """Decode an image file on ANY thread (QImage, not QPixmap). None if unreadable."""
    import os
    if not path or not os.path.isfile(path):
        return None
    image = QImage(path)
    if image.isNull():
        try:
            import cv2
            import numpy as np
            data = np.fromfile(path, dtype=np.uint8)
            arr = cv2.imdecode(data, cv2.IMREAD_COLOR)
            image = qimage_from_bgr(arr)
        except Exception:
            return None
    if image is None or image.isNull():
        return None
    if max_side and max(image.width(), image.height()) > max_side:
        image = image.scaled(max_side, max_side, Qt.AspectRatioMode.KeepAspectRatio,
                             Qt.TransformationMode.SmoothTransformation)
    return image


# ============================================================
# HOVER BUBBLE (child widget - no flicker, no extra OS window)
# ============================================================

class HoverTip(QLabel):
    def __init__(self, window):
        super().__init__(window)
        self.setObjectName("HoverTip")
        self.setTextFormat(Qt.TextFormat.RichText)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    def show_text(self, global_pos, html):
        self.setText(html)
        self.adjustSize()
        win = self.parentWidget()
        pos = win.mapFromGlobal(global_pos) + QPoint(16, 14)
        if pos.x() + self.width() > win.width() - 6:
            pos.setX(pos.x() - self.width() - 28)
        if pos.y() + self.height() > win.height() - 6:
            pos.setY(pos.y() - self.height() - 24)
        self.move(pos)
        self.raise_()
        self.show()


_tips = {}


def hide_hover_tips():
    for tip in list(_tips.values()):
        try:
            tip.hide()
        except RuntimeError:
            pass


def hover_tip(widget):
    """The shared HoverTip of the widget's top-level window."""
    win = widget.window()
    tip = _tips.get(id(win))
    try:
        if tip is not None:
            tip.objectName()
    except RuntimeError:
        tip = None
    if tip is None:
        tip = HoverTip(win)
        _tips[id(win)] = tip
    return tip


# ============================================================
# SPINNER / OVERLAY / EMPTY STATE
# ============================================================

class Spinner(QWidget):
    def __init__(self, size=28, parent=None, width=3.0):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._angle = 0
        self._width = width
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._tick)

    def _tick(self):
        self._angle = (self._angle + 7) % 360
        self.update()

    def showEvent(self, e):
        self._timer.start()
        super().showEvent(e)

    def hideEvent(self, e):
        self._timer.stop()
        super().hideEvent(e)

    def paintEvent(self, e):
        m = theme.manager()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self._width, self._width, self.width() - 2 * self._width, self.height() - 2 * self._width)
        track = QColor(m.t.track)
        pen = QPen(track, self._width)
        p.setPen(pen)
        p.drawEllipse(r)
        pen = QPen(QColor(m.accent), self._width)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawArc(r, int(-self._angle * 16), int(100 * 16))
        p.end()


class EmptyState(QWidget):
    def __init__(self, icon="info", title="", text="", button_text=None, on_click=None, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(8)
        self.icon = IconLabel(icon, role="muted", size=44)
        lay.addWidget(self.icon, 0, Qt.AlignmentFlag.AlignHCenter)
        lay.addSpacing(6)
        self.title = label(title, "h3")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.title)
        self.text = label(text, "muted", wrap=True)
        self.text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.text.setMaximumWidth(520)
        lay.addWidget(self.text, 0, Qt.AlignmentFlag.AlignHCenter)
        self.button = None
        if button_text:
            lay.addSpacing(8)
            self.button = button(button_text, variant="primary")
            if on_click:
                self.button.clicked.connect(on_click)
            lay.addWidget(self.button, 0, Qt.AlignmentFlag.AlignHCenter)

    def set(self, title=None, text=None, icon=None):
        if title is not None:
            self.title.setText(title)
        if text is not None:
            self.text.setText(text)
        if icon is not None:
            self.icon.set_icon(icon)


class LoadingPanel(QWidget):
    """Centered spinner + message (+ optional determinate progress)."""

    def __init__(self, text="Loading…", parent=None, with_progress=False):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(10)
        self.spinner = Spinner(34)
        lay.addWidget(self.spinner, 0, Qt.AlignmentFlag.AlignHCenter)
        self.title = label(text, "h3")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.title)
        self.detail = label("", "muted")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.detail)
        self.progress = None
        if with_progress:
            self.progress = QProgressBar()
            self.progress.setFixedWidth(340)
            self.progress.setTextVisible(False)
            lay.addWidget(self.progress, 0, Qt.AlignmentFlag.AlignHCenter)
            self.count = label("", "caption")
            self.count.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lay.addWidget(self.count)

    def set_progress(self, done, total, text=None):
        if self.progress is not None:
            self.progress.setMaximum(max(total, 1))
            self.progress.setValue(done)
            self.count.setText(text or f"{done} / {total}")


# ============================================================
# TOASTS
# ============================================================

class Toast(QFrame):
    closed = Signal()

    def __init__(self, window, text, kind="success", actions=None, duration=4500, detail=None):
        super().__init__(window)
        self.setObjectName("Toast")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(14, 11, 10, 11)
        lay.setSpacing(10)
        icon_name, color = {
            "success": ("check-circle", theme.SUCCESS),
            "error": ("alert", theme.DANGER),
            "warning": ("alert", theme.WARNING),
            "info": ("info", theme.manager().accent),
        }.get(kind, ("info", theme.manager().accent))
        ic = QLabel()
        ic.setPixmap(icons.pixmap(icon_name, color, 20))
        lay.addWidget(ic, 0, Qt.AlignmentFlag.AlignTop)
        texts = QVBoxLayout()
        texts.setSpacing(2)
        t = QLabel(text)
        t.setWordWrap(True)
        f = t.font()
        f.setWeight(QFont.Weight.DemiBold)
        t.setFont(f)
        texts.addWidget(t)
        if detail:
            d = QLabel(detail)
            d.setWordWrap(True)
            d.setStyleSheet("color: rgba(238,242,248,0.7); font-size: 8.5pt;")
            texts.addWidget(d)
        lay.addLayout(texts, 1)
        for text_, cb in (actions or []):
            b = QPushButton(text_)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda _=False, c=cb: (c(), self.dismiss()))
            lay.addWidget(b, 0, Qt.AlignmentFlag.AlignVCenter)
        close = QPushButton()
        close.setFlat(True)
        close.setFixedSize(24, 24)
        close.setIcon(icons.get("x", "#c8d0dc", 14))
        close.setStyleSheet("QPushButton { background: transparent; border: none; } QPushButton:hover { background: rgba(255,255,255,0.1); border-radius: 6px; }")
        close.clicked.connect(self.dismiss)
        lay.addWidget(close, 0, Qt.AlignmentFlag.AlignTop)
        self.setMaximumWidth(460)
        self.setMinimumWidth(300)

        self._effect = QGraphicsOpacityEffect(self)
        self._effect.setOpacity(0.0)
        self.setGraphicsEffect(self._effect)
        self._fade = QPropertyAnimation(self._effect, b"opacity", self)
        self._fade.setDuration(180)
        self._dismissing = False
        if duration:
            QTimer.singleShot(duration, self.dismiss)

    def appear(self):
        self.adjustSize()
        self.show()
        self.raise_()
        self._fade.stop()
        self._fade.setStartValue(0.0)
        self._fade.setEndValue(1.0)
        self._fade.start()

    def dismiss(self):
        if self._dismissing:
            return
        self._dismissing = True
        self._fade.stop()
        self._fade.setStartValue(self._effect.opacity())
        self._fade.setEndValue(0.0)
        self._fade.finished.connect(self._finish)
        self._fade.start()

    def _finish(self):
        self.hide()
        self.closed.emit()
        self.deleteLater()


class ToastHost:
    """Stacks toasts in the bottom-right corner of a window."""

    def __init__(self, window, bottom_margin=48):
        self.window = window
        self.bottom_margin = bottom_margin
        self.toasts = []

    def show(self, text, kind="success", actions=None, duration=4500, detail=None):
        toast = Toast(self.window, text, kind, actions, duration, detail)
        toast.closed.connect(lambda t=toast: self._remove(t))
        self.toasts.append(toast)
        toast.appear()
        self.relayout()
        return toast

    def _remove(self, toast):
        if toast in self.toasts:
            self.toasts.remove(toast)
        self.relayout()

    def relayout(self):
        y = self.window.height() - self.bottom_margin
        for toast in reversed(self.toasts):
            try:
                toast.adjustSize()
                y -= toast.height() + 10
                toast.move(self.window.width() - toast.width() - 22, y)
            except RuntimeError:
                continue


# ============================================================
# TOOLBAR THAT WRAPS WHEN NARROW (like the old plot_tools.make_toolbar)
# ============================================================

class WrapToolbar(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.left = QWidget()
        self.right = QWidget()
        self.left_layout = QHBoxLayout(self.left)
        self.right_layout = QHBoxLayout(self.right)
        for lay in (self.left_layout, self.right_layout):
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(14)
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(10)
        self.grid.setVerticalSpacing(8)
        self._wrapped = None
        self._place(False)

    def _place(self, wrap):
        if wrap == self._wrapped:
            return
        self._wrapped = wrap
        self.grid.removeWidget(self.left)
        self.grid.removeWidget(self.right)
        self.grid.addWidget(self.left, 0, 0, Qt.AlignmentFlag.AlignLeft)
        if wrap:
            self.grid.addWidget(self.right, 1, 0, Qt.AlignmentFlag.AlignLeft)
            self.grid.setColumnStretch(1, 0)
        else:
            self.grid.addWidget(self.right, 0, 1, Qt.AlignmentFlag.AlignRight)
        self.grid.setColumnStretch(0, 1)

    def resizeEvent(self, event):
        needed = self.left.sizeHint().width() + self.right.sizeHint().width() + 24
        self._place(self.width() < needed)
        super().resizeEvent(event)
