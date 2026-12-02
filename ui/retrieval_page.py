"""
ui/retrieval_page.py

Data Retrieval page (and the base of the v38 Data Processing page, ui/processing_page.py).

    left   patient -> analysis type -> session browser (search, refresh),
           Print report; v38: a dot per session shows its processed data
               green = processed (kept)   green ring = processed, temporary   amber = unfinished
               grey ring = not processed  blue = being processed / waiting    (Dynamic: none needed)
    right  session header (subject, type, date, weight, height, folder)
           + Static / Postural / Spot Marching / Dynamic view

The folder scan runs in the background and keeps the selection and the
expanded patients, so switching pages or pressing F5 never loses your place.
Nothing here re-runs the capture analysis - it displays saved results.

v38: a session that has not been processed yet (Data Collection now saves only the raw recording, the
video and the static image) shows "Not processed yet" with a button to open it in Data Processing,
instead of views without data. The page follows ui/processing_manager.py: when a session is processed or
its processed data is deleted, the open session and its dot update by themselves.
"""

import os
import time

from PySide6.QtCore import QRectF, QSize, QTimer, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLineEdit, QSplitter, QStackedWidget, QStyle,
    QStyledItemDelegate, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from core import processing as PR
from core import sessions as S
from ui import icons, theme, workers
from ui.postural_view import PosturalView
from ui.spot_marching_view import SpotMarchingView
from ui.static_view import StaticView
from ui.dynamic_view import DynamicView
from ui.predict_control import PredictControl
from ui.widgets import Card, ElidedLabel, EmptyState, IconLabel, badge, button, label, set_badge

ROLE = Qt.ItemDataRole.UserRole
COUNT_ROLE = Qt.ItemDataRole.UserRole + 1
STATUS_ROLE = Qt.ItemDataRole.UserRole + 2

SUCCESS, WARNING, DANGER = theme.SUCCESS, theme.WARNING, theme.DANGER

STATUS_TEXT = {
    "processed": "Processed",
    "temporary": "Processed · temporary (deleted when you leave it in Data Processing)",
    "partial": "Processing unfinished",
    "none": "Not processed",
    "running": "Being processed",
    "queued": "Waiting to be processed",
    "deleting": "Processed data being deleted",
    "n/a": "",
}


def _norm(path):
    return os.path.normcase(os.path.abspath(path)) if path else ""


def _rgba(hex_color, alpha):
    c = QColor(hex_color)
    c.setAlphaF(alpha)
    return c


def _kind_text(kind):
    return {"dynamic": "Dynamic", "postural": "Postural", "spot_marching": "Spot Matching"}.get(kind, "Static")


def kept_text(kind):
    """What a session keeps permanently, in words (v38)."""
    return {"static": "its static image and raw matrix",
            "postural": "its raw recording and videos",
            "spot_marching": "its baseline image, raw recording and videos"}.get(kind, "its raw data")


def _scan(base):
    """Background: the session tree + every session's processed-data state."""
    patients = S.scan_data_folder(base)
    states = {}
    for patient in patients or []:
        for refs in patient.analyses.values():
            for ref in refs:
                states[_norm(ref.path)] = PR.quick_state(ref.path, ref.kind)
    return patients, states


class TreeDelegate(QStyledItemDelegate):
    """One rounded highlight per row + a muted, right-aligned count (+ v38 processed-data dot)."""

    def sizeHint(self, option, index):
        s = super().sizeHint(option, index)
        return QSize(s.width(), 32)

    @staticmethod
    def _dot(painter, cx, cy, state, m):
        color, filled = {
            "processed": (SUCCESS, True), "temporary": (SUCCESS, False), "partial": (WARNING, True),
            "none": (m.t.muted, False), "running": (m.accent, True), "queued": (m.accent, False),
            "deleting": (DANGER, False),
        }.get(state, (None, False))
        if color is None:
            return False
        r = 4.0
        if filled:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(color))
        else:
            painter.setPen(QPen(QColor(color), 1.6))
            painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QRectF(cx - r, cy - r, 2 * r, 2 * r))
        return True

    def paint(self, painter, option, index):
        m = theme.manager()
        t = m.t
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(option.rect).adjusted(1, 2, -4, -2)
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hovered = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected or hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(_rgba(m.accent, 0.20) if selected else QColor(t.hover))
            painter.drawRoundedRect(r, 7, 7)
        x = r.left() + 8
        icon = index.data(Qt.ItemDataRole.DecorationRole)
        if icon is not None:
            icon.paint(painter, int(x), int(r.center().y() - 8), 16, 16)
            x += 24
        count = index.data(COUNT_ROLE)
        right = r.right() - 8
        if count:
            painter.setPen(QColor(t.muted))
            painter.drawText(QRectF(right - 40, r.top(), 40, r.height()),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, str(count))
            right -= 46
        state = index.data(STATUS_ROLE)
        if state and self._dot(painter, right - 4, r.center().y(), state, m):
            right -= 16
        font = index.data(Qt.ItemDataRole.FontRole)
        if font is not None:
            painter.setFont(font)
        painter.setPen(QColor(m.accent_text if selected else t.text))
        text = painter.fontMetrics().elidedText(str(index.data() or ""), Qt.TextElideMode.ElideRight, int(right - x))
        painter.drawText(QRectF(x, r.top(), right - x, r.height()),
                         Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        painter.restore()


class SessionHeader(QFrame):
    def __init__(self, page):
        super().__init__()
        self.setObjectName("Card")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 14, 14, 14)
        lay.setSpacing(14)
        self.avatar = IconLabel("user", "accent", 26)
        lay.addWidget(self.avatar)
        col = QVBoxLayout()
        col.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(10)
        self.name = label("", "h2")
        top.addWidget(self.name)
        self.kind = badge("Static", "static")
        top.addWidget(self.kind)
        self.state = badge("", "neutral")             # v38: processed-data state
        self.state.setVisible(False)
        top.addWidget(self.state)
        top.addStretch(1)
        col.addLayout(top)
        meta = QHBoxLayout()
        meta.setSpacing(16)
        self.meta = {}
        for key, icon in (("date", "calendar"), ("weight", "weight"), ("height", "height"), ("folder", "folder")):
            box = QHBoxLayout()
            box.setSpacing(5)
            box.addWidget(IconLabel(icon, "muted", 14))
            # the session path can be long: shorten it with "…" instead of cutting it off
            lab = ElidedLabel("", "secondary") if key == "folder" else label("", "secondary")
            box.addWidget(lab)
            meta.addLayout(box)
            self.meta[key] = lab
        meta.addStretch(1)
        col.addLayout(meta)
        lay.addLayout(col, 1)
        # v38.17: Predict (Spot Marching sessions) -> "Healthy / Patient · confidence" beside it
        self.predict_ctl = PredictControl(page)
        self.open_folder = button("  Open folder", icon="folder-open", icon_size=15)
        self.print_btn = button("  Print report", icon="printer", variant="primary", icon_size=15)
        self.print_btn.setToolTip("Create a PDF report of this session  (Ctrl+P)")
        # Plantar Pose Analysis: the camera clips of this session (shown when it has some)
        self.pose_btn = button("  Pose", icon="camera", icon_size=15,
                               tooltip="The camera clips of this session and their skeleton analysis  (Ctrl+4)")
        self.pose_btn.setVisible(False)
        self._path = None
        lay.addWidget(self.pose_btn)
        lay.addWidget(self.predict_ctl)                      # v38.17: Predict stays right beside Open folder
        lay.addWidget(self.open_folder)
        lay.addWidget(self.print_btn)
        self.pose_btn.clicked.connect(lambda: self._path and hasattr(page.app, "show_pose") and page.app.show_pose(self._path))
        self.open_folder.clicked.connect(lambda: page.open_session_folder())
        self.print_btn.clicked.connect(lambda: page.print_report())

    def set_session(self, ref, info=None, weight=None, subject=None):
        info = info or {}
        self._path = ref.path
        try:
            from pose import clips as PC
            self.pose_btn.setVisible(PC.has_clips(ref.path))
        except Exception:
            self.pose_btn.setVisible(False)
        self.name.setText(subject or info.get("name") or ref.patient)
        set_badge(self.kind, _kind_text(ref.kind),
                  "accent" if ref.kind == "dynamic" else ("postural" if ref.kind == "postural" else ("accent" if ref.kind == "spot_marching" else "static")))
        self.meta["date"].setText(S.format_timestamp(ref.timestamp))
        w = weight if weight is not None else info.get("weight_kg")
        h = info.get("height_cm")
        self.meta["weight"].setText(f"{w:g} kg" if w else "weight –")
        self.meta["height"].setText(f"{h:g} cm" if h else "height –")
        self.meta["folder"].setText(f"{ref.patient} / {ref.analysis_dir} / {ref.timestamp}")
        self.meta["folder"].setToolTip(ref.path)
        self.predict_ctl.set_session(ref)

    def set_state(self, text, kind="neutral"):
        if text:
            set_badge(self.state, text, kind)
        self.state.setVisible(bool(text))


class RetrievalPage(QWidget):
    TITLE = "Data Retrieval"
    SUBTITLE = "Browse saved sessions, inspect test results and print reports."
    BROWSER_TITLE = "Existing Data"

    def __init__(self, app):
        super().__init__()
        self.setObjectName("Page")
        self.app = app
        self.base_directory = app.settings["base_directory"]
        self.report_window_enabled = app.settings.get("report_window_enabled", True)
        self.pressure_cache = {}
        self._stats_caches = {}
        self.current = None           # SessionRef
        self._scan_token = 0
        self._last_scan = 0.0
        self._dirty = True
        self._pending_select = None
        self._data = None
        self._items = {}              # normalised session path -> tree item
        self._shown = None            # what the right side shows for self.current (see _gate)
        self._views_ready = False     # the views show self.current (False while a notice / panel is shown)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(26, 22, 26, 18)
        outer.setSpacing(16)
        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(label(self.TITLE, "h1"))
        titles.addWidget(label(self.SUBTITLE, "secondary"))
        head.addLayout(titles, 1)
        outer.addLayout(head)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        outer.addWidget(self.splitter, 1)

        # ---------------- browser ----------------
        browser = Card(self.BROWSER_TITLE, icon="sessions", padding=12, spacing=10)
        browser.setMinimumWidth(250)
        self.refresh_btn = button("", icon="refresh", variant="ghost", size="sm", icon_size=15,
                                  tooltip="Refresh  (F5)")
        self.refresh_btn.clicked.connect(lambda: self.refresh(force=True))
        browser.actions.addWidget(self.refresh_btn)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search patients or dates")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icons.get("search", theme.manager().t.muted, 16), QLineEdit.ActionPosition.LeadingPosition)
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
        self.tree.setAnimated(True)
        self.tree.setExpandsOnDoubleClick(True)
        self.tree.itemSelectionChanged.connect(self._selection_changed)
        self.tree.itemClicked.connect(self._item_clicked)
        browser.add(self.tree, 1)
        self.browser_empty = EmptyState("folder", "Data folder not found", "", "Choose folder…", self._choose_folder)
        self.browser_empty.setVisible(False)
        browser.add(self.browser_empty, 1)
        self.count_label = label("", "caption")
        browser.add(self.count_label)
        self.print_btn = button("  Print report", icon="printer", variant="primary", icon_size=15)
        self.print_btn.setEnabled(False)
        self.print_btn.clicked.connect(self.print_report)
        browser.add(self.print_btn)
        self.splitter.addWidget(browser)

        # ---------------- display ----------------
        right = QWidget()
        right.setObjectName("Transparent")
        self.right_layout = rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(14)
        self.header = SessionHeader(self)
        self.header.setVisible(False)
        rl.addWidget(self.header)
        self._build_extra(rl)
        self.stack = QStackedWidget()
        rl.addWidget(self.stack, 1)
        self.placeholder = EmptyState(
            "sessions", "Select a session",
            "Pick a patient → analysis type → session in the " + self.BROWSER_TITLE + " panel to see the results.")
        self.stack.addWidget(self.placeholder)
        self.static_view = StaticView(self)
        self.stack.addWidget(self.static_view)
        self.postural_view = PosturalView(self)
        self.stack.addWidget(self.postural_view)
        self.spot_view = SpotMarchingView(self)
        self.stack.addWidget(self.spot_view)
        self.dynamic_view = DynamicView(self)
        self.stack.addWidget(self.dynamic_view)
        self._build_panels(self.stack)
        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([265, 1200])

        theme.manager().changed.connect(self._refresh_icons)
        manager = getattr(app, "processing", None)
        if manager is not None:
            manager.changed.connect(self._processing_changed)
        QTimer.singleShot(0, lambda: self.refresh(force=True))

    # ---- hooks for the Data Processing page
    def _build_extra(self, layout):
        """Widgets between the session header and the views (Data Processing: the action bar)."""

    def _build_panels(self, stack):
        """Panels shown instead of the views when a session can't be shown (see _gate)."""
        self.notice = EmptyState("info", "", "", "Open in Data Processing", self._open_in_processing)
        stack.addWidget(self.notice)

    # ========================================================
    # PUBLIC
    # ========================================================

    def on_shown(self):
        if self._dirty or time.monotonic() - self._last_scan > 30:
            self.refresh()

    def mark_dirty(self):
        self._dirty = True

    def set_report_window_enabled(self, enabled):
        self.report_window_enabled = bool(enabled)

    def set_base_directory(self, folder):
        self.base_directory = folder
        self.pressure_cache.clear()
        self._stats_caches.clear()
        self._show_placeholder()
        self.refresh(force=True)

    def unit_changed(self):
        self.static_view.unit_changed()
        self.postural_view.unit_changed()
        self.spot_view.unit_changed()
        self.dynamic_view.unit_changed()

    def stats_cache_for(self, path):
        return self._stats_caches.setdefault(os.path.abspath(path), {})

    def select_path(self, path):
        """Select (and open) the session folder `path` once the list is loaded."""
        self._pending_select = _norm(path) if path else None
        self.refresh(force=True)

    def shutdown(self):
        self.postural_view.shutdown()
        self.spot_view.shutdown()
        self.dynamic_view.release()

    # ========================================================
    # SCAN / TREE
    # ========================================================

    def refresh(self, force=False):
        self._scan_token += 1
        token = self._scan_token
        base = self.base_directory
        self.refresh_btn.setEnabled(False)

        def done(result):
            if token != self._scan_token:
                return
            self.refresh_btn.setEnabled(True)
            self._last_scan = time.monotonic()
            self._dirty = False
            self._populate(*result)

        def failed(err):
            self.refresh_btn.setEnabled(True)
            self.app.set_status(f"Could not read the data folder: {err}", "error")

        workers.run_task(_scan, base, on_done=done, on_error=failed, owner=self)

    def _session_state(self, key, state):
        manager = getattr(self.app, "processing", None)
        return manager.overlay_state(key, state) if manager is not None else state

    def _apply_state(self, item, ref, state):
        item.setData(0, STATUS_ROLE, state)
        text = STATUS_TEXT.get(state, "")
        item.setToolTip(0, ref.path + (f"\n{text}" if text else ""))

    def _populate(self, patients, states=None):
        tree = self.tree
        states = states or {}
        if patients is None:
            tree.setVisible(False)
            self.browser_empty.setVisible(True)
            self.browser_empty.set(text=f"{self.base_directory}\n\nChoose the folder that holds your patients' data.")
            self.count_label.setText("")
            self._items = {}
            self._show_placeholder()
            return
        tree.setVisible(True)
        self.browser_empty.setVisible(False)

        expanded = set()
        for i in range(tree.topLevelItemCount()):
            it = tree.topLevelItem(i)
            if it.isExpanded():
                expanded.add(it.text(0))
                for j in range(it.childCount()):
                    if it.child(j).isExpanded():
                        expanded.add((it.text(0), it.child(j).data(0, ROLE)[1]))
        selected = self._pending_select
        if selected is None and self.current is not None:
            selected = _norm(self.current.path)

        tree.blockSignals(True)
        tree.clear()
        self._items = {}
        m = theme.manager()
        bold = QFont(tree.font())
        bold.setWeight(QFont.Weight.DemiBold)
        select_item = None
        n_sessions = 0
        for patient in patients:
            p_item = QTreeWidgetItem([patient.name])
            p_item.setData(0, ROLE, ("patient", patient.name))
            p_item.setData(0, COUNT_ROLE, str(patient.session_count) if patient.session_count else "")
            p_item.setIcon(0, icons.get("user", m.t.text2, 16))
            p_item.setFont(0, bold)
            tree.addTopLevelItem(p_item)
            for analysis, refs in patient.analyses.items():
                kind = S.kind_of(analysis)
                a_item = QTreeWidgetItem([_kind_text(kind)])
                a_item.setData(0, ROLE, ("analysis", analysis))
                a_item.setData(0, COUNT_ROLE, str(len(refs)))
                a_item.setIcon(0, icons.get("zap" if kind == "dynamic" else ("activity" if kind == "spot_marching" else ("posture" if kind == "postural" else "footprint")), m.t.text2, 16))
                p_item.addChild(a_item)
                for ref in refs:
                    n_sessions += 1
                    key = _norm(ref.path)
                    s_item = QTreeWidgetItem([ref.label])
                    s_item.setData(0, ROLE, ("session", ref))
                    s_item.setIcon(0, icons.get("clock", m.t.muted, 15))
                    self._apply_state(s_item, ref, self._session_state(key, states.get(key, "n/a" if ref.kind == "dynamic" else "")))
                    a_item.addChild(s_item)
                    self._items[key] = s_item
                    if selected and key == selected:
                        select_item = s_item
                if (patient.name, analysis) in expanded:
                    a_item.setExpanded(True)
            if patient.name in expanded:
                p_item.setExpanded(True)

        tree.blockSignals(False)
        self.count_label.setText(f"{len(patients)} patients · {n_sessions} sessions" if patients else
                                 "No sessions yet – captured tests will appear here.")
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
            ref = select_item.data(0, ROLE)[1]
            if pending is not None or self.current is None or _norm(self.current.path) != _norm(ref.path):
                self.open_session(ref)
        elif self.current is not None and not os.path.isdir(self.current.path):
            self._show_placeholder()

    def _refresh_icons(self):
        m = theme.manager()
        self.search.actions()[0].setIcon(icons.get("search", m.t.muted, 16)) if self.search.actions() else None

        def walk(item):
            kind = item.data(0, ROLE)
            if kind:
                if kind[0] == "patient":
                    item.setIcon(0, icons.get("user", m.t.text2, 16))
                elif kind[0] == "analysis":
                    k = S.kind_of(kind[1])
                    item.setIcon(0, icons.get("zap" if k == "dynamic" else ("activity" if k == "spot_marching" else ("posture" if k == "postural" else "footprint")), m.t.text2, 16))
                elif kind[0] == "session":
                    item.setIcon(0, icons.get("clock", m.t.muted, 15))
            for i in range(item.childCount()):
                walk(item.child(i))

        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))

    def _filter(self, text):
        text = (text or "").strip().lower()
        for i in range(self.tree.topLevelItemCount()):
            p = self.tree.topLevelItem(i)
            p_match = not text or text in p.text(0).lower()
            any_child = False
            for j in range(p.childCount()):
                a = p.child(j)
                a_any = False
                for k in range(a.childCount()):
                    s = a.child(k)
                    ref = s.data(0, ROLE)[1]
                    match = p_match or text in s.text(0).lower() or text in ref.timestamp.lower()
                    s.setHidden(not match)
                    a_any |= match
                a.setHidden(not (a_any or p_match))
                any_child |= a_any
            p.setHidden(not (p_match or any_child))
            if text and any_child and not p_match:
                p.setExpanded(True)

    def _item_clicked(self, item, _col):
        kind = item.data(0, ROLE)
        if kind and kind[0] in ("patient", "analysis"):
            item.setExpanded(not item.isExpanded())

    def _selection_changed(self):
        items = self.tree.selectedItems()
        if not items:
            return
        kind = items[0].data(0, ROLE)
        if not kind or kind[0] != "session":
            return
        self.open_session(kind[1])

    def _choose_folder(self):
        start = self.base_directory if os.path.isdir(self.base_directory or "") else os.path.expanduser("~")
        chosen = QFileDialog.getExistingDirectory(self, "Choose data folder", start)
        if chosen:
            self.app.apply_settings({"base_directory": os.path.normpath(chosen)})

    # ========================================================
    # PROCESSED-DATA STATE (v38)
    # ========================================================

    def _processing_changed(self, key):
        """The processing manager changed something about session `key`: its dot, and the view if it is open."""
        item = self._items.get(key)
        if item is not None:
            ref = item.data(0, ROLE)[1]
            manager = self.app.processing
            self._apply_state(item, ref, manager.quick_state(ref.path, ref.kind))
            self.tree.viewport().update()
        if self.current is not None and _norm(self.current.path) == key:
            self._current_changed()

    def _current_changed(self):
        """What the open session shows may have to change (processed / deleted / being processed)."""
        if not os.path.isdir(self.current.path):
            return
        shown, _show = self._gate(self.current)
        if shown != self._shown:
            self.open_session(self.current)

    def _gate(self, ref):
        """(what to show, how) for `ref`: ("views",), None -> the result views; otherwise a panel and a function
        that fills and shows it. Data Retrieval only shows sessions whose processed data is complete."""
        manager = getattr(self.app, "processing", None)
        if ref.kind not in PR.KINDS or manager is None:
            return ("views",), None
        info = manager.describe(ref.path, ref.kind)
        if info.job:
            title = "Being processed in Data Processing" if info.job == "running" else "Waiting to be processed"
            text = ("This session is being processed right now. Its results appear here as soon as it is done."
                    if info.job == "running" else
                    "This session is waiting in the Data Processing queue. Its results appear here once it is done.")
            return ("notice", info.job), lambda: self._show_notice("refresh", title, text)
        if info.deleting:
            return ("notice", "deleting"), lambda: self._show_notice(
                "x", "Processed data is being deleted", "The raw recording, the video and the static image stay.")
        if info.status.viewable:
            return ("views",), None
        if info.status.state == "partial":
            text = ("Processing of this session did not finish"
                    + (f":\n{info.status.error}" if info.status.error else ".")
                    + "\n\nProcess it again in Data Processing.")
            return ("notice", "partial"), lambda: self._show_notice("alert", "Processing unfinished", text)
        text = (f"This session keeps only {kept_text(ref.kind)}. Its processed data (frames, COP / MAX pictures, "
                "analysis) is made on request in Data Processing.")
        if info.collecting:
            text = info.collecting
        elif not info.status.can_process and info.status.reason:
            text += f"\n\n{info.status.reason}"
        return ("notice", "none"), lambda: self._show_notice("layers", "Not processed yet", text)

    def _show_notice(self, icon, title, text):
        self.notice.set(icon=icon, title=title, text=text)
        self.stack.setCurrentWidget(self.notice)

    def _open_in_processing(self):
        if self.current is not None and hasattr(self.app, "show_processing"):
            self.app.show_processing(self.current.path)

    def _park_views(self):
        """The views are hidden behind a notice / panel: stop videos and drop results still loading."""
        for view in (self.static_view, self.postural_view, self.spot_view, self.spot_view.postural):
            if hasattr(view, "_token"):
                view._token += 1
        self.spot_view._loading = None
        try:
            self.postural_view.shutdown()
            self.spot_view.shutdown()
            self.dynamic_view.release()
        except Exception:
            pass

    def update_print_buttons(self):
        enabled = bool(self.current is not None and self._views_ready and self.current.kind != "dynamic")
        self.print_btn.setEnabled(enabled)
        self.header.print_btn.setEnabled(enabled)
        self.header.predict_ctl.set_available(enabled)         # v38.17: needs the processed data, like a report

    # ========================================================
    # SESSION DISPLAY
    # ========================================================

    def _show_placeholder(self):
        self.current = None
        self._data = None
        self._shown = None
        self._views_ready = False
        self.header.setVisible(False)
        self.header.predict_ctl.set_session(None)
        self.print_btn.setEnabled(False)
        self.stack.setCurrentWidget(self.placeholder)

    def _header_state(self, ref):
        """Badge beside the session type (Data Retrieval: only for unusual states)."""
        if ref.kind not in PR.KINDS:
            return "", "neutral"
        state = self.app.processing.quick_state(ref.path, ref.kind) if hasattr(self.app, "processing") else ""
        return {"temporary": ("Temporary", "warning"), "partial": ("Unfinished", "warning"),
                "none": ("Not processed", "neutral"), "running": ("Processing…", "accent"),
                "queued": ("Waiting", "accent"), "deleting": ("Deleting…", "danger")}.get(state, ("", "neutral"))

    def open_session(self, ref):
        from ui.widgets import hide_hover_tips
        hide_hover_tips()
        if not os.path.isdir(ref.path):
            self.app.set_status("That session folder no longer exists.", "warning")
            self.refresh(force=True)
            return
        self.current = ref
        self._data = None
        info = S.read_session_info(ref.path)
        self.header.set_session(ref, info)
        shown, show = self._gate(ref)                  # before _header_state: it may use what _gate found
        self.header.set_state(*self._header_state(ref))
        self.header.setVisible(True)
        self._shown = shown
        if show is not None:
            self._views_ready = False
            self.update_print_buttons()
            self._park_views()
            show()
            return
        self._views_ready = True
        self.update_print_buttons()
        if ref.kind == "dynamic":
            self.stack.setCurrentWidget(self.dynamic_view)
            self.dynamic_view.load(ref.path)
        elif ref.kind == "static":
            self.stack.setCurrentWidget(self.static_view)
            self.static_view.load(ref.path, patient=ref.patient)
        elif ref.kind == "spot_marching":
            # Spot Marching is a combined session.  Its retrieval view owns
            # both the Spot Marching and Postural main tabs.  The Postural
            # data is loaded from the Postural subfolder inside this session.
            self.stack.setCurrentWidget(self.spot_view)
            self.spot_view.load(ref.path)
        else:
            self.stack.setCurrentWidget(self.postural_view)
            self.postural_view.load(ref.path)
        self.app.set_status(f"{_kind_text(ref.kind)} results retrieved.", "success")

    def static_loaded(self, data):
        if data and self.current and self._views_ready and \
                _norm(self.static_view.path or "") == _norm(self.current.path):
            self.header.set_session(self.current, data.get("info"), data.get("weight"), data.get("subject"))

    def postural_loaded(self, files):
        if not (files and self.current and self._views_ready):
            return
        loaded, cur = _norm(getattr(files, "path", "") or ""), _norm(self.current.path)
        if loaded == cur or loaded.startswith(cur + os.sep):         # the session or its Postural folder
            self.header.set_session(self.current, files.info, files.weight_kg, files.subject)

    def open_session_folder(self):
        if self.current:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.current.path))

    # ========================================================
    # REPORT
    # ========================================================

    def print_report(self):
        if self.current is None:
            self.app.toast("Select a session first.", "info", duration=2500)
            return
        if self.current.kind == "dynamic":
            self.app.toast("The Dynamic report format has not been defined yet. Static, Angle & Foot Distance, Video, "
                           "Area, Pressure, Mid-Frame Overview and Info are available in this view.", "info", duration=3500)
            return
        if not self._views_ready:
            self.app.toast("This session has no processed data to report yet – process it in Data Processing.",
                           "info", duration=3500)
            return
        if self.current.kind == "static":
            payload = self.static_view.report_payload()
        elif self.current.kind == "spot_marching":
            payload = self.spot_view.report_payload()
        else:
            payload = self.postural_view.report_payload()
        if payload is None:
            self.app.toast("The session is still loading – try again in a moment.", "info", duration=2500)
            return
        payload["patient"] = self.current.patient
        payload["timestamp"] = self.current.timestamp
        payload["analysis_dir"] = self.current.analysis_dir

        from ui.report_dialog import ReportDialog, start_report
        if self.app.settings.get("report_window_enabled", True):
            ReportDialog(self.app, self, payload).exec()
        else:
            start_report(self.app, self, payload, options=None)
