"""
ui/session_picker.py  -  v38

Pick the sessions of a batch (Settings -> Data Processing -> Process multiple / Delete multiple).

    the subjects (main folders of the data folder) with check boxes - expand one to pick single sessions
    Select all  (everything the search shows), search by name or date
    a session the action can't be used for is greyed out with the reason (already processed, no raw recording,
    no processed data ...)
    footer: how many sessions, about how much disk space they need / free; Process / Delete

The folder survey (core.processing.survey) runs in the background.
"""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFrame, QHBoxLayout, QHeaderView, QLineEdit, QMessageBox, QStackedWidget, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout,
)

from core import processing as PR
from core import sessions as S
from ui import icons, theme, workers
from ui.widgets import LoadingPanel, button, label

ENTRY = Qt.ItemDataRole.UserRole           # session items: the survey entry
KIND_TEXT = {"static": "Static", "postural": "Postural", "spot_marching": "Spot Matching"}


class _SelectAll(QCheckBox):
    """Shows "some selected" as partially checked, but a click only ever selects all / none."""

    def nextCheckState(self):
        self.setCheckState(Qt.CheckState.Unchecked if self.checkState() == Qt.CheckState.Checked
                           else Qt.CheckState.Checked)


class SessionPicker(QDialog):
    """action: "process" | "delete". After exec(): selected() -> [survey entries]."""

    def __init__(self, parent, base_directory, action):
        super().__init__(parent)
        self.action = action
        self.base_directory = base_directory
        self._entries = []
        self._session_items = []
        self._summary_pending = False
        self.setWindowTitle("Process sessions" if action == "process" else "Delete processed data")
        self.setModal(True)
        self.resize(760, 640)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(22, 20, 22, 14)
        outer.setSpacing(10)
        outer.addWidget(label("Process multiple sessions" if action == "process" else
                              "Delete the processed data of multiple sessions", "h2"))
        outer.addWidget(label(
            "Tick subjects, or open one to tick single sessions. Greyed-out sessions can't be included (the reason "
            "is shown). Processed data made by a batch is always kept, whatever Settings → Save processed data "
            "permanently says." if action == "process" else
            "Tick subjects, or open one to tick single sessions. Only processed data is deleted – raw recordings, "
            "videos and static images stay, so every session can be processed again.", "caption", wrap=True))

        row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search names or dates")
        self.search.setClearButtonEnabled(True)
        self.search.addAction(icons.get("search", theme.manager().t.muted, 16), QLineEdit.ActionPosition.LeadingPosition)
        self.search.textChanged.connect(self._filter)
        row.addWidget(self.search, 1)
        self.select_all = _SelectAll("Select all")
        self.select_all.setTristate(True)
        self.select_all.setToolTip("Select / clear every session the search shows")
        self.select_all.clicked.connect(self._select_all_clicked)
        self.select_all.setEnabled(False)
        row.addWidget(self.select_all)
        outer.addLayout(row)

        self.stack = QStackedWidget()
        self.loading = LoadingPanel("Looking at the sessions of the data folder…", with_progress=True)
        self.stack.addWidget(self.loading)
        self.tree = QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Subject / session", "Status", "Disk space" if action == "process" else "Frees"])
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(False)
        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.itemChanged.connect(self._item_changed)
        self.stack.addWidget(self.tree)
        outer.addWidget(self.stack, 1)

        footer = QFrame()
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(0, 6, 0, 0)
        self.summary = label("", "secondary", wrap=True)
        fl.addWidget(self.summary, 1)
        cancel = button("Cancel")
        cancel.clicked.connect(self.reject)
        fl.addWidget(cancel)
        self.go = button("  Process" if action == "process" else "  Delete processed data",
                         icon="play" if action == "process" else "trash",
                         variant="primary" if action == "process" else "danger", icon_size=14)
        self.go.setEnabled(False)
        self.go.clicked.connect(self._accept)
        fl.addWidget(self.go)
        outer.addWidget(footer)

        self._task = workers.run_task(PR.survey, base_directory, action, on_done=self._loaded,
                                      on_error=self._failed, on_progress=self._progress, owner=self)

    # ------------------------------------------------------------
    def _progress(self, done, total, _text=""):
        self.loading.set_progress(done, max(total, 1), f"{done} / {total} sessions")

    def _failed(self, err):
        self.loading.title.setText("Could not read the data folder")
        self.loading.detail.setText(str(err))

    def _loaded(self, entries):
        self._entries = entries
        tree = self.tree
        tree.blockSignals(True)
        tree.clear()
        self._session_items = []
        muted = QColor(theme.manager().t.muted)
        bold = QFont(tree.font())
        bold.setWeight(QFont.Weight.DemiBold)
        patients = {}
        for entry in entries:
            ref = entry["ref"]
            patients.setdefault(ref.patient, {}).setdefault(ref.analysis_dir, []).append(entry)
        for patient, analyses in patients.items():
            p_item = QTreeWidgetItem([patient, "", ""])
            p_item.setFont(0, bold)
            p_item.setIcon(0, icons.get("user", theme.manager().t.text2, 16))
            tree.addTopLevelItem(p_item)
            p_count = p_ok = p_bytes = 0
            for analysis, items in analyses.items():
                kind = S.kind_of(analysis)
                a_item = QTreeWidgetItem([KIND_TEXT.get(kind, analysis), "", ""])
                p_item.addChild(a_item)
                a_ok = a_bytes = 0
                for entry in items:
                    ref = entry["ref"]
                    s_item = QTreeWidgetItem([ref.label, entry["text"], PR.human_size(entry["bytes"]) if entry["eligible"] and entry["bytes"] else ""])
                    s_item.setData(0, ENTRY, entry)
                    s_item.setToolTip(0, ref.path)
                    s_item.setToolTip(1, entry["text"])
                    s_item.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    if entry["eligible"]:
                        s_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                        s_item.setCheckState(0, Qt.CheckState.Unchecked)
                        self._session_items.append(s_item)
                        a_ok += 1
                        a_bytes += entry["bytes"]
                    else:
                        s_item.setFlags(Qt.ItemFlag.ItemIsEnabled)          # no check box: never included
                        for c in range(3):
                            s_item.setForeground(c, muted)
                    a_item.addChild(s_item)
                self._setup_parent(a_item, a_ok, len(items), a_bytes, muted)
                p_count += len(items)
                p_ok += a_ok
                p_bytes += a_bytes
            self._setup_parent(p_item, p_ok, p_count, p_bytes, muted)
        tree.blockSignals(False)
        self.stack.setCurrentWidget(tree)
        self.select_all.setEnabled(bool(self._session_items))
        if not entries:
            self.summary.setText("There are no Static, Postural or Spot Marching sessions in the data folder.")
        elif not self._session_items:
            self.summary.setText("Nothing to process – every session is processed already or can't be processed."
                                 if self.action == "process" else "No session has processed data that can be deleted.")
        else:
            self._update_summary()

    def _setup_parent(self, item, eligible, total, size, muted):
        item.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        word = "to process" if self.action == "process" else "with processed data"
        item.setText(1, f"{eligible} of {total} {word}" if eligible else
                     ("nothing to process" if self.action == "process" else "no processed data"))
        item.setText(2, PR.human_size(size) if eligible and size else "")
        if eligible:
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
            item.setCheckState(0, Qt.CheckState.Unchecked)
        else:
            item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            for c in range(3):
                item.setForeground(c, muted)

    # ------------------------------------------------------------
    def _visible(self, item):
        while item is not None:
            if item.isHidden():
                return False
            item = item.parent()
        return True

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
                    entry = s.data(0, ENTRY)
                    match = p_match or text in s.text(0).lower() or text in entry["ref"].timestamp.lower()
                    s.setHidden(not match)
                    a_any |= match
                a.setHidden(not (a_any or p_match))
                any_child |= a_any
            p.setHidden(not (p_match or any_child))
            if text and any_child and not p_match:
                p.setExpanded(True)
        self._update_summary()

    def _select_all_clicked(self):
        state = self.select_all.checkState()
        self.tree.blockSignals(True)
        for item in self._session_items:
            if self._visible(item):
                item.setCheckState(0, state)
        self.tree.blockSignals(False)
        self.tree.viewport().update()
        self._update_summary()

    def _item_changed(self, _item, column):
        if column == 0 and not self._summary_pending:        # a subject ticked: many items change at once
            self._summary_pending = True
            QTimer.singleShot(0, self._update_summary)

    def selected(self):
        return [item.data(0, ENTRY) for item in self._session_items
                if item.checkState(0) == Qt.CheckState.Checked]

    def _update_summary(self):
        self._summary_pending = False
        chosen = self.selected()
        visible = [i for i in self._session_items if self._visible(i)]
        ticked = sum(1 for i in visible if i.checkState(0) == Qt.CheckState.Checked)
        self.select_all.blockSignals(True)
        self.select_all.setCheckState(Qt.CheckState.Unchecked if not ticked else
                                      (Qt.CheckState.Checked if ticked == len(visible) else Qt.CheckState.PartiallyChecked))
        self.select_all.blockSignals(False)
        n = len(chosen)
        size = sum(e["bytes"] for e in chosen)
        self.go.setEnabled(n > 0)
        if self.action == "process":
            self.go.setText(f"  Process {n} session{'s' if n != 1 else ''}" if n else "  Process")
            free = PR.free_space(self.base_directory)
            text = f"{n} session{'s' if n != 1 else ''} selected" + (f" · needs about {PR.human_size(size)}" if size else "")
            if free is not None:
                text += f" · {PR.human_size(free)} free"
            if free is not None and size > free:
                text += "  –  not enough free space!"
            self.summary.setText(text)
        else:
            self.go.setText(f"  Delete processed data ({n})" if n else "  Delete processed data")
            self.summary.setText(f"{n} session{'s' if n != 1 else ''} selected" + (f" · frees about {PR.human_size(size)}" if size else ""))

    def _accept(self):
        chosen = self.selected()
        if not chosen:
            return
        size = sum(e["bytes"] for e in chosen)
        if self.action == "process":
            free = PR.free_space(self.base_directory)
            if free is not None and size + 500 * 1024 * 1024 > free:
                answer = QMessageBox.warning(
                    self, "Not enough disk space",
                    f"These sessions need about {PR.human_size(size)}, but only {PR.human_size(free)} is free on this "
                    "drive. Processing stops by itself before the disk is full.\n\nStart anyway?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
                if answer != QMessageBox.StandardButton.Yes:
                    return
        else:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Delete processed data")
            box.setText(f"Delete the processed data of {len(chosen)} session{'s' if len(chosen) != 1 else ''}"
                        f" (about {PR.human_size(size)})?")
            box.setInformativeText("The frames, COP / MAX pictures and analyses are deleted. Raw recordings, videos "
                                   "and static images stay – the sessions can be processed again.")
            go = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is not go:
                return
        self.accept()

    def reject(self):
        if getattr(self, "_task", None) is not None:
            self._task.cancel_task()
        super().reject()
