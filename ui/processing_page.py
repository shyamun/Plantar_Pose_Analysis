"""
ui/processing_page.py  -  v38 Data Processing page

The same session tree as Data Retrieval. For the selected session:

    not processed        "There is no processed data" + Process
    being processed      the step that runs, ONE progress bar for the whole session (v38.2: every step its share,
                         "Step 3 of 6 · 41 %"), elapsed time, Cancel (Keep permanently while temporary)
    processed            exactly the Data Retrieval views + Delete processed data (+ Process again)
    unfinished           what went wrong + Process again / Delete
    Dynamic              shown as in Data Retrieval - Dynamic sessions keep no per-frame pictures

Settings -> Data Processing -> "Save processed data permanently":
    off (default)  processed data is temporary: it is deleted when you select another session here or close
                   the app ("Keep permanently" keeps one session's data anyway)
    on             it stays until you delete it

Raw recordings, videos and static images are never deleted (core/processing.py). All work runs through the
app's ProcessingManager (ui/processing_manager.py), so Data Retrieval, Data Collection and Settings follow along.
"""

import os
import time

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QMessageBox, QProgressBar, QVBoxLayout, QWidget

from core import processing as PR
from ui import workers
from ui.retrieval_page import RetrievalPage, _norm, kept_text
from ui.widgets import EmptyState, IconLabel, Spinner, button, label


def _clock(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 60}:{seconds % 60:02d}"


class JobPanel(QWidget):
    """Shown while the selected session is being processed / waiting to be processed."""

    def __init__(self, page):
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.setSpacing(10)
        self.spinner = Spinner(34)
        lay.addWidget(self.spinner, 0, Qt.AlignmentFlag.AlignHCenter)
        self.title = label("Processing…", "h3")
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.title)
        self.stage = label("", "secondary")
        self.stage.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.stage)
        self.bar = QProgressBar()
        self.bar.setFixedWidth(380)
        self.bar.setTextVisible(False)
        lay.addWidget(self.bar, 0, Qt.AlignmentFlag.AlignHCenter)
        self.count = label("", "caption")
        self.count.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.count)
        self.note = label("", "muted", wrap=True)
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note.setFixedWidth(560)            # wrapped text that changes every second: a fixed width keeps it whole
        lay.addWidget(self.note, 0, Qt.AlignmentFlag.AlignHCenter)
        row = QHBoxLayout()
        row.addStretch(1)
        self.next_btn = button("  Process this one next", icon="play", icon_size=14,
                               tooltip="Move this session to the front of the queue")
        self.next_btn.clicked.connect(page._prioritize)
        row.addWidget(self.next_btn)
        self.cancel = button("  Cancel", icon="x", variant="danger", icon_size=14)
        self.cancel.clicked.connect(page._cancel)
        row.addWidget(self.cancel)
        row.addStretch(1)
        lay.addSpacing(4)
        lay.addLayout(row)

    def set_note(self, text):
        """The note wraps over a few lines and changes every second: give it the height its text needs."""
        if text != self.note.text():
            self.note.setText(text)
            self.note.setFixedHeight(self.note.heightForWidth(self.note.width()) + 4)

    def set_progress(self, done, total, text):
        """v38.2: ONE bar from the start to the end of the session (core.processing.process_session) - it does not
        start again for every step; the caption says which step of how many runs. v38.9: the bar glides
        (core.processing.SmoothProgress) - it keeps moving through quiet stretches of a step, never ahead of it."""
        self.stage.setText(text or "")
        if total >= PR.STEP_UNITS:
            if not hasattr(self, "_smooth"):
                self._smooth = PR.SmoothProgress()
                self._glide = QTimer(self)
                self._glide.setInterval(50)
                self._glide.timeout.connect(self._glide_tick)
            self._smooth.update(done, total)
            self.bar.setRange(0, total)
            self.bar.setValue(int(self._smooth.shown))
            if not self._glide.isActive():
                self._glide.start()
            self.count.setText(PR.progress_caption(done, total))
        else:
            if hasattr(self, "_smooth"):
                self._glide.stop()
                self._smooth.reset()
            self.bar.setRange(0, 0)                 # busy (starting / cancelling - no steps yet)
            self.count.setText("")

    def _glide_tick(self):
        value = self._smooth.tick(0.05)
        if value is None or not self.isVisible():
            self._glide.stop()
            return
        self.bar.setValue(value)
        if value >= self._smooth.total:
            self._glide.stop()


class ProcessingPage(RetrievalPage):
    TITLE = "Data Processing"
    SUBTITLE = ("Process a session when you need its frames, pictures and analysis – and delete them again. "
                "Raw recordings, videos and static images are never deleted.")

    def __init__(self, app):
        super().__init__(app)
        self._info = None              # manager.describe() of the selected session
        self._sizes_token = 0
        self._sizes = None             # core.processing.sizes() of the selected session
        app.processing.progress.connect(self._job_progress)
        self._tick = QTimer(self)
        self._tick.setInterval(1000)
        self._tick.timeout.connect(self._tick_elapsed)

    # ========================================================
    # LAYOUT
    # ========================================================

    def _build_extra(self, layout):
        self.actions_card = QFrame()
        self.actions_card.setObjectName("Card")
        lay = QHBoxLayout(self.actions_card)
        lay.setContentsMargins(16, 10, 12, 10)
        lay.setSpacing(12)
        self.state_icon = IconLabel("layers", "accent", 22)
        lay.addWidget(self.state_icon)
        col = QVBoxLayout()
        col.setSpacing(2)
        self.state_title = label("", "h3")
        col.addWidget(self.state_title)
        self.state_detail = label("", "caption", wrap=True)
        col.addWidget(self.state_detail)
        lay.addLayout(col, 1)
        self.process_btn = button("  Process", icon="play", variant="primary", icon_size=14)
        self.process_btn.setToolTip("Make the frames, COP / MAX pictures and the analysis of this session")
        self.process_btn.clicked.connect(self._process)
        self.cancel_btn = button("  Cancel", icon="x", icon_size=14)
        self.cancel_btn.clicked.connect(self._cancel)
        self.keep_btn = button("  Keep permanently", icon="lock", icon_size=14)
        self.keep_btn.setToolTip("Keep this session's processed data when you leave it or close the app")
        self.keep_btn.clicked.connect(self._keep)
        self.delete_btn = button("  Delete processed data", icon="trash", variant="danger", icon_size=14)
        self.delete_btn.setToolTip("Delete the frames, pictures and analysis. The raw recording, video and "
                                   "static image stay, so the session can be processed again.")
        self.delete_btn.clicked.connect(self._delete)
        for b in (self.process_btn, self.cancel_btn, self.keep_btn, self.delete_btn):
            lay.addWidget(b)
        self.actions_card.setVisible(False)
        layout.addWidget(self.actions_card)

    def _build_panels(self, stack):
        super()._build_panels(stack)
        self.notice.button.setVisible(False)            # "Open in Data Processing" - we are there
        self.unprocessed = EmptyState("layers", "There is no processed data", "", "Process", self._process)
        stack.addWidget(self.unprocessed)
        self.partial = EmptyState("alert", "Processing did not finish", "", "Process again", self._process)
        stack.addWidget(self.partial)
        self.job_panel = JobPanel(self)
        stack.addWidget(self.job_panel)

    # ========================================================
    # SELECTION (temporary data goes when you leave a session)
    # ========================================================

    def open_session(self, ref):
        prev = self.current
        self.current = ref                     # before release(): its "changed" must not re-open prev
        if prev is None or _norm(prev.path) != _norm(ref.path):
            if prev is not None:
                self.app.processing.release(prev.path, prev.kind)
            self.app.processing.reselect(ref.path)
        super().open_session(ref)
        self._update_actions()
        self._load_sizes()

    def _show_placeholder(self):
        prev = self.current
        super()._show_placeholder()
        self._info = None
        self._tick.stop()
        if hasattr(self, "actions_card"):
            self.actions_card.setVisible(False)
        if prev is not None:
            self.app.processing.release(prev.path, prev.kind)

    def release_current(self):
        """Leave the selected session (e.g. the data folder changes)."""
        self._show_placeholder()
        try:
            self.tree.clearSelection()
        except Exception:
            pass

    # ========================================================
    # STATE
    # ========================================================

    def _mode_note(self):
        if self.app.processing.permanent_mode():
            return "Processed data is kept until you delete it (Settings → Data Processing)."
        return ("Processed data is temporary: it is deleted when you select another session here or close the app "
                "(Settings → Data Processing → Save processed data permanently).")

    def _gate(self, ref):
        if ref.kind not in PR.KINDS:
            self._info = None
            return ("views",), None
        info = self._info = self.app.processing.describe(ref.path, ref.kind)
        if info.collecting:
            return ("panel", "collecting"), lambda: self._show_notice(
                "clock", "Still being saved", info.collecting + " It can be processed once the test is saved.")
        if info.job:
            return ("panel", "job"), self._show_job_panel
        if info.deleting:
            return ("panel", "deleting"), lambda: self._show_notice(
                "x", "Deleting the processed data…", "The raw recording, the video and the static image stay.")
        if info.status.viewable:
            return ("views",), None
        if info.status.state == "partial":
            return ("panel", "partial"), self._show_partial_panel
        return ("panel", "none"), self._show_unprocessed_panel

    def _header_state(self, ref):
        if ref.kind not in PR.KINDS:
            return "", "neutral"
        info = self._info if self._info is not None else self.app.processing.describe(ref.path, ref.kind)
        if info.job == "running":
            return "Processing…", "accent"
        if info.job == "queued":
            return "Waiting", "accent"
        if info.deleting:
            return "Deleting…", "danger"
        st = info.status
        if st.state == "processed":
            return ("Processed · temporary", "warning") if st.temporary else ("Processed · kept", "success")
        if st.state == "partial":
            return "Unfinished", "warning"
        return "Not processed", "neutral"

    def _current_changed(self):
        if not os.path.isdir(self.current.path):
            return
        shown, show = self._gate(self.current)
        if shown != self._shown:
            self.open_session(self.current)
            return
        if show is not None:
            show()                                   # same panel, new text (e.g. waiting -> processing)
        self.header.set_state(*self._header_state(self.current))
        self._update_actions()
        self._load_sizes()

    def _show_unprocessed_panel(self):
        st = self._info.status
        text = (f"This session keeps {kept_text(self.current.kind)}. Process it to make its frames, COP / MAX "
                "pictures and the analysis.\n\n" + self._mode_note())
        if not st.can_process:
            text = st.reason or "This session can't be processed."
        self.unprocessed.set(title="There is no processed data", text=text)
        self.unprocessed.button.setEnabled(st.can_process)
        self.stack.setCurrentWidget(self.unprocessed)

    def _show_partial_panel(self):
        st = self._info.status
        if st.error:
            text = f"The last processing of this session failed:\n{st.error}"
        elif st.interrupted:
            text = "The last processing of this session was interrupted (the app was closed or stopped)."
        else:
            text = "Some processed files of this session are missing."
        if st.can_process:
            text += "\n\nProcess it again to start from a clean slate."
        elif st.reason:
            text += f"\n\n{st.reason}"
        self.partial.set(title="Processing did not finish", text=text)
        self.partial.button.setEnabled(st.can_process)
        self.stack.setCurrentWidget(self.partial)

    @staticmethod
    def _job_note(temporary, elapsed=None):
        text = ("This processed data is temporary – it is deleted when you select another session or close the "
                "app, so leaving this session cancels the processing. Keep permanently keeps it." if temporary else
                "You can look at other sessions meanwhile – processing continues in the background.")
        return text + (f"\nElapsed {_clock(elapsed)}" if elapsed is not None else "")

    def _show_job_panel(self):
        info = self._info
        p = self.job_panel
        if info.job == "queued":
            p.title.setText("Waiting to be processed")
            ahead = info.queue_position - 1 + (1 if self.app.processing.running_job() else 0)
            p.set_progress(0, 1, f"{ahead} session(s) ahead in the queue" if ahead else "Starting…")
            p.bar.setRange(0, 1)
            p.bar.setValue(0)
        else:
            kind = {"spot_marching": "Spot Marching", "postural": "Postural", "static": "Static"}[self.current.kind]
            p.title.setText(f"Processing this {kind} session")
            p.set_progress(*info.progress)
        p.set_note(self._job_note(info.temporary_job, info.elapsed if info.job == "running" else None))
        p.next_btn.setVisible(info.job == "queued" and info.queue_position > 1)
        self.stack.setCurrentWidget(p)
        if info.job == "running":
            self._tick.start()
        else:
            self._tick.stop()

    def on_shown(self):
        """v38.9: Data Processing is open - start the worker processes in the background (not during live tests)."""
        super().on_shown()
        manager = getattr(self.app, "processing", None)
        if manager is not None:
            manager.prewarm()

    def _tick_elapsed(self):
        if self.current is None or self.stack.currentWidget() is not self.job_panel:
            self._tick.stop()
            return
        job = self.app.processing.job_for(self.current.path)
        if job is None or job.started is None:
            return
        self.job_panel.set_note(self._job_note(job.temporary, time.monotonic() - job.started))

    def _job_progress(self, key, done, total, text):
        if self.current is None or _norm(self.current.path) != key:
            return
        if self.stack.currentWidget() is self.job_panel:
            self.job_panel.set_progress(done, total, text)
        caption = PR.progress_caption(done, total)
        self.state_detail.setText(f"{text} · {caption}" if caption else text)

    def _update_actions(self):
        ref = self.current
        if ref is None:
            self.actions_card.setVisible(False)
            return
        self.actions_card.setVisible(True)
        manager = self.app.processing
        buttons = (self.process_btn, self.cancel_btn, self.keep_btn, self.delete_btn)
        if ref.kind not in PR.KINDS:
            self.state_icon.set_icon("check-circle", "status-success")
            self.state_title.setText("No processing needed")
            self.state_detail.setText("Dynamic sessions are analysed from the raw recording when they are saved and "
                                      "keep no per-frame pictures – there is nothing to process or delete.")
            for b in buttons:
                b.setVisible(False)
            return
        info = self._info or manager.describe(ref.path, ref.kind)
        st = info.status
        has_data = st.state in ("processed", "partial")
        if info.collecting:
            icon, role, title, detail = "clock", "status-warning", "Being saved in Data Collection", info.collecting
        elif info.job == "running":
            done, total, text = info.progress
            icon, role, title = "refresh", "accent", "Processing…"
            caption = PR.progress_caption(done, total)
            detail = f"{text} · {caption}" if caption else text
        elif info.job == "queued":
            icon, role, title, detail = "clock", "accent", "Waiting to be processed", \
                f"Position {info.queue_position} in the queue"
        elif info.deleting:
            icon, role, title, detail = "trash", "status-danger", "Deleting the processed data…", ""
        elif info.cutting:                                  # v38.10: Settings -> Delete 1st 5 seconds
            icon, role, title, detail = "video", "accent", "Cutting the first 5 s of the eyes-open video…", \
                "It can be processed as soon as the video is cut (a few seconds)."
        elif st.state == "processed":
            icon, role = "check-circle", "status-success"
            title = "Processed · temporary" if st.temporary else "Processed · kept"
            detail = self._sizes_text()
            if st.temporary:
                detail += ("  ·  Deleted when you select another session or close the app – Keep permanently "
                           "to keep it.")
        elif st.state == "partial":
            icon, role, title = "alert", "status-warning", "Processing unfinished"
            detail = st.error or self._sizes_text()
        else:
            icon, role, title = "layers", "secondary", "Not processed"
            detail = self._sizes_text() if st.can_process else (st.reason or "")
        if (not st.can_delete) and has_data and st.reason and not info.job:
            detail = (detail + "  ·  " if detail else "") + "Delete not possible: " + st.reason
        self.state_icon.set_icon(icon, role)
        self.state_title.setText(title)
        self.state_detail.setText(detail)
        busy = bool(info.job or info.deleting or info.collecting or info.cutting)
        self.process_btn.setVisible(not busy)
        self.process_btn.setText("  Process again" if has_data else "  Process")
        self.process_btn.setEnabled(st.can_process)
        self.process_btn.setToolTip(st.reason if not st.can_process else
                                    ("Process this session again (its processed data is replaced)" if has_data else
                                     "Make the frames, COP / MAX pictures and the analysis of this session"))
        self.cancel_btn.setVisible(bool(info.job))
        self.keep_btn.setVisible((not busy and st.state == "processed" and st.temporary) or
                                 (bool(info.job) and info.temporary_job))
        self.delete_btn.setVisible(not busy and has_data)
        self.delete_btn.setEnabled(st.can_delete)
        self.delete_btn.setToolTip(st.reason if not st.can_delete else
                                   "Delete the frames, pictures and analysis. The raw recording, video and static "
                                   "image stay, so the session can be processed again.")

    def _sizes_text(self):
        sz = self._sizes
        if not sz or self.current is None:
            return ""
        kept = {"static": "static image, raw matrix",
                "postural": "raw recording" + (", videos" if sz["videos"] else ""),
                "spot_marching": "raw recording" + (", videos" if sz["videos"] else "") + ", baseline image",
                }.get(self.current.kind, "raw data")
        text = f"Kept files {PR.human_size(sz['kept'])} ({kept}, session details)"
        if sz["processed"]:
            text = f"Processed data {PR.human_size(sz['processed'])} · " + text[0].lower() + text[1:]
        return text

    def _load_sizes(self):
        ref = self.current
        if ref is None or ref.kind not in PR.KINDS:
            return
        self._sizes_token += 1
        token = self._sizes_token

        def done(sz):
            if token != self._sizes_token or self.current is None or _norm(self.current.path) != _norm(ref.path):
                return
            self._sizes = sz
            self._update_actions()

        self._sizes = None
        workers.run_task(PR.sizes, ref.path, ref.kind, on_done=done, owner=self)

    # ========================================================
    # ACTIONS
    # ========================================================

    def _process(self):
        ref = self.current
        if ref is None or ref.kind not in PR.KINDS:
            return
        st = PR.session_status(ref.path, ref.kind)
        if st.state == "processed" and not st.temporary:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Question)
            box.setWindowTitle("Process again")
            box.setText("Process this session again?")
            box.setInformativeText("Its processed data is made again from the raw recording and replaces the "
                                   "current one (Settings such as Remove background apply).")
            go = box.addButton("Process again", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is not go:
                return
        reason = self.app.processing.process(ref.path, ref.kind)
        if reason:
            self.app.toast(reason, "warning", duration=4000)

    def _cancel(self):
        if self.current is not None:
            self.app.processing.cancel(self.current.path)

    def _prioritize(self):
        if self.current is not None:
            self.app.processing.prioritize(self.current.path)

    def _keep(self):
        if self.current is not None:
            self.app.processing.keep(self.current.path)
            self.app.toast("This session's processed data is kept", "success", duration=2500)

    def _delete(self):
        ref = self.current
        if ref is None or ref.kind not in PR.KINDS:
            return
        st = PR.session_status(ref.path, ref.kind)
        if not st.can_delete:
            self.app.toast(st.reason or "Nothing to delete.", "warning", duration=4000)
            return
        if not st.temporary:
            size = f" (about {PR.human_size(self._sizes['processed'])})" if self._sizes else ""
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Delete processed data")
            box.setText(f"Delete the processed data of this session{size}?")
            box.setInformativeText("The frames, COP / MAX pictures and the analysis are deleted. The raw recording, "
                                   "the video and the static image stay, so the session can be processed again "
                                   "at any time.")
            go = box.addButton("Delete", QMessageBox.ButtonRole.DestructiveRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.setDefaultButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() is not go:
                return
        reason = self.app.processing.delete(ref.path, ref.kind)
        if reason:
            self.app.toast(reason, "warning", duration=4000)
