"""
ui/processing_manager.py  -  v38

The one place that processes and deletes processed session data (core/processing.py) for the whole app, so
the Data Processing page, Data Retrieval, Data Collection, Settings and the main window always agree on what
is happening to a session.

    process(path, kind)     queue a session; ONE session is processed at a time, on its own thread (a session asked
                            for on the Data Processing page goes before the sessions of a batch); permanent=True
                            keeps its processed data whatever Settings say (v38.2: a test processed right after it
                            was saved - Settings -> General -> Process each test right after it is saved)
    process_many(entries)   a batch (Settings -> Process all / Process multiple): queued after each other, processed
                            data always KEPT (a batch is not looked at, so "temporary" would make no sense);
                            one summary at the end; stops when the disk is almost full
    cancel(path)            stop a queued / running job (between two frames); its unfinished files are removed
    cancel_batch() / cancel_all()   the rest of the batch / every job
    prioritize(path)        a queued session goes next
    delete(path, kind)      delete the processed data (never raw recordings, videos or static images)
    keep(path)              keep temporarily processed data permanently
    release(path, kind)     the Data Processing page left this session: temporary data is deleted
    make_all_permanent()    Settings -> "Save processed data permanently" was switched on
    shutdown()              the app closes: stop the job, delete this app's temporary data
    startup_cleanup()       temporary data left behind by a crash / power cut is deleted
    delete_sessions(refs)   Settings -> delete the processed data of these / all (None) sessions
    cut_first_seconds(plans)  v38.10 Settings -> "Delete 1st 5 seconds": the first 5 s of the eyes-open Postural video
                            of every session without processed data that has no cut mark yet (core/eyes_open_cut.py),
                            one after the other in the background; cut_status() / cancel_cut() / cut_changed

Temporary or permanent (Settings -> Data Processing -> "Save processed data permanently"):
    on    processed data stays in the session folder until you delete it
    off   (default) it is made to be looked at in Data Processing and deleted again when you select another
          session there or close the app. Re-processing a session whose processed data is already kept
          permanently keeps the new data permanently too.

Progress (v38.2): a job's progress is (done, total, text) of its WHOLE run (core.processing.process_session:
every step the same share, never backwards, progress_caption -> "Step 3 of 6 · 41 %"); batch_line() /
delete_line() are what Settings -> Data Processing shows for a batch / a delete: "Processing session 3 of 12",
"Deleting processed data – session 3 of 12" with ONE bar for all of it.

Safety rules
    * a session that Data Collection is still recording / saving is never processed or deleted
    * a session is never processed and deleted at the same time (one operation per session)
    * deleting never removes anything that can't be made again (core.processing checks every delete)
    * temporary data is not deleted while a PDF report of that session is being created
    * v38.10: a session whose eyes-open video is being cut is not processed / deleted meanwhile, and a session that is
      being processed, deleted or recorded is not cut (it is skipped and named in the summary)
"""

import os
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from PySide6.QtCore import QObject, QTimer, Signal

import app_settings
from core import parallel
from core import processing as PR
from core import sessions as S
from ui import workers


def norm(path):
    return os.path.normcase(os.path.abspath(str(path))) if path else ""


KIND_TEXT = {"static": "Static", "postural": "Postural", "spot_marching": "Spot Marching", "dynamic": "Dynamic"}


def batch_line(info):
    """What Settings -> Data Processing shows for a batch (info = batch_status()), v38.2:
    {"text", "detail", "value", "maximum", "running"}. Running: "Processing session 3 of 12" and ONE bar for the
    whole batch - every session gets the same share and the one being processed fills its share step by step.
    Finished: what came of it."""
    total = max(1, int(info.get("total") or 0))
    maximum = total * PR.STEP_UNITS
    handled = info["done"] + len(info["failed"]) + info["cancelled"]
    if info["finished"]:
        text = f"Last batch: {info['done']} of {info['total']} processed"
        if info["failed"]:
            text += f" · {len(info['failed'])} failed"
        if info["cancelled"]:
            text += f" · {info['cancelled']} cancelled"
        return {"text": text, "detail": info.get("stopped") or "", "value": maximum, "maximum": maximum,
                "running": False}
    done, steps, _stage = info["progress"]
    position = min(total, handled + 1)
    part = 0.0
    if info["current"]:
        text = f"Processing session {position} of {total}"
        detail = f"Now: {info['current']}"
        caption = PR.progress_caption(done, steps)
        if caption:
            detail += f" · {caption}"
            part = min(1.0, done / steps)
    else:
        text = f"Session {position} of {total} is next"
        detail = "Waiting – another session is being processed first." if info.get("busy_other") else ""
    if info["failed"]:
        text += f" · {len(info['failed'])} failed"
    return {"text": text, "detail": detail, "value": min(maximum, int((handled + part) * PR.STEP_UNITS)),
            "maximum": maximum, "running": True}


def delete_line(done, total):
    """"Deleting processed data – session 3 of 12" for Settings -> Data Processing (done = sessions finished)."""
    if total <= 0:
        return "No session has processed data to delete."
    if done >= total:
        return f"Deleting processed data – {total} of {total} sessions done"
    return f"Deleting processed data – session {done + 1} of {total}"


def _disk_full(exc):
    """True if `exc` (or what caused it) is "no space left on the disk"."""
    seen = 0
    while exc is not None and seen < 6:
        if isinstance(exc, OSError) and (exc.errno == 28 or getattr(exc, "winerror", None) in (39, 112)):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


class Batch:
    """Sessions processed one after the other for Settings -> Process all / Process multiple."""

    def __init__(self):
        self.total = 0
        self.done = 0
        self.failed = []                   # [(label, message)]
        self.cancelled = 0
        self.kept = 0                      # temporary data that was kept instead of processed again
        self.stopped = ""                  # why the rest was dropped (disk almost full ...)
        self.started = time.monotonic()

    @property
    def handled(self):
        return self.done + len(self.failed) + self.cancelled

    @property
    def finished(self):
        return self.handled >= self.total


class Job:
    def __init__(self, path, kind, temporary, batch=None):
        self.id = uuid.uuid4().hex[:12]
        self.batch = batch
        self.path = path
        self.key = norm(path)
        self.kind = kind
        self.temporary = bool(temporary)
        self.cancel = threading.Event()
        self.state = "queued"              # queued | running
        self.progress = (0, 1, "Waiting for the session before it…")
        self.started = None
        self.after = None                  # "delete": delete the processed data once the job has stopped
        self._last_emit = 0.0
        self._act_emit = 0.0
        self._last_text = None

    @property
    def label(self):
        parts = os.path.normpath(self.path).split(os.sep)
        patient = parts[-3] if len(parts) >= 3 else ""
        return f"{patient} · {KIND_TEXT.get(self.kind, self.kind)} · {S.format_timestamp(os.path.basename(self.path))}"


@dataclass
class Info:
    """What a page needs to know about one session (see describe())."""
    status: PR.Status
    job: str = ""                  # "" | "queued" | "running"
    progress: tuple = (0, 1, "")
    queue_position: int = 0        # 1 = next
    temporary_job: bool = False
    deleting: bool = False
    collecting: str = ""           # why Data Collection still holds the session ("" = it doesn't)
    elapsed: float = 0.0
    extra: dict = field(default_factory=dict)
    cutting: bool = False          # v38.10: its eyes-open video is being cut (Delete 1st 5 seconds)

    @property
    def busy(self):
        return bool(self.job or self.deleting or self.collecting or self.cutting)


class ProcessingManager(QObject):
    changed = Signal(str)                    # normalised session path whose processed data / job state changed
    progress = Signal(str, int, int, str)    # normalised path, done, total, stage text
    activity = Signal(str)                   # one line for the status bar ("" = idle)
    batch_changed = Signal()                 # the batch got a new session / finished one / ended
    cut_changed = Signal()                   # v38.10: "Delete 1st 5 seconds" started / moved on / ended

    def __init__(self, app):
        super().__init__()
        self.app = app
        self._lock = threading.RLock()
        self._wake = threading.Condition(self._lock)
        self._queue = []
        self._current = None
        self._deleting = {}                  # key -> kind
        self._live_temp = {}                 # key -> (path, kind): temporary data made by this app, still alive
        self._closing = False
        self._thread = None
        self._delete_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="plantar-delete")
        self._waiting = {}                   # key -> (path, kind, quiet): a delete waiting for a PDF report to finish
        self._batch = None                   # the running (or last) Batch
        self._cutting = set()                # v38.10: keys whose eyes-open video is being cut right now
        self._cut = None                     # v38.10: the running (or last) "Delete 1st 5 seconds" run
        self._cut_thread = None
        self._retry = QTimer(self)
        self._retry.setInterval(1500)
        self._retry.timeout.connect(self._retry_waiting)

    # ========================================================
    # QUERIES (GUI thread)
    # ========================================================

    def permanent_mode(self):
        return bool(app_settings.get("save_processed_permanently", False))

    def _find(self, key):
        if self._current is not None and self._current.key == key:
            return self._current
        for job in self._queue:
            if job.key == key:
                return job
        return None

    def job_for(self, path):
        with self._lock:
            return self._find(norm(path))

    def is_deleting(self, path):
        with self._lock:
            return norm(path) in self._deleting

    def is_cutting(self, path):
        with self._lock:
            return norm(path) in self._cutting

    def running_job(self):
        with self._lock:
            return self._current

    def queued_count(self):
        with self._lock:
            return len(self._queue)

    def _collection_busy(self):
        collection = getattr(self.app, "collection", None)
        try:
            return set(collection.busy_paths()) if collection is not None else set()
        except Exception:
            return set()

    @staticmethod
    def _inside(key, other):
        return key == other or key.startswith(other + os.sep) or other.startswith(key + os.sep)

    def collecting_reason(self, path, busy=None):
        key = norm(path)
        busy = self._collection_busy() if busy is None else busy
        if any(self._inside(key, b) for b in busy):
            return "Data Collection is still recording or saving this session."
        return ""

    def describe(self, path, kind):
        """Info about one session: processed state (core.processing) + what this app is doing with it."""
        key = norm(path)
        status = PR.session_status(path, kind)
        info = Info(status=status, collecting=self.collecting_reason(path) if kind in PR.KINDS else "")
        with self._lock:
            job = self._find(key)
            info.deleting = key in self._deleting or key in self._waiting
            info.cutting = key in self._cutting
            if job is not None:
                info.job = job.state
                info.progress = job.progress
                info.temporary_job = job.temporary
                info.elapsed = time.monotonic() - job.started if job.started else 0.0
                if job.state == "queued":
                    info.queue_position = self._queue.index(job) + 1
        return info

    def quick_state(self, path, kind):
        """Status dot of a session in the lists: core.processing.quick_state + running / queued / deleting."""
        key = norm(path)
        with self._lock:
            job = self._find(key)
            if job is not None:
                return job.state
            if key in self._deleting or key in self._waiting:
                return "deleting"
        return PR.quick_state(path, kind)

    def overlay_state(self, key, state):
        """`state` (from a background scan) with this app's live jobs / deletes on top."""
        with self._lock:
            job = self._find(key)
            if job is not None:
                return job.state
            if key in self._deleting or key in self._waiting:
                return "deleting"
        return state

    # ========================================================
    # PROCESS / CANCEL
    # ========================================================

    @staticmethod
    def prewarm():
        """v38.9: start the worker processes in the background (no-op when they run) - Data Processing is opened or a
        session is queued, so the first frames do not wait for them."""
        try:
            from core import parallel
            parallel.prewarm()
        except Exception:
            pass

    def process(self, path, kind, priority=True, permanent=False):
        """Queue `path` for processing (priority: before the sessions of a batch). Returns "" or the reason it
        can't be processed now. permanent=True keeps its processed data whatever Settings say (v38.2: a test that is
        processed right after it was saved)."""
        if kind not in PR.KINDS:
            return "Dynamic sessions need no processing."
        key = norm(path)
        reason = self.collecting_reason(path)
        if reason:
            return reason
        status = PR.session_status(path, kind)
        if not status.can_process:
            return status.reason or "This session can't be processed."
        # Re-processing data that is kept permanently keeps it permanent; otherwise Settings decide.
        keep = (not status.temporary) and status.state in ("processed", "partial") and \
            bool(PR.processed_entries(path, kind))
        temporary = not (permanent or self.permanent_mode() or keep)
        with self._lock:
            if self._closing:
                return "The app is closing."
            if key in self._deleting or key in self._waiting:
                return "The processed data of this session is being deleted - try again in a moment."
            if key in self._cutting:
                return "The first 5 s of this session's eyes-open video are being cut - try again in a moment."
            already = self._find(key) is not None
            if not already:
                job = Job(path, kind, temporary)
                if priority:
                    self._queue.insert(self._first_batch_index(), job)
                else:
                    self._queue.append(job)
                if temporary:
                    self._live_temp[key] = (path, kind)
                self._ensure_thread()
                self._wake.notify_all()
        if already:
            if permanent:
                self.keep(path)                       # already queued / running: keep what it makes
            return ""
        self.prewarm()
        self._changed(key)
        self._post_activity()
        return ""

    def _first_batch_index(self):
        """Queue index of the first job of a batch (lock held) - interactive requests go before it."""
        return next((i for i, j in enumerate(self._queue) if j.batch is not None), len(self._queue))

    def prioritize(self, path):
        """A waiting session goes next (after the running one)."""
        key = norm(path)
        with self._lock:
            job = self._find(key)
            if job is None or job.state != "queued":
                return
            self._queue.remove(job)
            self._queue.insert(0, job)
        self._changed(key)
        self._post_activity()

    # ---------------- batches
    def process_many(self, entries):
        """Queue several sessions (core.processing.survey entries, or SessionRefs) as ONE batch, after any running
        work. Their processed data is kept permanently; temporary data that is already there is simply kept.
        Returns {"queued": n, "kept": n, "skipped": [(ref, reason)]}."""
        busy = self._collection_busy()
        queued, kept, skipped = [], 0, []
        for entry in entries:
            ref = entry["ref"] if isinstance(entry, dict) else entry
            if ref.kind not in PR.KINDS:
                skipped.append((ref, "Dynamic sessions need no processing"))
                continue
            key = norm(ref.path)
            if any(self._inside(key, b) for b in busy):
                skipped.append((ref, "still being recorded / saved in Data Collection"))
                continue
            with self._lock:
                job = self._find(key)
                deleting = key in self._deleting or key in self._waiting
                cutting = key in self._cutting
                if job is not None:
                    job.temporary = False                 # already queued / running: keep what it makes
                    self._live_temp.pop(key, None)
            if job is not None:
                skipped.append((ref, "already being processed (it will be kept)"))
                continue
            if deleting:
                skipped.append((ref, "its processed data is being deleted"))
                continue
            if cutting:
                skipped.append((ref, "its eyes-open video is being cut (Delete 1st 5 seconds)"))
                continue
            st = PR.session_status(ref.path, ref.kind)
            eligible, text = PR.batch_plan(st, "process")
            if not eligible:
                skipped.append((ref, text))
            elif st.state == "processed":                 # temporary data: keep it instead of making it again
                self.keep(ref.path)
                kept += 1
            else:
                queued.append(ref)
        with self._lock:
            if queued:
                if self._batch is None or self._batch.finished:
                    self._batch = Batch()
                batch = self._batch
                batch.total += len(queued)
                for ref in queued:
                    self._queue.append(Job(ref.path, ref.kind, False, batch))
                self._ensure_thread()
                self._wake.notify_all()
            if kept and self._batch is not None and not self._batch.finished:
                self._batch.kept += kept
        for ref in queued:
            self._changed(norm(ref.path))
        self._post_activity()
        self.batch_changed.emit()
        return {"queued": len(queued), "kept": kept, "skipped": skipped}

    def batch_status(self):
        """The running (or last) batch: {"total", "done", "failed", "cancelled", "kept", "finished", "stopped",
        "current": label or "", "progress": (done, total, text)} or None."""
        with self._lock:
            b = self._batch
            if b is None:
                return None
            cur = self._current if (self._current is not None and self._current.batch is b) else None
            return {"total": b.total, "done": b.done, "failed": list(b.failed), "cancelled": b.cancelled,
                    "kept": b.kept, "finished": b.finished, "stopped": b.stopped, "handled": b.handled,
                    "current": cur.label if cur else "", "progress": cur.progress if cur else (0, 1, ""),
                    "busy_other": cur is None and self._current is not None,
                    "elapsed": time.monotonic() - b.started}

    def _drop_queued(self, job):
        """Remove a queued job (lock held); a batch job counts as cancelled. Returns its batch if that ended."""
        self._queue.remove(job)
        if job.batch is not None:
            job.batch.cancelled += 1
            return job.batch if job.batch.finished else None
        return None

    def cancel_batch(self, reason=""):
        """Drop the waiting sessions of the batch and stop the one being processed (its files are removed)."""
        with self._lock:
            batch = self._batch
            if batch is None or batch.finished:
                return 0
            dropped = [j for j in self._queue if j.batch is batch]
            ended = None
            for job in dropped:
                ended = self._drop_queued(job) or ended
            if reason and not batch.stopped:
                batch.stopped = reason
            cur = self._current
            if cur is not None and cur.batch is batch:
                cur.cancel.set()
                cur.progress = (0, 1, "Cancelling…")
        for job in dropped:
            self._changed(job.key)
        if cur is not None and cur.batch is batch:
            self._changed(cur.key)
        self._post_activity()
        self.batch_changed.emit()
        if ended is not None:
            self._batch_finished(ended)
        return len(dropped)

    def cancel_all(self):
        """Stop every job (batch or not)."""
        self.cancel_batch()
        with self._lock:
            paths = [j.path for j in self._queue] + ([self._current.path] if self._current else [])
        for path in paths:
            self.cancel(path)

    def cancel(self, path):
        key = norm(path)
        with self._lock:
            job = self._find(key)
            if job is None:
                return
            ended = None
            if job.state == "queued":
                ended = self._drop_queued(job)
                if job.temporary and self._live_temp.get(key):
                    if not PR.is_temporary(path):
                        self._live_temp.pop(key, None)
            else:
                job.cancel.set()
                job.progress = (0, 1, "Cancelling…")
        self._changed(key)
        self._post_activity()
        if job.batch is not None:
            self.batch_changed.emit()
        if ended is not None:
            self._batch_finished(ended)

    def _ensure_thread(self):
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._loop, name="plantar-processing", daemon=True)
            self._thread.start()

    def _loop(self):
        while True:
            with self._lock:
                while not self._queue and not self._closing:
                    self._wake.wait(timeout=1.0)
                if self._closing:
                    return
                job = self._queue.pop(0)
                job.state = "running"
                job.started = time.monotonic()
                job.progress = (0, 1, "Starting…")
                self._current = job
            self._post_changed(job.key)
            self._post_activity()
            outcome, message = "done", ""
            low = self._low_disk(job)
            if low:                                   # a batch must not fill the disk: stop it here
                outcome, message = "cancelled", low
            else:
                try:
                    PR.process_session(job.path, job.kind, temporary=job.temporary, job_id=job.id,
                                       progress=lambda d, t, text, j=job: self._on_progress(j, d, t, text),
                                       cancel=job.cancel)
                except parallel.Cancelled:
                    outcome = "cancelled"
                except Exception as exc:
                    outcome, message = "failed", (str(exc) or type(exc).__name__)
                    traceback.print_exc()
                    if _disk_full(exc):
                        low = "The disk is full."
                self._after_job(job, outcome)
            ended, dropped = None, []
            with self._lock:
                self._current = None
                if job.batch is not None:
                    b = job.batch
                    if outcome == "done":
                        b.done += 1
                    elif outcome == "failed":
                        b.failed.append((job.label, message))
                    else:
                        b.cancelled += 1
                    if low:                           # the disk is (almost) full: drop the rest of the batch now
                        b.stopped = b.stopped or f"{low} Processing stopped – free some space and run it again."
                        dropped = [j for j in self._queue if j.batch is b]
                        for other in dropped:
                            self._drop_queued(other)
                    if b.finished:
                        ended = b
            self._post_changed(job.key)
            for other in dropped:
                self._post_changed(other.key)
            self._post_activity()
            workers.on_ui(self._job_finished, job, outcome, message)
            if job.batch is not None:
                workers.on_ui(self.batch_changed.emit)
                if ended is not None:
                    workers.on_ui(self._batch_finished, ended)

    def _low_disk(self, job):
        """"" or why a batch job must not start: less free space than it needs plus a reserve."""
        if job.batch is None:
            return ""
        free = PR.free_space(job.path)
        need = PR.estimate_processed_bytes(job.path, job.kind)
        if free is not None and free < need + 500 * 1024 * 1024:
            return (f"Only {PR.human_size(free)} is free on the disk (this session needs about "
                    f"{PR.human_size(need)} plus a reserve).")
        return ""

    def _after_job(self, job, outcome):
        """Housekeeping on the processing thread once a job has stopped."""
        try:
            state = PR.read_state(job.path) or {}
            wrote = state.get("job") == job.id          # the job got past "remove the previous data"
            if outcome == "done" and wrote and bool(state.get("temporary")) != job.temporary:
                PR.write_state(job.path, temporary=job.temporary)     # Keep pressed while it was running
            remove = (job.after == "delete"
                      or (wrote and outcome == "cancelled")
                      or (wrote and outcome == "failed" and job.temporary))
            if remove:
                with self._lock:
                    self._deleting[job.key] = job.kind
                try:
                    PR.delete_processed(job.path, job.kind, check=True)
                finally:
                    with self._lock:
                        self._deleting.pop(job.key, None)
            if remove or outcome != "done" or not job.temporary:
                with self._lock:
                    if not PR.is_temporary(job.path):
                        self._live_temp.pop(job.key, None)
        except Exception:
            traceback.print_exc()

    def _on_progress(self, job, done, total, text):
        job.progress = (int(done), int(max(total, 1)), str(text or ""))
        now = time.monotonic()
        new_stage = text != job._last_text
        if new_stage or now - job._last_emit >= 0.12 or done >= total:
            job._last_text, job._last_emit = text, now
            workers.on_ui(self.progress.emit, job.key, int(done), int(max(total, 1)), str(text or ""))
            if new_stage or now - job._act_emit >= 0.5:
                job._act_emit = now
                self._post_activity()

    def _job_finished(self, job, outcome, message):
        if self._closing:
            return
        if outcome == "done":
            # Cloud backup is re-synced after processing so that derived frames, COP/MAX pictures and analysis
            # files are included (1.1: batch jobs too; temporary processed data is left out by the uploader).
            self.app.sync_cloud_session(job.path, "processing")
        if job.batch is not None:                    # one summary at the end of the batch instead
            if outcome == "done":
                self.app.set_status(f"Processed: {job.label}", "success")
            elif outcome == "failed":
                self.app.set_status(f"Processing failed: {job.label}: {message}", "error")
            return
        page = getattr(self.app, "processing_page", None)
        shown = page is not None and page.current is not None and norm(page.current.path) == job.key \
            and self.app.stack.currentWidget() is page
        if outcome == "done" and not shown:
            self.app.toast("Session processed", "success", detail=job.label,
                           actions=[("Open", lambda p=job.path: self.app.show_processing(p))])
        elif outcome == "failed":
            self.app.toast("Processing failed", "error", detail=f"{job.label}\n{message}", duration=9000,
                           actions=[("Open", lambda p=job.path: self.app.show_processing(p))])
        if outcome == "done":
            self.app.set_status(f"Processed: {job.label}", "success")
        elif outcome == "failed":
            self.app.set_status(f"Processing failed: {message}", "error")

    def _batch_finished(self, batch):
        """GUI thread: one toast for the whole batch."""
        self.batch_changed.emit()
        if self._closing or getattr(batch, "_reported", False):
            return
        batch._reported = True
        parts = [f"{batch.done} processed"]
        if batch.kept:
            parts.append(f"{batch.kept} kept")
        if batch.failed:
            parts.append(f"{len(batch.failed)} failed")
        if batch.cancelled:
            parts.append(f"{batch.cancelled} cancelled")
        detail = " · ".join(parts)
        if batch.failed:
            detail += "\nFailed: " + "; ".join(f"{label} ({msg[:80]})" for label, msg in batch.failed[:3])
            if len(batch.failed) > 3:
                detail += f"; +{len(batch.failed) - 3} more"
        if batch.stopped:
            detail += "\n" + batch.stopped
        kind = "error" if batch.stopped or (batch.failed and not batch.done) else (
            "warning" if batch.failed or batch.cancelled else "success")
        self.app.toast("Batch processing finished", kind, detail=detail, duration=12000,
                       actions=[("Open Data Processing", lambda: self.app.show_processing())])
        self.app.set_status(f"Batch processing finished: {detail.splitlines()[0]}", "success" if kind == "success" else "warning")

    # ========================================================
    # DELETE / KEEP / RELEASE
    # ========================================================

    def delete(self, path, kind, on_done=None):
        """Delete the processed data of a session (asked by the user). A running job is stopped first."""
        if kind not in PR.KINDS:
            return "Dynamic sessions have no processed data."
        key = norm(path)
        reason = self.collecting_reason(path)
        if reason:
            return reason
        if self.is_cutting(path):
            return "The first 5 s of this session's eyes-open video are being cut - try again in a moment."
        ended = None
        with self._lock:
            job = self._find(key)
            if job is not None and job.state == "queued":
                ended = self._drop_queued(job)
                job = None
            if job is not None:                       # running: stop it, delete once it has stopped
                job.after = "delete"
                job.cancel.set()
                job.progress = (0, 1, "Stopping, then deleting…")
                running = True
            else:
                running = False
        if ended is not None:
            self._batch_finished(ended)
        if running:
            self._changed(key)
            return ""
        self._delete_async(path, kind, quiet=False, on_done=on_done)
        return ""

    def keep(self, path):
        """Keep temporarily processed data permanently."""
        key = norm(path)
        with self._lock:
            job = self._find(key)
            if job is not None:
                job.temporary = False
            self._live_temp.pop(key, None)
            if key in self._waiting and self._waiting[key][2]:      # a pending "you left it" delete
                self._waiting.pop(key, None)
        try:
            PR.set_permanent(path)
        except OSError:
            pass
        self._changed(key)
        if job is None:                               # 1.1: the kept processed data goes to Google Drive now
            self.app.sync_cloud_session(path, "processed data kept")

    def make_all_permanent(self):
        """Settings -> "Save processed data permanently" switched on: what is temporary now is kept too."""
        with self._lock:
            jobs = ([self._current] if self._current else []) + list(self._queue)
            for job in jobs:
                job.temporary = False
            live = dict(self._live_temp)
            self._live_temp.clear()
            for key, (path, kind, quiet) in list(self._waiting.items()):
                if quiet:                                           # left, but still there: keep it too
                    self._waiting.pop(key, None)
                    live[key] = (path, kind)
        for key, (path, _kind) in live.items():
            try:
                PR.set_permanent(path)
            except OSError:
                pass
            self._changed(key)
            self.app.sync_cloud_session(path, "processed data kept")      # 1.1
        for job in jobs:
            self._changed(job.key)

    def release(self, path, kind):
        """The Data Processing page no longer shows `path`: temporary data (and a temporary job) goes."""
        if kind not in PR.KINDS or not path:
            return
        key = norm(path)
        with self._lock:
            job = self._find(key)
            if job is not None:
                if not job.temporary:
                    return                            # a permanent job keeps running
                if job.state == "queued":
                    self._queue.remove(job)
                    removed_queued = True
                else:
                    job.after = "delete"
                    job.cancel.set()
                    job.progress = (0, 1, "Cancelled - removing the temporary data…")
                    removed_queued = False
            else:
                removed_queued = None
        if job is not None:
            if removed_queued and not PR.is_temporary(path):
                with self._lock:
                    self._live_temp.pop(key, None)
            self._changed(key)
            self._post_activity()
            if not removed_queued:
                return
        if not PR.left_over_temporary(path):
            return                                    # kept permanently, nothing there, or another app's
        self._delete_async(path, kind, quiet=True)

    def reselect(self, path):
        """The Data Processing page shows `path` again: a "you left it" delete still waiting for a PDF report is
        dropped (the session is being looked at again)."""
        key = norm(path)
        if key in self._waiting and self._waiting[key][2]:
            self._waiting.pop(key, None)
            QTimer.singleShot(0, lambda: self._changed(key))

    def _report_running(self, key):
        try:
            from ui import report_dialog
            running = report_dialog.running_report_paths()
        except Exception:
            return False
        return any(self._inside(key, norm(p)) for p in running)

    def _retry_waiting(self):
        for key, (path, kind, quiet) in list(self._waiting.items()):
            if not self._report_running(key):
                self._waiting.pop(key, None)
                self._delete_async(path, kind, quiet=quiet)
        if not self._waiting:
            self._retry.stop()

    def _delete_async(self, path, kind, quiet=True, on_done=None, attempt=0):
        key = norm(path)
        if self._report_running(key):                 # a PDF report still reads these files: delete after it
            if not quiet and key not in self._waiting:
                self.app.toast("A PDF report of this session is being created – its processed data is deleted "
                               "as soon as the report is finished.", "info", duration=4000)
            self._waiting[key] = (path, kind, quiet)
            self._retry.start()
            self._changed(key)
            return
        with self._lock:
            if key in self._deleting:
                return
            self._deleting[key] = kind
        self._changed(key)

        def work():
            return PR.delete_processed(path, kind, check=True)

        def finish(result, error=None):
            with self._lock:
                self._deleting.pop(key, None)
                if error is None and not result[1] and not PR.is_temporary(path):
                    self._live_temp.pop(key, None)
            self._changed(key)
            if error is not None:
                if not quiet:
                    self.app.toast("Could not delete the processed data", "error", detail=error, duration=9000)
                if on_done:
                    on_done(False, error)
                return
            freed, failed = result
            if failed and attempt < 3:                # a file still open somewhere (Windows): try again soon
                QTimer.singleShot(2500, lambda: self._delete_async(path, kind, quiet, on_done, attempt + 1))
                return
            if not quiet:
                text = f"Freed {PR.human_size(freed)}"
                if failed:
                    text += f" · {len(failed)} file(s) could not be deleted (in use?)"
                self.app.toast("Processed data deleted", "success" if not failed else "warning", detail=text)
                self.app.set_status(f"Processed data deleted ({PR.human_size(freed)} freed).", "success")
            if on_done:
                on_done(not failed, None)

        self._submit(work, lambda r: finish(r), lambda e: finish(None, e))

    def _submit(self, fn, on_done, on_error):
        def job():
            try:
                result = fn()
            except Exception as exc:
                traceback.print_exc()
                workers.on_ui(on_error, str(exc) or type(exc).__name__)
                return
            workers.on_ui(on_done, result)
        try:
            self._delete_pool.submit(job)
        except RuntimeError:                           # pool already shut down (closing)
            pass

    # ========================================================
    # MANY SESSIONS
    # ========================================================

    def startup_cleanup(self, base_directory):
        """Delete temporary processed data that a crash / power cut left behind (background)."""
        def work():
            freed = 0
            for ref in PR.iter_sessions(base_directory):
                if ref.kind not in PR.KINDS:
                    continue
                key = norm(ref.path)
                with self._lock:
                    live = set(self._live_temp)
                if not PR.left_over_temporary(ref.path, live_paths=live):
                    continue
                with self._lock:
                    if self._find(key) is not None or key in self._deleting or key in self._live_temp:
                        continue
                    self._deleting[key] = ref.kind
                self._post_changed(key)
                try:
                    freed += PR.delete_processed(ref.path, ref.kind, check=True)[0]
                except Exception:
                    traceback.print_exc()
                finally:
                    with self._lock:
                        self._deleting.pop(key, None)
                    self._post_changed(key)
            return freed

        self._submit(work, lambda freed: freed and self.app.set_status(
            f"Removed {PR.human_size(freed)} of temporary processed data left from the last run.", "idle"),
            lambda _e: None)

    def delete_all(self, on_progress=None, on_done=None):
        self.delete_sessions(None, on_progress=on_progress, on_done=on_done)

    def delete_sessions(self, refs=None, on_progress=None, on_done=None):
        """Delete the processed data of these sessions (None = every session) where it is allowed (Settings).
        Background; callbacks on the GUI thread: on_progress(done, total) - done of the `total` sessions that HAVE
        processed data are finished (v38.2: "session 3 of 12"; (0, total) first) - and on_done(sessions, bytes freed,
        [(session, reason)])."""
        base = self.app.settings.get("base_directory")
        busy = self._collection_busy()
        chosen = None if refs is None else [r["ref"] if isinstance(r, dict) else r for r in refs]

        def work():
            refs = chosen if chosen is not None else list(PR.iter_sessions(base))
            refs = [r for r in refs if r.kind in PR.KINDS and PR.processed_entries(r.path, r.kind)]
            total = len(refs)
            if on_progress:
                workers.on_ui(on_progress, 0, total)
            count, freed, skipped = 0, 0, []
            for i, ref in enumerate(refs, 1):
                key = norm(ref.path)
                if PR.processed_entries(ref.path, ref.kind):
                    with self._lock:
                        in_use = self._find(key) is not None or key in self._deleting or key in self._waiting or \
                            key in self._cutting or any(self._inside(key, b) for b in busy)
                        if not in_use:
                            self._deleting[key] = ref.kind
                    if in_use:
                        skipped.append((ref, "in use (being processed, deleted or recorded)"))
                    else:
                        self._post_changed(key)
                        try:
                            f, failed = PR.delete_processed(ref.path, ref.kind, check=True)
                            freed += f
                            count += 1
                            if failed:
                                skipped.append((ref, f"{len(failed)} file(s) could not be deleted"))
                        except ValueError as exc:
                            skipped.append((ref, str(exc)))
                        except Exception as exc:
                            skipped.append((ref, str(exc) or type(exc).__name__))
                        finally:
                            with self._lock:
                                self._deleting.pop(key, None)
                                if not PR.is_temporary(ref.path):
                                    self._live_temp.pop(key, None)
                            self._post_changed(key)
                if on_progress:
                    workers.on_ui(on_progress, i, total)
            return count, freed, skipped

        def done(result):
            if on_done:
                on_done(*result)

        self._submit(work, done, lambda e: on_done and on_done(0, 0, [(None, e)]))

    # ========================================================
    # v38.10: DELETE 1ST 5 SECONDS (Settings -> Data Processing)
    # ========================================================

    def _collection_busy_now(self):
        """_collection_busy() for a worker thread: None when it can't be read (then nothing is cut)."""
        collection = getattr(self.app, "collection", None)
        if collection is None or not hasattr(collection, "busy_paths"):
            return set()
        for _attempt in range(5):
            try:
                return set(collection.busy_paths())
            except RuntimeError:                   # the GUI changed it during the copy: read it again
                time.sleep(0.01)
            except Exception:
                return None
        return None

    def cut_first_seconds(self, plans):
        """Cut the first 5 s of the eyes-open Postural video of these sessions (core.eyes_open_cut.survey - only the
        eligible ones: no processed data, no cut mark yet) one after the other, in the background. Returns "" or why
        it doesn't start. cut_status() / cut_changed follow it; one toast with the stats at the end."""
        from core import eyes_open_cut as CUT
        todo = [p for p in plans if p.eligible]
        with self._lock:
            if self._closing:
                return "The app is closing."
            if self._cut is not None and self._cut["running"]:
                return "The first 5 s are being cut already."
            if not todo:
                return "There is no video to cut."
            run = {"running": True, "total": len(todo), "handled": 0, "part": 0.0, "current": "", "summary": None,
                   "cancel": threading.Event(), "started": time.monotonic(), "emitted": 0.0}
            self._cut = run

        def claim(plan):
            key = norm(plan.ref.path)
            busy = self._collection_busy_now()
            with self._lock:
                if self._closing:
                    return "the app is closing"
                if busy is None or any(self._inside(key, b) for b in busy):
                    return "still being recorded / saved in Data Collection"
                if self._find(key) is not None:
                    return "being processed right now"
                if key in self._deleting or key in self._waiting:
                    return "its processed data is being deleted"
                self._cutting.add(key)
            self._post_changed(key)
            return ""

        def release(plan):
            key = norm(plan.ref.path)
            with self._lock:
                self._cutting.discard(key)
            self._post_changed(key)

        def progress(handled, total, part, label):
            with self._lock:
                new_video = handled != run["handled"] or label != run["current"]
                run["handled"], run["part"], run["current"] = handled, part, label
                now = time.monotonic()
                if not (new_video or now - run["emitted"] >= 0.15):
                    return
                run["emitted"] = now
            workers.on_ui(self.cut_changed.emit)
            self._post_activity()

        def work():
            try:
                summary = CUT.cut_many(plans, progress=progress, cancel=run["cancel"], claim=claim, release=release)
            except Exception as exc:                  # should not happen - cut_many reports every session itself
                traceback.print_exc()
                summary = {"total": len(todo), "cut": [], "skipped": [], "failed": [("all", str(exc))],
                           "cancelled": 0, "found": CUT.plan_counts(plans), "seconds_removed": 0.0,
                           "bytes_before": 0, "bytes_after": 0, "elapsed": time.monotonic() - run["started"]}
            with self._lock:
                run["running"] = False
                run["summary"] = summary
                run["handled"], run["part"], run["current"] = run["total"], 0.0, ""
            self._post_activity()
            workers.on_ui(self._cut_finished, summary)

        self._cut_thread = threading.Thread(target=work, name="plantar-cut-5s", daemon=True)
        self._cut_thread.start()
        self.cut_changed.emit()
        self._post_activity()
        return ""

    def cut_status(self):
        """The running (or last) "Delete 1st 5 seconds": {"running", "total", "handled", "part", "current",
        "summary" (core.eyes_open_cut.cut_many, once it ended), "elapsed", "cancelling"} or None."""
        with self._lock:
            run = self._cut
            if run is None:
                return None
            out = {k: run[k] for k in ("running", "total", "handled", "part", "current", "summary")}
            out["elapsed"] = time.monotonic() - run["started"]
            out["cancelling"] = run["running"] and run["cancel"].is_set()
            return out

    def cancel_cut(self):
        """Stop "Delete 1st 5 seconds": the video being cut is left as it was, the rest are not started."""
        with self._lock:
            run = self._cut
            if run is None or not run["running"] or run["cancel"].is_set():
                return False
            run["cancel"].set()
        self.cut_changed.emit()
        return True

    def _cut_finished(self, summary):
        """GUI thread: one toast with the stats of the whole run."""
        from core import eyes_open_cut as CUT
        self.cut_changed.emit()
        if self._closing:
            return
        head, lines = CUT.summary_lines(summary)
        problems = summary.get("failed") or summary.get("skipped")
        kind = "success" if summary.get("cut") and not problems else ("warning" if summary.get("cut") or problems
                                                                      or summary.get("cancelled") else "info")
        self.app.toast("First 5 s deleted" if summary.get("cut") else "Delete 1st 5 seconds", kind,
                       detail="\n".join([head] + lines), duration=12000)
        self.app.set_status(f"Delete 1st 5 seconds: {head}", "success" if kind == "success" else "warning")

    # ========================================================
    # CLOSE
    # ========================================================

    def shutdown(self, wait=8.0):
        """The app closes: stop the running job, then delete the temporary data this app made."""
        with self._lock:
            self._closing = True
            self._queue.clear()
            job = self._current
            if job is not None:
                if job.temporary:
                    job.after = "delete"
                job.cancel.set()
            if self._cut is not None and self._cut["running"]:
                self._cut["cancel"].set()             # v38.10: the video being cut stays as it was
            self._wake.notify_all()
        deadline = time.monotonic() + max(0.0, wait)
        cut_thread = self._cut_thread
        if cut_thread is not None and cut_thread.is_alive():
            cut_thread.join(max(0.0, min(5.0, deadline - time.monotonic())))
        while time.monotonic() < deadline:
            with self._lock:
                if self._current is None:
                    break
            time.sleep(0.05)
        with self._lock:
            live = dict(self._live_temp)
            live.update({k: (p, kd) for k, (p, kd, _q) in self._waiting.items()})
        for key, (path, kind) in live.items():
            try:
                if PR.left_over_temporary(path):
                    PR.delete_processed(path, kind, check=True)
            except Exception:
                traceback.print_exc()
        self._retry.stop()
        try:
            self._delete_pool.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    # ========================================================
    # SIGNALS
    # ========================================================

    def _changed(self, key):
        """Emit changed(key) now (GUI thread)."""
        self.changed.emit(key)

    def _post_changed(self, key):
        """Emit changed(key) on the GUI thread (from any thread)."""
        workers.on_ui(self.changed.emit, key)

    def activity_text(self):
        with self._lock:
            job = self._current
            queued = len(self._queue)
            batch = self._batch if (self._batch is not None and not self._batch.finished) else None
            cut = dict(self._cut) if (self._cut is not None and self._cut["running"]) else None
        cutting = ""
        if cut is not None:                           # v38.10: Delete 1st 5 seconds
            position = min(cut["total"], cut["handled"] + 1)
            cutting = f"Cutting the first 5 s · video {position} of {cut['total']} · {int(100 * cut['part'])} %"
        if job is None:
            text = f"{queued} session(s) waiting to be processed" if queued else ""
            return " · ".join(t for t in (cutting, text) if t)
        done, total, text = job.progress
        pct = f" · {int(100 * done / total)} %" if total > 1 else ""
        if batch is not None and job.batch is batch:
            text = f"Processing {batch.handled + 1} of {batch.total} · {job.label}{pct}"
        else:
            more = f" · {queued} waiting" if queued else ""
            text = f"Processing {job.label}{pct}{more}"
        return text + (f" · cutting the first 5 s ({cut['handled'] + 1} of {cut['total']})" if cut else "")

    def _post_activity(self):
        if threading.current_thread() is threading.main_thread():
            self.activity.emit(self.activity_text())
        else:
            workers.on_ui(lambda: self.activity.emit(self.activity_text()))
