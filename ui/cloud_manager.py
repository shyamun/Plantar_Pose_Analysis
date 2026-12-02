"""
ui/cloud_manager.py - automatic Google Drive upload of finished sessions (one object, owned by the main window).

    request(path, reason)    a session was saved / processed / got its camera clips or pose results: upload it
    retry_failed()           upload again every session whose upload failed
    upload_all()             every session of the data folder (a first backup)
    reload()                 Settings -> Cloud Storage was saved / connected / disconnected

Rules
    * Automatic uploads need Settings -> Cloud Storage to be complete (email, Drive folder, connected) and
      "Upload every finished test automatically" on. Retry and Upload all work with it off too.
    * One session at a time, in a background thread: the window and the tests never wait for Google Drive.
    * A session is uploaded only while nothing writes to it - not while Data Collection records or saves it,
      while Data Processing works on it, while its camera clips are moved in. Its temporary processed data (deleted
      when you leave it) and the pose results of a clip that is being analysed are left out, and files written in
      the last few seconds wait too; the session is simply tried again a little later.
    * A failed upload is kept (per Windows user, core/cloud_storage.SyncState) and written to cloud_sync.log; it is
      listed in Settings -> Cloud Storage and in the status bar. Network problems are retried by themselves after
      1, 5 and 15 minutes (and at the next start); anything else waits for Retry failed uploads.
    * Nothing local is ever changed: a cloud problem never touches a test or its files.
"""
import os
import threading
import time
from collections import namedtuple
from datetime import datetime

from PySide6.QtCore import QObject, QTimer, Signal

from core import cloud_storage as CS

Item = namedtuple("Item", "key path reason manual")
AUTO_RETRY_S = (60, 300, 900)
BUSY_WAIT_S = 10.0


def norm(path):
    return os.path.normcase(os.path.abspath(path)) if path else ""


def _inside(key, other):
    return key == other or key.startswith(other + os.sep) or other.startswith(key + os.sep)


class CloudSyncManager(QObject):
    activity = Signal(str, str)                 # status-bar text, badge kind ("" = hide)
    changed = Signal()                          # the queue / a session's upload state changed
    _result = Signal(object)                    # worker -> GUI thread
    _progress = Signal(str, int, int, str)

    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.log_path = CS.setup_log()
        self.cfg = CS.load_config()
        self.state = CS.SyncState()
        self._queue = []
        self._running = None
        self._again = set()
        self._not_before = {}
        self._cancel = threading.Event()
        self._thread = None
        self._closing = False
        self._toasted = set()
        self.account = ""
        self.last_message = ""
        self._result.connect(self._on_result)
        self._progress.connect(self._on_progress)
        self._timer = QTimer(self)
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._dispatch)
        self._timer.start()
        self.reload(requeue=False)
        self._requeue_saved()

    # ---------------------------------------------------------------- configuration
    def reload(self, requeue=True):
        """Read the per-user configuration and the stored account again (after Settings changed them)."""
        self.cfg = CS.load_config()
        try:
            self.account = CS.stored_account() if CS.libraries_present() else ""
        except Exception:
            self.account = ""
        if requeue and self.ready():
            self.retry_failed(quiet=True)
        self.changed.emit()
        self._announce()

    def client_ready(self):
        try:
            CS.load_client_config()
            return True
        except CS.CloudError:
            return False

    def connected(self):
        return bool(self.account) and CS.same_account(self.account, self.cfg.get("email"))

    def ready(self):
        """Everything an upload needs: libraries, the developer's client, a connected account, a folder."""
        return CS.libraries_present() and self.client_ready() and self.connected() and CS.configured(self.cfg)

    def auto_enabled(self):
        return bool(self.cfg.get("auto_upload", True)) and CS.configured(self.cfg)

    def base_directory(self):
        return (getattr(self.window, "settings", None) or {}).get("base_directory", "")

    # ---------------------------------------------------------------- requests
    def request(self, path, reason="test", manual=False):
        """Upload the session at `path` (any folder inside it is fine). Returns True when it was queued."""
        if not path or self._closing:
            return False
        if not manual and not self.auto_enabled():
            return False
        try:
            root = CS.session_root(path, self.base_directory())
        except CS.CloudError as e:
            CS.log.info("not uploaded (%s): %s", e, path)
            return False
        key = norm(root)
        if self._running is not None and self._running.key == key:
            self._again.add(key)                                 # changed while it is being uploaded
            return True
        if not any(it.key == key for it in self._queue):
            self._queue.append(Item(key, root, reason, bool(manual)))
        if manual:
            self._not_before.pop(key, None)
        entry = self.state.get(root)
        if entry.get("status") != "failed" or manual:
            self.state.update(root, status="waiting", reason=reason,
                              queued_at=datetime.now().isoformat(timespec="seconds"))
        self.changed.emit()
        self._announce()
        return True

    def retry_failed(self, quiet=False):
        failed = self.state.with_status("failed")
        n = sum(1 for e in failed if self.request(e.get("path"), "retry", manual=True))
        if not quiet:
            self.window.set_status(f"Google Drive: {n} upload{'s' if n != 1 else ''} queued again." if n else
                                   "Google Drive: no failed uploads.", "success" if n else "idle")
        return n

    def upload_all(self, on_done=None):
        """Queue every session of the data folder (the files already on Drive are skipped quickly)."""
        from core import sessions as S
        from ui import workers
        base = self.base_directory()

        def work():
            patients = S.scan_data_folder(base) or []
            return [ref.path for p in patients for refs in p.analyses.values() for ref in refs]

        def done(paths):
            n = sum(1 for p in paths if self.request(p, "upload all", manual=True))
            self.window.set_status(f"Google Drive: {n} session{'s' if n != 1 else ''} queued for upload.", "success")
            if on_done is not None:
                on_done(n)

        workers.run_task(work, on_done=done, owner=self,
                         on_error=lambda e: self.window.set_status(f"The sessions could not be listed: {e}", "error"))

    def _requeue_saved(self):
        """At start: what was waiting, or failed for a reason that may have passed, is tried again."""
        for e in self.state.with_status("waiting", "uploading", "failed"):
            if e.get("status") == "failed" and not e.get("transient"):
                continue
            if e.get("path") and os.path.isdir(e["path"]):
                self.request(e["path"], "after restart", manual=True)

    # ---------------------------------------------------------------- what may not be uploaded now
    def busy_reason(self, path):
        key = norm(path)
        col = getattr(self.window, "collection", None)
        busy = set()
        try:
            busy |= set(col.busy_paths())
            busy |= set(col.camera_busy_paths())
        except Exception:
            pass
        if any(_inside(key, b) for b in busy):
            return "Data Collection is still saving this session"
        pm = getattr(self.window, "processing", None)
        try:
            if pm is not None and (pm.job_for(path) is not None or pm.is_deleting(path) or pm.is_cutting(path)):
                return "Data Processing is working on this session"
        except Exception:
            pass
        return ""

    def exclusions(self, root):
        """Relative paths (prefixes) inside the session that must not be uploaded right now."""
        prefixes = []
        try:
            from core import processing as PR
            kind = CS.kind_of(CS.session_parts(root, self.base_directory()))
            if kind in PR.KINDS and PR.is_temporary(root):          # deleted again when the user leaves it
                for entry in PR.processed_entries(root, kind):
                    rel = os.path.relpath(entry, root).replace("\\", "/")
                    prefixes.append(rel + "/" if os.path.isdir(entry) else rel)
        except Exception:
            pass
        pose = getattr(self.window, "pose", None)
        job = pose.running_job() if pose is not None else None
        busy_clips = [job.clip] if job is not None else []
        page = getattr(self.window, "pose_page", None)
        try:
            busy_clips += list(page.exporting_clips()) if page is not None else []
        except Exception:
            pass
        for clip in busy_clips:
            if not clip.session:
                continue
            try:
                if norm(CS.session_root(clip.session, self.base_directory())) == norm(root):
                    from pose import clips as PC
                    rel = os.path.relpath(clip.out_dir, root).replace("\\", "/")
                    prefixes.append(f"{rel}/{clip.stem}_")              # its result files are being written
                    for path in PC.output_paths(clip):                 # 1.2: + skeleton video, folder summary
                        prefixes.append(os.path.relpath(path, root).replace("\\", "/"))
            except (CS.CloudError, ValueError):
                pass
        prefixes = tuple(prefixes)
        return lambda rel: any(rel == p.rstrip("/") or rel.startswith(p) for p in prefixes)

    # ---------------------------------------------------------------- the worker
    def _dispatch(self):
        if self._running is not None or not self._queue or self._closing:
            return
        now = time.monotonic()
        for i, item in enumerate(self._queue):
            if self._not_before.get(item.key, 0) > now:
                continue
            reason = self.busy_reason(item.path)
            if reason:
                self._not_before[item.key] = now + BUSY_WAIT_S
                continue
            del self._queue[i]
            self._start(item)
            return

    def _start(self, item):
        if not os.path.isdir(item.path):
            self.state.update(item.path, status="failed", error="The session folder does not exist any more.",
                              transient=False)
            self.changed.emit()
            return
        cfg = dict(self.cfg)
        base = self.base_directory()
        exclude = self.exclusions(item.path)
        self._cancel.clear()
        self._running = item
        self._run_info = {"done": 0, "total": 0, "text": "", "started": time.monotonic()}
        self.state.update(item.path, status="uploading", last_attempt=datetime.now().isoformat(timespec="seconds"))
        self.changed.emit()
        self._announce()

        def work():
            try:
                summary = CS.sync_session(
                    item.path, base, cfg.get("folder_id"), email=cfg.get("email"), drive_id=cfg.get("drive_id"),
                    resource_key=cfg.get("resource_key", ""), exclude=exclude, cancel=self._cancel,
                    progress=lambda d, t, text: self._progress.emit(item.key, int(d), int(t), str(text)),
                    state=self.state)
                self._result.emit({"item": item, "ok": True, "summary": summary})
            except CS.CloudCancelled:
                self._result.emit({"item": item, "ok": False, "cancelled": True})
            except CS.CloudError as e:
                self._result.emit({"item": item, "ok": False, "error": str(e), "transient": e.transient,
                                   "kind": type(e).__name__})
            except Exception as e:                                # a bug: logged in full, reported, never raised
                CS.log.exception("upload of %s failed", item.path)
                self._result.emit({"item": item, "ok": False, "error": f"{type(e).__name__}: {e}",
                                   "transient": False, "kind": "error"})

        self._thread = threading.Thread(target=work, name="drive-upload", daemon=True)
        self._thread.start()

    def _on_progress(self, key, done, total, text):
        if self._running is not None and self._running.key == key:
            self._run_info.update(done=done, total=total, text=text)
            self._announce()

    def _on_result(self, res):
        item = res["item"]
        self._running = None
        self._thread = None
        parts = self._label(item.path)
        if res.get("ok"):
            s = res["summary"]
            waiting = int(s.get("waiting", 0))
            self.state.update(item.path, status="waiting" if waiting else "uploaded", error="", attempts=0,
                              transient=False, drive_path=s.get("drive_path", ""),
                              last_success=datetime.now().isoformat(timespec="seconds"),
                              last_counts={k: s.get(k, 0) for k in ("uploaded", "updated", "skipped", "files")})
            self._toasted.discard(item.key)
            news = s.get("uploaded", 0) + s.get("updated", 0)
            self.last_message = (f"Google Drive: {parts} is up to date"
                                 + (f" ({s.get('uploaded', 0)} new, {s.get('updated', 0)} updated)" if news else ""))
            if news:
                self.window.set_status(self.last_message, "success")
            if s.get("duplicates"):
                CS.log.warning("Drive already held duplicate folders %s - the oldest of each was used.",
                               ", ".join(s["duplicates"]))
            if waiting:                                         # files still being written: again in a moment
                self._not_before[item.key] = time.monotonic() + CS.STABLE_S + 2
                self.request(item.path, "files being written", manual=True)
                self._not_before[item.key] = time.monotonic() + CS.STABLE_S + 2
        elif res.get("cancelled"):
            self.state.update(item.path, status="waiting")      # the next start uploads it
        else:
            entry = self.state.get(item.path)
            attempts = int(entry.get("attempts") or 0) + 1
            message = res.get("error") or "unknown error"
            self.state.update(item.path, status="failed", error=message, attempts=attempts,
                              transient=bool(res.get("transient")), error_kind=res.get("kind", ""))
            CS.log.warning("upload failed (attempt %d): %s: %s", attempts, item.path, message)
            self.last_message = f"Google Drive upload failed: {parts}: {message}"
            self.window.set_status(self.last_message, "warning")
            if res.get("transient") and attempts <= len(AUTO_RETRY_S):
                self._not_before[item.key] = time.monotonic() + AUTO_RETRY_S[attempts - 1]
                self._queue.append(Item(item.key, item.path, "automatic retry", False))
            if item.key not in self._toasted and not self._closing:
                self._toasted.add(item.key)
                self.window.toast("Google Drive upload failed", "warning",
                                  detail=f"{parts}\n{message}\nThe test is saved on this PC.", duration=9000,
                                  actions=[("Retry", lambda: self.retry_failed()),
                                           ("Settings", lambda: self.window.open_settings("Cloud Storage"))])
        if item.key in self._again:
            self._again.discard(item.key)
            self.request(item.path, "changed while uploading", manual=True)
        self.changed.emit()
        self._announce()

    # ---------------------------------------------------------------- status
    def _label(self, path):
        try:
            return " / ".join(CS.session_parts(path, self.base_directory()))
        except CS.CloudError:
            return os.path.basename(path)

    def counts(self):
        return {"failed": len(self.state.with_status("failed")), "waiting": len(self._queue),
                "uploading": 1 if self._running is not None else 0}

    def running_label(self):
        return self._label(self._running.path) if self._running is not None else ""

    def activity_text(self):
        if self._running is not None:
            info = self._run_info
            patient = self._label(self._running.path).split(" / ")[0]
            text = f"Drive · {patient}"
            if info["total"]:
                text += f" · {min(info['done'] + 1, info['total'])}/{info['total']}"
            if self._queue:
                text += f" · {len(self._queue)} waiting"
            return text, "accent"
        failed = len(self.state.with_status("failed"))
        if failed:
            return f"Drive · {failed} upload{'s' if failed != 1 else ''} failed", "warning"
        if self._queue:
            return f"Drive · {len(self._queue)} waiting", "neutral"
        return "", ""

    def _announce(self):
        text, kind = self.activity_text()
        self.activity.emit(text, kind)

    # ---------------------------------------------------------------- end
    def shutdown(self, wait=3.0):
        self._closing = True
        self._timer.stop()
        self._cancel.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=wait)
        if self._running is not None:
            self.state.update(self._running.path, status="waiting")
