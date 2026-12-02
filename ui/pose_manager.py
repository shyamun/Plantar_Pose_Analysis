"""
ui/pose_manager.py - the pose analysis queue of the app (one object, owned by the main window).

    queue(clips)             analyse these camera clips, one after the other, in a background thread
    session_recorded(dir)    a test was just saved with camera clips: queue them when Settings -> Cameras & Pose ->
                             "Analyse the clips right after a test" is on
    cancel(key) / cancel_all()

Rules
    * ONE clip is analysed at a time. The OpenPose network is loaded the first time it is needed (about a
      second) and then kept.
    * The analysis WAITS while a test is being recorded (Data Collection is running): the mat capture and the
      camera recording always get the processor. It carries on by itself when the test is over.
    * A clip that already has an analysis of exactly this file is not analysed again unless it is asked for
      (Analyse again).
    * Results are files next to the clip (pose/clips.py), so nothing is lost when the app closes; an analysis
      that is interrupted leaves nothing behind (its _pose.json is written last).
    * 1.2: the front_ and side_ copies of ONE camera are analysed once - the second takes the keypoints of the
      first (pose/clips.analyse). With Settings -> "Save the skeleton videos after each analysis" the skeleton
      video is written in the same job, before `finished` (so the Drive upload that follows has it).

Signals (always delivered on the GUI thread)
    changed(key)                    the state of this clip changed (queued / running / done / failed / cancelled)
    progress(key, done, total)      frames of the clip handled so far
    preview(key, index, frame, kp)  a picture of the clip being analysed with its skeleton (about 5 a second)
    activity(text)                  one line for the status bar ("" = nothing to do)
    library_changed()               clips were added (a test was saved): lists should look again
"""
import collections
import os
import threading
import time

from PySide6.QtCore import QObject, Signal

import app_settings
from pose import clips as C
from pose import models as PM

QUEUED, RUNNING, DONE, FAILED, CANCELLED = "queued", "running", "done", "failed", "cancelled"
MODEL = "BODY_25"


class ModelMissing(Exception):
    pass


class Job:
    def __init__(self, clip, speed, auto=False):
        self.clip = clip
        self.key = clip.key
        self.speed = speed
        self.auto = auto
        self.state = QUEUED
        self.error = ""
        self.done = 0
        self.total = int(clip.frames or 0)
        self.cancel = threading.Event()
        self.started = None
        self.seconds = 0.0
        self.paused = False
        self.stage = ""                    # "" = OpenPose, "skeleton" = writing the skeleton video
        self.skeleton = ""                 # the skeleton video written by this job


class PoseManager(QObject):
    changed = Signal(str)
    progress = Signal(str, int, int)
    preview = Signal(str, int, object, object)
    activity = Signal(str)
    library_changed = Signal()
    model_changed = Signal()
    finished = Signal(str, str, str)       # clip key, its session folder ("" = outside file), "done" / "failed" / ...

    def __init__(self, window=None, engine_factory=None):
        super().__init__(window)
        self.window = window
        self._engine_factory = engine_factory        # tests: a function returning a ready engine
        self._engine = None
        self._engine_error = ""
        self._lock = threading.RLock()
        self._jobs = {}                              # key -> Job (queued / running, and the last failed ones)
        self._order = collections.deque()            # keys waiting, first = next
        self._running = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._last_activity = None
        self._fetching = False

    # ---------------------------------------------------------------- model files
    def model_ready(self):
        return self._engine is not None or self._engine_factory is not None or PM.models_present(MODEL)

    def model_error(self):
        return self._engine_error

    def model_help(self):
        return PM.manual_help(MODEL)

    def fetching_model(self):
        return self._fetching

    def fetch_model(self, on_progress=None, on_done=None):
        """Get the OpenPose model files (copy them from another folder on this PC, else download ~105 MB).
        on_progress(label, done bytes, total bytes), on_done(ok, message) - both on the GUI thread."""
        if self._fetching:
            return
        self._fetching = True
        from ui import workers

        def work():
            lines = []

            def prog(label, done, total):
                if on_progress is not None:
                    workers.on_ui(on_progress, label, done, total)

            ok = PM.ensure_models(MODEL, progress=prog, log=lines.append)
            return ok, (lines[-1] if lines else "")

        def finished(result):
            self._fetching = False
            ok, message = result
            if ok:
                self._engine_error = ""
                with self._lock:                      # clips that failed for the missing model can run now
                    for job in list(self._jobs.values()):
                        if job.state == FAILED:
                            self._jobs.pop(job.key, None)
            self.model_changed.emit()
            if on_done is not None:
                on_done(bool(ok), message)
            self._wake.set()

        def failed(detail):
            self._fetching = False
            self.model_changed.emit()
            if on_done is not None:
                on_done(False, str(detail))

        workers.run_task(work, on_done=finished, on_error=failed, owner=self)

    # ---------------------------------------------------------------- queue
    def speed(self):
        return str(app_settings.get("pose_speed", C.DEFAULT_SPEED))

    def queue(self, clips, speed=None, auto=False, first=False, again=False):
        """Queue clips. again=False skips the ones that are analysed already. Returns how many were queued."""
        speed = speed or self.speed()
        added = []
        with self._lock:
            for clip in clips:
                if clip is None or not clip.exists:
                    continue
                old = self._jobs.get(clip.key)
                if old is not None and old.state in (QUEUED, RUNNING):
                    continue
                if not again and C.status(clip, MODEL) == "done":
                    continue
                job = Job(clip, speed, auto)
                self._jobs[clip.key] = job
                added.append(clip.key)
            if first:                        # in the given order: front before side (the side reuses its keypoints)
                self._order.extendleft(reversed(added))
            else:
                self._order.extend(added)
        for key in added:
            self.changed.emit(key)
        if added:
            self._start()
            self._wake.set()
            self._announce()
        return len(added)

    def session_recorded(self, folder):
        """Data Collection saved a test with camera clips."""
        self.library_changed.emit()
        if not app_settings.get("pose_after_test", True):
            return 0
        try:
            clips = C.session_clips(folder)
        except Exception:
            return 0
        return self.queue(clips, auto=True)

    def cancel(self, key):
        with self._lock:
            job = self._jobs.get(key)
            if job is None:
                return False
            if job.state == QUEUED:
                try:
                    self._order.remove(key)
                except ValueError:
                    pass
                self._jobs.pop(key, None)
            elif job.state == RUNNING:
                job.cancel.set()
            else:
                self._jobs.pop(key, None)
        self.changed.emit(key)
        self._announce()
        return True

    def cancel_all(self):
        with self._lock:
            keys = list(self._order)
            self._order.clear()
            for key in keys:
                self._jobs.pop(key, None)
            running = self._running
            if running is not None:
                running.cancel.set()
        for key in keys:
            self.changed.emit(key)
        self._announce()

    def forget(self, key):
        """Drop a finished / failed job's record (its clip was deleted or analysed again)."""
        with self._lock:
            job = self._jobs.get(key)
            if job is not None and job.state not in (QUEUED, RUNNING):
                self._jobs.pop(key, None)

    # ---------------------------------------------------------------- state
    def job(self, key):
        with self._lock:
            return self._jobs.get(key)

    def state(self, key):
        """'queued' | 'running' | 'failed' | None (None = nothing going on: look at the files)."""
        with self._lock:
            job = self._jobs.get(key)
            return job.state if job is not None and job.state in (QUEUED, RUNNING, FAILED) else None

    def running_job(self):
        with self._lock:
            return self._running

    def queued_count(self):
        with self._lock:
            return len(self._order)

    def busy(self):
        with self._lock:
            return self._running is not None or bool(self._order)

    def paused(self):
        """True while a test is being recorded - the analysis waits."""
        page = getattr(self.window, "collection", None)
        try:
            return bool(page is not None and page.running)
        except Exception:
            return False

    # ---------------------------------------------------------------- worker
    def _start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="pose-worker", daemon=True)
            self._thread.start()

    def _load_engine(self):
        if self._engine is not None:
            return self._engine
        if self._engine_factory is not None:
            self._engine = self._engine_factory()
            return self._engine
        if not PM.models_present(MODEL):
            # a copy elsewhere on this PC (Gait Pose Studio) is used without asking; a download is not started here
            PM.ensure_models(MODEL, log=lambda _m: None, allow_copy=True, allow_download=False)
        if not PM.models_present(MODEL):
            raise ModelMissing("The OpenPose model file is not installed yet (pose_iter_584000.caffemodel, 105 MB).")
        import cv2
        from pose.engine import PoseEngine
        try:                                         # keep one processor core for the window and the mat
            cores = os.cpu_count() or 2
            cv2.setNumThreads(cores - 1 if cores >= 4 else cores)
        except Exception:
            pass
        self._engine = PoseEngine(PM.models_root(), model=MODEL, backend="CPU")
        return self._engine

    def _loop(self):
        while not self._stop.is_set():
            with self._lock:
                key = self._order.popleft() if self._order else None
                job = self._jobs.get(key) if key else None
                if job is not None:
                    job.state = RUNNING
                    self._running = job
            if job is None:
                self._announce()
                self._wake.wait(1.0)
                self._wake.clear()
                with self._lock:
                    if not self._order and self._stop.is_set():
                        break
                continue
            self.changed.emit(job.key)
            self._run(job)
            with self._lock:
                self._running = None
                if job.state == DONE or job.state == CANCELLED:
                    self._jobs.pop(job.key, None)
            self.changed.emit(job.key)
            self.finished.emit(job.key, job.clip.session or "", job.state)
            self._announce()

    def _run(self, job):
        last = {"t": 0.0, "preview": 0.0}

        def pause():
            waiting = self.paused() and not job.cancel.is_set() and not self._stop.is_set()
            if waiting != job.paused:
                job.paused = waiting
                self._announce(force=True)
            return waiting

        def on_frame(done, total, frame, kp, _people):
            job.done, job.total = int(done), int(total)
            now = time.monotonic()
            if now - last["t"] >= 0.1 or done >= total:
                last["t"] = now
                self.progress.emit(job.key, job.done, job.total)
                self._announce()
            if frame is not None and kp is not None and now - last["preview"] >= 0.2:
                last["preview"] = now
                self.preview.emit(job.key, int(done) - 1, frame, kp)

        job.started = time.monotonic()
        try:
            while pause():                           # a test is running: do not even load the network yet
                time.sleep(0.2)
            if job.cancel.is_set() or self._stop.is_set():
                raise C.Cancelled()
            engine = self._load_engine()
            self._engine_error = ""
            result = C.analyse(job.clip, engine, speed=job.speed, cancel=job.cancel, pause=pause, on_frame=on_frame)
            if job.clip.kind == "video" and app_settings.get("pose_auto_skeleton", True):
                job.stage = "skeleton"
                job.done, job.total = 0, len(result["kps"])
                self._announce(force=True)

                def exported(done, total):
                    job.done, job.total = int(done), int(total)
                    self.progress.emit(job.key, job.done, job.total)
                    self._announce()

                try:
                    job.skeleton = C.export_skeleton_video(result, cancel=job.cancel, on_progress=exported)
                except C.Cancelled:
                    raise
                except Exception:                    # the analysis itself is fine: say so, keep it
                    import logging
                    logging.getLogger("plantar").exception("skeleton video failed: %s", job.clip.path)
                    job.error = "the skeleton video could not be written (Export skeleton video tries again)"
            job.state = DONE
        except C.Cancelled:
            job.state = CANCELLED
        except ModelMissing as exc:
            self._engine_error = str(exc)
            job.state, job.error = FAILED, str(exc)
            with self._lock:                         # nothing else can run either: the rest fails the same way
                waiting = [self._jobs[k] for k in self._order if k in self._jobs]
                self._order.clear()
            for other in waiting:
                other.state, other.error = FAILED, str(exc)
                self.changed.emit(other.key)
            self.model_changed.emit()
        except Exception as exc:
            import logging
            logging.getLogger("plantar").exception("pose analysis failed: %s", job.clip.path)
            job.state = FAILED
            job.error = (str(exc).strip().splitlines() or [type(exc).__name__])[0][:300]
        job.seconds = time.monotonic() - job.started
        job.paused = False

    # ---------------------------------------------------------------- status-bar line
    def activity_text(self):
        with self._lock:
            job = self._running
            waiting = len(self._order)
        if job is None:
            return ""
        name = job.clip.label or job.clip.name
        if job.clip.view in ("front", "side"):
            name += f" ({job.clip.view})"
        if job.paused:
            text = f"Pose · {name} · waiting for the test to finish"
        elif job.stage == "skeleton":
            text = f"Pose · {name} · skeleton video {int(100 * job.done / max(1, job.total))} %"
        elif job.total:
            text = f"Pose · {name} · {int(100 * job.done / max(1, job.total))} %"
        else:
            text = f"Pose · {name} · starting"
        if waiting:
            text += f" · {waiting} waiting"
        return text

    def _announce(self, force=False):
        text = self.activity_text()
        if force or text != self._last_activity:
            self._last_activity = text
            self.activity.emit(text)

    # ---------------------------------------------------------------- end
    def shutdown(self, wait=4.0):
        self._stop.set()
        self.cancel_all()
        self._wake.set()
        th = self._thread
        if th is not None and th.is_alive():
            th.join(timeout=wait)
