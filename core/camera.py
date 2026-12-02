"""
core/camera.py - the front and side cameras: live pictures, and what a test saves from them.

Sources
    "webcam:0"            the PC's own camera (0), or another USB camera (1, 2, ...)
    "url:http://..."      a network stream - this is how the Raspberry Pi cameras will come in
    "demo:front"          a moving test pattern, for trying the app on a PC without a camera
    "none"                this view is not used

    Both views may name the SAME source (today: the one PC webcam). It is then opened once, shown in both
    panels and recorded ONCE; when the test is saved its clip is stored as front_<name>.mp4 AND side_<name>.mp4
    (identical copies, "same_as" in camera_meta.json - 1.2), so a session always has a front and a side file. Pose
    Analysis runs OpenPose once for the pair. Two different sources give front_*.mp4 and side_*.mp4 from their own
    camera. Sessions saved before 1.2 have front_side_*.mp4 and keep it.

CameraHub     one capture thread per source, running while somebody wants pictures (the idle preview and /
              or a test). A camera that is missing, busy or unplugged shows as "error" and is tried again
              every two seconds - the app never waits for a camera.
CameraRun     what ONE test records: clips (one per recorded phase) and still pictures. It writes into a
              temporary folder; finalize(session_dir) moves everything to <session>/Camera and writes
              camera_meta.json, discard() deletes it. A test that is stopped or fails therefore leaves
              nothing behind, and the session folders are never touched before the test is saved.

Steady frame rate
    A webcam does not deliver pictures evenly (and slows down in poor light), but a video file has one frame
    rate. Every clip is therefore written on a steady clock that starts at the phase start: frame k is the
    camera picture taken nearest to k / fps seconds. A picture that came late is stored twice, one that came
    too early is left out; <clip>_frames.csv lists for every video frame which camera picture it is and when
    that picture was really taken. So video time = real time = Elapsed_Sec of the mat recording.
"""
import csv
import json
import math
import os
import queue
import shutil
import sys
import tempfile
import threading
import time
from collections import deque

import cv2
import numpy as np

VIEWS = ("front", "side")
VIEW_LABEL = {"front": "Front camera", "side": "Side camera"}
CAMERA_FOLDER = "Camera"
META_NAME = "camera_meta.json"
RESOLUTIONS = {"640x480": (640, 480), "1280x720": (1280, 720), "1920x1080": (1920, 1080)}
STANDARD_FPS = (60.0, 50.0, 30.0, 25.0, 24.0, 20.0, 15.0, 12.0, 10.0, 7.5, 5.0)
RETRY_S = 2.0                 # a camera that could not be opened is tried again after this
STALL_S = 2.5                 # no picture for this long = the camera is gone
FRESH_S = 1.0                 # a picture older than this is not "live" any more
MAX_PENDING = 45              # pictures waiting for the video file before repeats are written instead
TMP_PREFIX = "ppa_camera_"
TIME_ZERO = ("Clip time 0 is the start of the recorded phase - the same instant as Elapsed_Sec 0 of the mat "
             "recording. Frame k was taken nearest to k / fps seconds (see the _frames.csv file).")


# =====================================================================================================
# Sources
# =====================================================================================================
def parse_source(text):
    """'webcam:0' / 'url:http://..' / 'demo:front' / 'none' -> {'kind': ..} or None (view not used)."""
    text = str(text or "").strip()
    low = text.lower()
    if not text or low in ("none", "off"):
        return None
    if low.startswith("webcam:"):
        try:
            return {"kind": "webcam", "index": max(0, int(text.split(":", 1)[1]))}
        except ValueError:
            return {"kind": "webcam", "index": 0}
    if low.startswith("url:"):
        url = text.split(":", 1)[1].strip()
        return {"kind": "url", "url": url} if url else None
    if low.startswith("demo"):
        return {"kind": "demo", "name": (text.split(":", 1)[1] if ":" in text else "front").strip() or "front"}
    if low.isdigit():
        return {"kind": "webcam", "index": int(low)}
    if "://" in text:
        return {"kind": "url", "url": text}
    return None


def source_key(spec):
    if not spec:
        return ""
    if spec["kind"] == "webcam":
        return "webcam:%d" % spec["index"]
    if spec["kind"] == "url":
        return "url:" + spec["url"]
    return "demo:" + spec.get("name", "front")


def source_label(spec):
    if not spec:
        return "Not used"
    if spec["kind"] == "webcam":
        return "PC webcam %d" % spec["index"]
    if spec["kind"] == "url":
        return "Network camera (%s)" % spec["url"]
    return "Test pattern"


def snap_fps(value):
    """A measured camera rate as a tidy file frame rate: the nearest usual rate when within 7 %, else rounded."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 30.0
    if not (value > 0.5):
        return 30.0
    for std in STANDARD_FPS:
        if abs(value - std) <= 0.07 * std:
            return std
    return round(min(max(value, 1.0), 120.0), 1)


class DemoCamera:
    """A test pattern that moves (a walking stick figure and a clock), so the whole camera path can be tried
    without a camera. It is not a person: the pose analysis will rightly find nobody in it."""

    def __init__(self, name="front", size=(1280, 720), fps=30.0):
        self.name = name
        self.w, self.h = int(size[0]), int(size[1])
        self.fps = float(fps) or 30.0
        self._t0 = time.perf_counter()
        self._next = self._t0
        self._open = True

    def isOpened(self):
        return self._open

    def release(self):
        self._open = False

    def read(self):
        if not self._open:
            return False, None
        now = time.perf_counter()
        if now < self._next:
            time.sleep(self._next - now)
        self._next = max(self._next + 1.0 / self.fps, time.perf_counter() - 0.5)
        return True, self.picture(time.perf_counter() - self._t0)

    def picture(self, t):
        w, h = self.w, self.h
        side = self.name == "side"
        img = np.full((h, w, 3), (52, 44, 40) if side else (44, 48, 54), np.uint8)
        cv2.rectangle(img, (0, int(h * 0.86)), (w, h), (70, 66, 62), -1)                 # floor
        cv2.line(img, (0, int(h * 0.86)), (w, int(h * 0.86)), (110, 104, 98), 2)
        s = h / 720.0
        cx = w * 0.5 + (w * 0.18 * math.sin(t * 0.45) if side else 0.0)
        ground = h * 0.84
        sway = 6.0 * s * math.sin(t * 1.3)
        swing = (0.55 if side else 0.12) * math.sin(t * 3.2)
        hip = (cx + sway, ground - 300 * s)
        neck = (cx + sway * 1.6, ground - 520 * s)
        head = (int(neck[0]), int(neck[1] - 55 * s))

        def limb(start, length1, length2, a, bend, colour):
            mid = (start[0] + length1 * math.sin(a), start[1] + length1 * math.cos(a))
            end = (mid[0] + length2 * math.sin(a - bend), mid[1] + length2 * math.cos(a - bend))
            for p, q in ((start, mid), (mid, end)):
                cv2.line(img, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), colour, max(2, int(9 * s)), cv2.LINE_AA)

        light, dark = (214, 200, 188), (150, 140, 132)
        limb(hip, 150 * s, 150 * s, -swing, max(0.0, -swing) * 0.9, dark)                 # far leg
        limb(neck, 110 * s, 100 * s, swing * 0.8, -0.25, dark)                           # far arm
        cv2.line(img, (int(hip[0]), int(hip[1])), (int(neck[0]), int(neck[1])), light, max(3, int(14 * s)), cv2.LINE_AA)
        limb(hip, 150 * s, 150 * s, swing, max(0.0, swing) * 0.9, light)                  # near leg
        limb(neck, 110 * s, 100 * s, -swing * 0.8, -0.25, light)                          # near arm
        cv2.circle(img, head, int(42 * s), light, -1, cv2.LINE_AA)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(img, "TEST PATTERN - %s view" % self.name, (int(24 * s), int(44 * s)), font, 0.9 * s,
                    (235, 235, 235), max(1, int(2 * s)), cv2.LINE_AA)
        cv2.putText(img, "%6.2f s" % t, (int(24 * s), int(84 * s)), font, 0.8 * s, (150, 220, 255),
                    max(1, int(2 * s)), cv2.LINE_AA)
        return img


def open_capture(spec, size=(1280, 720), fps=30):
    """Open a source with OpenCV. Returns an opened capture object, or raises IOError with a plain message."""
    if spec["kind"] == "demo":
        return DemoCamera(spec.get("name", "front"), size, fps)
    if spec["kind"] == "url":
        cap = cv2.VideoCapture(spec["url"])
        if not cap.isOpened():
            cap.release()
            raise IOError("No pictures from %s" % spec["url"])
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        return cap
    index = int(spec["index"])
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith("win") else [cv2.CAP_ANY]
    cap = None
    for backend in backends:
        try:
            cap = cv2.VideoCapture(index, backend)
        except Exception:
            cap = None
        if cap is not None and cap.isOpened():
            break
        if cap is not None:
            cap.release()
            cap = None
    if cap is None:
        raise IOError("Camera %d was not found, or another program is using it" % index)
    try:
        # MJPG lets a USB camera deliver 720p / 1080p at 30 pictures a second instead of 5-10
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(size[0]))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(size[1]))
        cap.set(cv2.CAP_PROP_FPS, float(fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


class CameraSource:
    """One camera, read on its own thread for as long as it is started."""

    def __init__(self, spec, size=(1280, 720), fps=30, opener=None):
        self.spec = dict(spec)
        self.key = source_key(spec)
        self.label = source_label(spec)
        self.want_size = (int(size[0]), int(size[1]))
        self.want_fps = float(fps)
        self._opener = opener or open_capture
        self._lock = threading.Lock()
        self._latest = None                 # (frame, perf_counter time, running number)
        self._sinks = []
        self._times = deque(maxlen=90)
        self._stop = threading.Event()
        self._thread = None
        self.state = "off"                  # off | connecting | live | error
        self.error = ""
        self.size = None
        self.frames = 0
        self.opened_at = None

    # -- life cycle
    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop.clear()
        self.state, self.error = "connecting", ""
        self._thread = threading.Thread(target=self._run, name="camera-" + self.key, daemon=True)
        self._thread.start()
        return self

    def stop(self, wait=1.0):
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=wait)       # a network camera that hangs is left to its (daemon) thread
        self._thread = None
        self.state = "off"
        with self._lock:
            self._latest = None
            self._times.clear()

    @property
    def running(self):
        return self._thread is not None and self._thread.is_alive()

    # -- pictures
    def latest(self):
        """(frame, time, number) of the newest picture, or None when there is none that is still fresh."""
        with self._lock:
            item = self._latest
        if item is None or time.perf_counter() - item[1] > FRESH_S:
            return None
        return item

    @property
    def fps(self):
        """Pictures per second the camera really delivers (over the last few seconds), or 0."""
        with self._lock:
            times = list(self._times)
        if len(times) < 5 or times[-1] <= times[0]:
            return 0.0
        return (len(times) - 1) / (times[-1] - times[0])

    def add_sink(self, fn):
        """fn(frame, time, number) is called on the camera thread for every new picture."""
        with self._lock:
            if fn not in self._sinks:
                self._sinks.append(fn)

    def remove_sink(self, fn):
        with self._lock:
            if fn in self._sinks:
                self._sinks.remove(fn)

    def _publish(self, frame, t):
        with self._lock:
            self.frames += 1
            item = (frame, t, self.frames)
            self._latest = item
            self._times.append(t)
            sinks = list(self._sinks)
        for fn in sinks:
            try:
                fn(frame, t, item[2])
            except Exception:
                import logging
                logging.getLogger("plantar").exception("camera sink failed")

    def _run(self):
        failures = 0                 # opening a camera that is not there takes a while on Windows: back off to 10 s
        while not self._stop.is_set():
            cap = None
            try:
                self.state = "connecting"
                cap = self._opener(self.spec, self.want_size, self.want_fps)
                if cap is None or not cap.isOpened():
                    raise IOError("%s could not be opened" % self.label)
                last_ok = time.perf_counter()
                self.opened_at = last_ok
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    t = time.perf_counter()
                    if not ok or frame is None or getattr(frame, "size", 0) == 0:
                        if t - last_ok > STALL_S:
                            raise IOError("%s stopped sending pictures" % self.label)
                        time.sleep(0.01)
                        continue
                    last_ok = t
                    if frame.ndim == 2:
                        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                    self.size = (int(frame.shape[1]), int(frame.shape[0]))
                    self.error = ""
                    self.state = "live"
                    failures = 0
                    self._publish(frame, t)
            except Exception as exc:
                self.error = str(exc).splitlines()[0][:200] if str(exc) else "%s is not connected" % self.label
                self.state = "error"
            finally:
                if cap is not None:
                    try:
                        cap.release()
                    except Exception:
                        pass
                with self._lock:
                    self._times.clear()
            failures += 1
            self._stop.wait(min(10.0, RETRY_S * (1 + (failures - 1) // 3)))
        self.state = "off"


# =====================================================================================================
# Hub
# =====================================================================================================
class CameraHub:
    """The front and the side camera of the app (one object, made by the main window)."""

    def __init__(self, opener=None):
        self._opener = opener
        self._lock = threading.RLock()
        self._sources = {}                   # key -> CameraSource
        self._views = {"front": None, "side": None}     # view -> key (None = not used)
        self._wants = set()
        self.enabled = True
        self.size = (1280, 720)
        self.fps = 30.0

    # -- settings
    def configure(self, front, side, size=(1280, 720), fps=30, enabled=True):
        """Apply Settings. Sources that are no longer named are closed, new ones open when wanted."""
        with self._lock:
            specs = {"front": parse_source(front), "side": parse_source(side)}
            size = (int(size[0]), int(size[1]))
            changed = size != self.size or float(fps) != self.fps
            self.size, self.fps, self.enabled = size, float(fps), bool(enabled)
            keys = {view: (source_key(spec) or None) for view, spec in specs.items()}
            keep = {k for k in keys.values() if k} if self.enabled else set()
            for key in list(self._sources):
                if key not in keep or changed:
                    self._sources.pop(key).stop(wait=0.5)
            for view, spec in specs.items():
                key = keys[view]
                if key and self.enabled and key not in self._sources:
                    self._sources[key] = CameraSource(spec, self.size, self.fps, opener=self._opener)
            self._views = keys if self.enabled else {"front": None, "side": None}
            self._apply()

    def want(self, reason, on):
        """Cameras run while at least one reason wants them: 'idle' (live preview) or a test."""
        with self._lock:
            if on:
                self._wants.add(reason)
            else:
                self._wants.discard(reason)
            self._apply()

    def wanted(self):
        with self._lock:
            return bool(self._wants) and self.enabled

    def _apply(self):
        run = bool(self._wants) and self.enabled
        for src in self._sources.values():
            if run and not src.running:
                src.start()
            elif not run and src.running:
                src.stop(wait=0.5)

    # -- reading
    def source(self, view):
        with self._lock:
            key = self._views.get(view)
            return self._sources.get(key) if key else None

    def used(self, view):
        return self.source(view) is not None

    def any_used(self):
        return any(self.used(v) for v in VIEWS)

    def shared(self):
        """True when one camera feeds both views."""
        with self._lock:
            return bool(self._views["front"]) and self._views["front"] == self._views["side"]

    def streams(self):
        """[(name, [views], source)] - one entry per CAMERA: 'front_side' when one camera feeds both views."""
        with self._lock:
            out, seen = [], {}
            for view in VIEWS:
                key = self._views.get(view)
                if not key or key not in self._sources:
                    continue
                if key in seen:
                    seen[key][1].append(view)
                else:
                    entry = [view, [view], self._sources[key]]
                    seen[key] = entry
                    out.append(entry)
            return [("_".join(views), list(views), src) for _first, views, src in out]

    def snapshot(self, view):
        """What a preview panel needs: {'state', 'frame', 'number', 'fps', 'label', 'error', 'size'}."""
        src = self.source(view)
        if src is None:
            return {"state": "unused", "frame": None, "number": 0, "fps": 0.0, "label": "Not used",
                    "error": "", "size": None}
        item = src.latest() if src.state == "live" else None
        state = src.state
        if state == "live" and item is None:
            state = "connecting"
        return {"state": state, "frame": item[0] if item else None, "number": item[2] if item else 0,
                "fps": src.fps, "label": src.label, "error": src.error, "size": src.size}

    def live(self, view=None):
        views = [view] if view else list(VIEWS)
        return any((self.source(v) is not None and self.source(v).state == "live") for v in views)

    def close(self):
        with self._lock:
            self._wants.clear()
            for src in self._sources.values():
                src.stop(wait=0.5)


# =====================================================================================================
# Recording
# =====================================================================================================
class ClipWriter:
    """One clip of one camera, written at a steady frame rate on a clock that starts at t0."""

    def __init__(self, path, fps, t0, name="", label=""):
        self.base = os.path.splitext(path)[0]
        self.path = path
        self.fps = float(fps)
        self.t0 = float(t0)
        self.name, self.label = name, label
        self.rows = []                       # (video frame, time_s, camera picture number, real time_s)
        self._prev = None                    # (frame, elapsed, number)
        self._slot = 0
        self._last_number = None
        self._queue = queue.Queue()
        self._pending = 0
        self._lock = threading.Lock()
        self.repeated = self.left_out = self.overrun = 0
        self.size = None
        self.codec = ""
        self.error = ""
        self._seen = 0
        self._used = set()
        self._done = threading.Event()
        self._closed = False
        self._thread = threading.Thread(target=self._write_loop, name="clip-writer", daemon=True)
        self._thread.start()

    # -- camera thread
    def feed(self, frame, t, number):
        if self._closed:
            return
        e = t - self.t0
        if e >= 0:
            self._seen += 1
        if self._prev is not None:
            middle = (self._prev[1] + e) / 2.0
            while self._slot / self.fps < middle:          # this video frame is nearer to the previous picture
                self._emit(self._prev)
        self._prev = (frame, e, number)

    def _emit(self, item):
        frame, e, number = item
        self.rows.append((self._slot, round(self._slot / self.fps, 6), int(number), round(e, 6)))
        self._slot += 1
        if number == self._last_number:
            self.repeated += 1
            self._queue.put(None)                          # "the same picture again": no memory needed
            return
        self._last_number = number
        self._used.add(number)
        with self._lock:
            crowded = self._pending >= MAX_PENDING
            if not crowded:
                self._pending += 1
        if crowded:                                        # the disk cannot keep up: repeat instead of waiting
            self.overrun += 1
            self._queue.put(None)
        else:
            self._queue.put(frame)

    def finish(self, t_end=None, wait=60.0):
        """Close the clip (blocks until the file is written). Returns its facts, or None when it has no frames."""
        if not self._closed:
            self._closed = True
            if self._prev is not None:
                end = self._prev[1] if t_end is None else min(float(t_end) - self.t0, self._prev[1] + 1.0)
                while self._slot / self.fps <= end + 1e-9:
                    self._emit(self._prev)
            self._queue.put(StopIteration)
        self._done.wait(wait)
        frames = len(self.rows)
        if frames < 2 or self.error or not os.path.isfile(self.path):
            self._remove()
            return None
        csv_path = self.base + "_frames.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["Video_Frame", "Time_Sec", "Camera_Picture", "Picture_Time_Sec"])
            w.writerows(self.rows)
        self.left_out = max(0, self._seen - len(self._used))
        return {
            "name": self.name, "label": self.label, "file": os.path.basename(self.path),
            "frames_file": os.path.basename(csv_path), "fps": self.fps, "frames": frames,
            "duration_s": round(frames / self.fps, 3), "width": self.size[0], "height": self.size[1],
            "codec": self.codec, "repeated_frames": int(self.repeated), "left_out_pictures": int(self.left_out),
            "disk_too_slow_frames": int(self.overrun),
        }

    def abort(self):
        self._closed = True
        self._queue.put(StopIteration)
        self._done.wait(10.0)
        self._remove()

    def _remove(self):
        for p in (self.path, self.base + "_frames.csv", self.base + ".mp4", self.base + ".avi"):
            try:
                os.remove(p)
            except OSError:
                pass

    # -- writer thread
    def _open(self, frame):
        h, w = frame.shape[:2]
        self.size = (w, h)
        for ext, fourcc, codec in ((".mp4", "mp4v", "MPEG-4"), (".avi", "MJPG", "Motion JPEG")):
            path = self.base + ext
            try:
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*fourcc), self.fps, (w, h))
            except Exception:
                writer = None
            if writer is not None and writer.isOpened():
                self.path, self.codec = path, codec
                return writer
            if writer is not None:
                writer.release()
            try:
                os.remove(path)
            except OSError:
                pass
        raise IOError("OpenCV could not create a video file in " + os.path.dirname(self.base))

    def _write_loop(self):
        writer, last = None, None
        try:
            while True:
                item = self._queue.get()
                if item is StopIteration:
                    break
                if item is None:
                    frame = last
                else:
                    frame = item
                    with self._lock:
                        self._pending -= 1
                if frame is None:
                    continue
                if writer is None:
                    writer = self._open(frame)
                if (frame.shape[1], frame.shape[0]) != self.size:      # the camera changed its picture size
                    frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
                writer.write(frame)
                last = frame
        except Exception as exc:
            self.error = str(exc) or "video file could not be written"
        finally:
            if writer is not None:
                try:
                    writer.release()
                except Exception:
                    pass
            self._done.set()


def _save_jpeg(path, frame, quality=95):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise IOError("picture could not be encoded")
    buf.tofile(path)                          # tofile copes with non-English folder names, imwrite does not


class CameraRun:
    """What one test records from the cameras. See the module text for the life cycle."""

    def __init__(self, hub, test=""):
        self.hub = hub
        self.test = test
        self.streams = hub.streams()         # [(name, views, source)] as they are when the test starts
        self.dir = tempfile.mkdtemp(prefix=TMP_PREFIX)
        self.created = time.strftime("%Y-%m-%d %H:%M:%S")
        self._lock = threading.RLock()
        self._sinks = []                     # (source, fn)
        self._writers = {}                   # stream name -> ClipWriter that is being fed
        self._closers = []
        self._clips = []                     # finished clip facts
        self._stills = []
        self._jobs = []
        self._phase_of = {}                  # stream name -> phase its writer belongs to
        self.closed = False

    # -- state
    @property
    def recording(self):
        with self._lock:
            return bool(self._writers)

    @property
    def active(self):
        """True when there is at least one camera to record from."""
        return bool(self.streams)

    def clip_names(self):
        with self._lock:
            return sorted({w.name for w in self._writers.values()})

    def _stream_fps(self, src):
        return snap_fps(src.fps or src.want_fps)

    def _path(self, stream, name, ext):
        return os.path.join(self.dir, "%s_%s%s" % (stream, name, ext))

    def _info(self, stream, views, src):
        return {"stream": stream, "views": list(views), "source": src.label}

    # -- still pictures
    def still(self, name, label=""):
        """Save the newest picture of every camera as <stream>_<name>.jpg. Returns how many were taken."""
        taken = 0
        for stream, views, src in self.streams:
            item = src.latest()
            if item is None:
                continue
            frame = item[0]
            path = self._path(stream, name, ".jpg")
            fact = dict(self._info(stream, views, src), name=name, label=label or name,
                        file=os.path.basename(path), width=int(frame.shape[1]), height=int(frame.shape[0]),
                        time=time.strftime("%Y-%m-%d %H:%M:%S"))

            def job(path=path, frame=frame, fact=fact):
                try:
                    _save_jpeg(path, frame)
                    with self._lock:
                        self._stills = [s for s in self._stills if s["file"] != fact["file"]] + [fact]
                except Exception:
                    import logging
                    logging.getLogger("plantar").exception("camera still failed")

            th = threading.Thread(target=job, name="camera-still", daemon=True)
            th.start()
            self._jobs.append(th)
            taken += 1
        return taken

    # -- clips
    def _begin(self, stream, views, src, name, label, t0, phase=None):
        writer = ClipWriter(self._path(stream, name, ".mp4"), self._stream_fps(src), t0, name=name, label=label)
        writer.stream_info = dict(self._info(stream, views, src), camera_fps=round(src.fps, 2))
        with self._lock:
            self._writers[stream] = writer
            self._phase_of[stream] = phase
        return writer

    def _end(self, stream, t_end=None):
        with self._lock:
            writer = self._writers.pop(stream, None)
            self._phase_of.pop(stream, None)
        if writer is None:
            return

        def close():
            fact = writer.finish(t_end)
            if fact:
                fact.update(writer.stream_info)
                with self._lock:
                    self._clips.append(fact)

        th = threading.Thread(target=close, name="clip-close", daemon=True)   # never block the camera thread
        th.start()
        with self._lock:
            self._closers.append(th)

    def start_clip(self, name, label="", t0=None):
        """Record every camera from now on (t0 = perf_counter time that is clip time 0; default: now)."""
        t0 = time.perf_counter() if t0 is None else float(t0)
        self._drop_sinks()
        for stream, views, src in self.streams:
            writer = self._begin(stream, views, src, name, label or name, t0)
            before = src.latest()
            if before is not None and before[1] <= t0:       # the picture just before time 0 may be the nearest
                writer.feed(*before)

            def sink(frame, t, number, stream=stream):
                with self._lock:
                    writer = self._writers.get(stream)
                if writer is not None:
                    writer.feed(frame, t, number)

            src.add_sink(sink)
            self._sinks.append((src, sink))

    def stop_clip(self, t_end=None):
        self._drop_sinks()
        for stream, _views, _src in self.streams:
            self._end(stream, t_end)

    def follow(self, phase_info, clips):
        """Record by the phases of a posturography run.

        phase_info()  -> (phase name, perf_counter time the phase started)      (thread safe)
        clips         {phase name: (clip name, label)}  e.g. {"EYES_OPEN": ("EyesOpen", "Eyes open")}
        A clip starts when its phase starts (clip time 0 = phase start) and ends when the phase ends.
        """
        self._drop_sinks()
        for stream, views, src in self.streams:
            before = {}

            def sink(frame, t, number, stream=stream, views=views, src=src, before=before):
                try:
                    phase, started = phase_info()
                except Exception:
                    phase, started = None, None
                with self._lock:
                    writer = self._writers.get(stream)
                    current = self._phase_of.get(stream)
                if writer is not None and current != phase:
                    self._end(stream, t)
                    writer = None
                spec = clips.get(phase)
                if spec is not None and started is not None:
                    if writer is None:
                        writer = self._begin(stream, views, src, spec[0], spec[1], started, phase=phase)
                        last = before.get("item")
                        if last is not None and last[1] <= started:   # the picture just before time 0
                            writer.feed(*last)
                    writer.feed(frame, t, number)
                before["item"] = (frame, t, number)

            src.add_sink(sink)
            self._sinks.append((src, sink))

    def _drop_sinks(self):
        for src, fn in self._sinks:
            src.remove_sink(fn)
        self._sinks = []

    def end_recording(self):
        """Stop recording NOW without waiting (safe on the GUI thread): the open clips are finished in the
        background. The files stay in the temporary folder until finalize() or discard()."""
        self._drop_sinks()
        for stream in list(self._writers):
            self._end(stream)

    def stop(self):
        """Stop recording and wait until every clip and picture is written."""
        self.end_recording()
        with self._lock:
            waiting = list(self._closers) + list(self._jobs)
        for th in waiting:
            th.join(timeout=90.0)

    # -- the end
    def finalize(self, session_dir):
        """Move what was recorded to <session_dir>/Camera and write camera_meta.json.
        Returns the meta dict, or None when the cameras recorded nothing."""
        if self.closed:
            return None
        self.stop()
        self.closed = True
        with self._lock:
            clips = sorted(self._clips, key=lambda c: (c["name"] != "EyesOpen", c["name"], c["stream"]))
            stills = list(self._stills)
        if not clips and not stills:
            shutil.rmtree(self.dir, ignore_errors=True)
            return None
        dest = os.path.join(session_dir, CAMERA_FOLDER)
        os.makedirs(dest, exist_ok=True)
        for fact in clips + stills:
            for key in ("file", "frames_file"):
                name = fact.get(key)
                if name and os.path.isfile(os.path.join(self.dir, name)):
                    target = os.path.join(dest, name)
                    if os.path.exists(target):
                        os.remove(target)
                    shutil.move(os.path.join(self.dir, name), target)
        clips, stills = split_shared(clips, dest), split_shared(stills, dest)
        meta = read_meta(session_dir) or {}
        old_clips = [c for c in meta.get("clips", []) if c.get("file") not in {x["file"] for x in clips}]
        old_stills = [s for s in meta.get("stills", []) if s.get("file") not in {x["file"] for x in stills}]
        meta = {
            "app": "Plantar Pose Analysis", "version": 1, "test": self.test or meta.get("test", ""),
            "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "recorded": self.created, "time_zero": TIME_ZERO,
            "cameras": [{"stream": s, "views": list(v), "source": src.label,
                         "width": (src.size or (0, 0))[0], "height": (src.size or (0, 0))[1]}
                        for s, v, src in self.streams],
            "clips": old_clips + clips, "stills": old_stills + stills,
        }
        write_meta(session_dir, meta)
        shutil.rmtree(self.dir, ignore_errors=True)
        return meta

    def discard(self):
        if self.closed:
            return
        self.closed = True
        self._drop_sinks()
        with self._lock:
            writers = list(self._writers.values())
            self._writers.clear()
        for w in writers:
            threading.Thread(target=w.abort, daemon=True).start()
        folder = self.dir

        def remove():
            for th in list(self._closers) + list(self._jobs):
                th.join(timeout=30.0)
            time.sleep(0.3)
            shutil.rmtree(folder, ignore_errors=True)

        threading.Thread(target=remove, name="camera-discard", daemon=True).start()


def _view_name(name, stream, view):
    """front_side_EyesOpen.mp4 -> front_EyesOpen.mp4 (view 'front')."""
    prefix = stream + "_"
    rest = name[len(prefix):] if name.startswith(prefix) else name
    return "%s_%s" % (view, rest)


def split_shared(facts, folder):
    """1.2: what ONE camera recorded for both views is saved once per view - front_<name> and side_<name>
    (identical copies of the same pictures, each fact names the other in "same_as"). Facts of a camera that
    feeds one view only are returned unchanged. Works on the files in `folder`."""
    out = []
    for fact in facts:
        views = [v for v in (fact.get("views") or []) if v in VIEWS]
        if len(views) < 2:
            out.append(fact)
            continue
        stream = fact.get("stream") or "_".join(views)
        made = []
        for view in views:
            new = dict(fact, views=[view], stream=view, camera=stream)
            for key in ("file", "frames_file"):
                if fact.get(key):
                    new[key] = _view_name(fact[key], stream, view)
            made.append(new)
        for key in ("file", "frames_file"):
            name = fact.get(key)
            if not name:
                continue
            src = os.path.join(folder, name)
            if not os.path.isfile(src):
                continue
            for k, new in enumerate(made):
                target = os.path.join(folder, new[key])
                if os.path.abspath(target) == os.path.abspath(src):
                    continue
                if os.path.exists(target):
                    os.remove(target)
                if k == len(made) - 1:
                    os.replace(src, target)              # the last view takes the recorded file itself
                else:
                    shutil.copy2(src, target)
        for new in made:
            new["same_as"] = next(m["file"] for m in made if m is not new)
        out.extend(made)
    return out


# =====================================================================================================
# What is in a session folder
# =====================================================================================================
def camera_dir(session_dir):
    return os.path.join(session_dir, CAMERA_FOLDER)


def read_meta(session_dir):
    path = os.path.join(camera_dir(session_dir), META_NAME)
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def write_meta(session_dir, meta):
    folder = camera_dir(session_dir)
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, META_NAME + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    os.replace(tmp, os.path.join(folder, META_NAME))


def has_recordings(session_dir):
    meta = read_meta(session_dir)
    return bool(meta and (meta.get("clips") or meta.get("stills")))


def summary(session_dir):
    """{'clips', 'stills', 'seconds', 'bytes', 'cameras'} of a session's Camera folder (zeros when none)."""
    meta = read_meta(session_dir) or {}
    folder = camera_dir(session_dir)
    size = 0
    for fact in list(meta.get("clips", [])) + list(meta.get("stills", [])):
        for key in ("file", "frames_file"):
            try:
                size += os.path.getsize(os.path.join(folder, fact.get(key) or ""))
            except OSError:
                pass
    return {"clips": len(meta.get("clips", [])), "stills": len(meta.get("stills", [])),
            "seconds": round(sum(float(c.get("duration_s") or 0) for c in meta.get("clips", [])), 1),
            "bytes": size, "cameras": [c.get("source", "") for c in meta.get("cameras", [])]}


def cleanup_stale(max_age_h=24.0):
    """Remove temporary camera folders a crashed run left behind (older than a day)."""
    root = tempfile.gettempdir()
    now = time.time()
    try:
        names = os.listdir(root)
    except OSError:
        return 0
    removed = 0
    for name in names:
        if not name.startswith(TMP_PREFIX):
            continue
        path = os.path.join(root, name)
        try:
            if os.path.isdir(path) and now - os.path.getmtime(path) > max_age_h * 3600:
                shutil.rmtree(path, ignore_errors=True)
                removed += 1
        except OSError:
            pass
    return removed
