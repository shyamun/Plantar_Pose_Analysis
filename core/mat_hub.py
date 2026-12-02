"""
core/mat_hub.py - ONE connection to the pressure mat for the whole app.

Why
    The live preview is on from the moment the app opens, and a COM port can be opened only once. So the
    preview and the tests share a connection instead of each opening their own:

        idle preview   hub.poll() keeps the port open (and opens it again after the mat was unplugged) and
                       hub.snapshot() gives the newest frame, or says why there is none
        a test         link = open_link(port)  - a MatTap with the methods the capture modules already use on
                       a MatLink (read / latest / error / dropped / close). It is fed by the open connection,
                       so the test starts on live data without the 2 s Arduino restart a fresh open causes.

    When "mat live data" is off in Settings nothing is kept open: open_link() opens the port for the test and
    close() releases it, exactly as before.

    While the preview holds the port no other program can use it (Arduino IDE upload / Serial Monitor, a
    second copy of the app, the older Plantar Analysis app). Switch "Mat live data" off, or close this app.

Demo Mat
    No port is involved: the preview shows a standing demo subject, and the capture modules make their own
    demo frames as they always did.
"""
import collections
import threading
import time

from core.mat_link import MatLink

RETRY_S = 2.0            # a mat that could not be reached is tried again after this
FRESH_S = 1.0            # a frame older than this is not "live"


class MatTap:
    """A test's view of the shared connection. Same methods as MatLink."""

    def __init__(self, hub, link, status=None):
        self._hub = hub
        self._link = link
        self._status = status or (lambda msg: None)
        self._q = collections.deque(maxlen=4000)
        self._closed = False
        self._dropped0 = link.dropped
        self._bad0 = link.bad_packets
        self._count0 = link.frames_received
        self.port = link.port
        link.add_listener(self._q)

    def start(self):
        return self

    @property
    def error(self):
        return self._link.error

    @property
    def mode(self):
        return self._link.mode

    @property
    def dropped(self):
        return self._link.dropped - self._dropped0

    @property
    def bad_packets(self):
        return self._link.bad_packets - self._bad0

    @property
    def frames_received(self):
        return self._link.frames_received - self._count0

    @property
    def fps(self):
        with self._link._lock:
            q = list(self._q)
        return None if len(q) < 2 or q[-1].t <= q[0].t else (len(q) - 1) / (q[-1].t - q[0].t)

    def describe(self):
        return self._link.describe()

    def latest(self):
        return self._link.latest()

    def read(self, timeout=0.0):
        """All frames received since the last call (oldest first). Waits up to `timeout` s for one."""
        end = time.perf_counter() + timeout
        while True:
            with self._link._lock:
                if self._q:
                    out = list(self._q)
                    self._q.clear()
                    return out
            if self._closed or self._link.error or time.perf_counter() >= end:
                return []
            time.sleep(0.002)

    def close(self):
        if not self._closed:
            self._closed = True
            self._hub._release(self)


class MatHub:
    def __init__(self, link_factory=None):
        self.link_factory = link_factory or MatLink
        self._lock = threading.RLock()
        self._link = None
        self._taps = []
        self._port = ""
        self._demo = False
        self._idle = False
        self._retry_at = 0.0
        self._last_error = ""
        self._t0 = time.perf_counter()
        self._rate = (time.perf_counter(), 0, 0.0)      # (time, frames then, frames per second)

    # ------------------------------------------------------------------ settings
    def configure(self, port, demo=False, idle=False):
        """port: the COM port from Settings; demo: Demo Mat; idle: keep the mat live while no test runs."""
        with self._lock:
            port = str(port or "").strip()
            changed = port != self._port or bool(demo) != self._demo
            self._port, self._demo, self._idle = port, bool(demo), bool(idle)
            if not self._taps and (changed or not self._idle or self._demo):
                self._close_link()
            if changed:
                self._last_error = ""
            self._retry_at = 0.0

    @property
    def idle_enabled(self):
        return self._idle

    @property
    def busy(self):
        """True while a test reads the mat."""
        with self._lock:
            return bool(self._taps)

    # ------------------------------------------------------------------ idle preview
    def poll(self):
        """Keep the connection open while idle (call it regularly from the GUI thread). Never blocks."""
        with self._lock:
            if self._demo or not self._idle or self._taps or not self._port:
                return
            now = time.perf_counter()
            link = self._link
            if link is not None and (link.error or not link.alive):
                if link.error:
                    self._last_error = link.error
                self._close_link(wait=False)
                self._retry_at = now + RETRY_S
                link = None
            if link is None and now >= self._retry_at:
                self._link = self.link_factory(self._port, status=self._relay).start()
                self._retry_at = now + RETRY_S

    def snapshot(self):
        """{'state', 'matrix', 'text', 'detail', 'fps'} for the idle preview.

        state   off         live data while idle is switched off
                demo        Demo Mat: matrix is a standing demo subject
                live        matrix is the newest frame of the mat
                connecting  the port is being opened / the Arduino is starting (first attempt)
                error       not connected - text says so, detail says why
        """
        with self._lock:
            if self._demo:
                if not self._idle:
                    return {"state": "off", "matrix": None, "text": "", "detail": "", "fps": 0.0}
                from demo_mat import generate_matrix
                matrix = generate_matrix(time.perf_counter() - self._t0, "STATIC", mode="static")
                return {"state": "demo", "matrix": matrix, "text": "Demo Mat", "detail": "", "fps": 20.0}
            if not self._idle and not self._taps:
                return {"state": "off", "matrix": None, "text": "", "detail": "", "fps": 0.0}
            if not self._port:
                return {"state": "error", "matrix": None, "text": "Pressure mat not connected",
                        "detail": "No COM port is set. Choose one in Settings.", "fps": 0.0}
            link = self._link
            now = time.perf_counter()
            if link is not None and not link.error and link.mode:
                frame = link.latest()
                if frame is not None and now - frame.arrival <= FRESH_S:
                    self._last_error = ""
                    return {"state": "live", "matrix": frame.matrix, "text": self._port,
                            "detail": link.describe(), "fps": self._fps(link, now)}
            error = (link.error if link is not None and link.error else "") or self._last_error
            if error:
                return {"state": "error", "matrix": None, "text": "Pressure mat not connected",
                        "detail": short_reason(error, self._port), "fps": 0.0}
            return {"state": "connecting", "matrix": None, "text": "Connecting to the pressure mat",
                    "detail": "%s - the Arduino takes about 2 s to start." % self._port, "fps": 0.0}

    def _fps(self, link, now):
        t, count, rate = self._rate
        if now - t >= 1.0:
            got = link.frames_received
            rate = max(0.0, (got - count) / (now - t)) if got >= count else 0.0
            self._rate = (now, got, rate)
        return rate

    # ------------------------------------------------------------------ tests
    def acquire(self, port, status=None):
        """The mat for a test: a MatTap on the open connection, or on a new one when none is usable."""
        port = str(port)
        with self._lock:
            link = self._link
            usable = link is not None and link.port == port and not link.error and link.alive
            if not usable:
                if link is not None and not self._taps:
                    self._close_link()
                link = self.link_factory(port, status=self._relay).start()
                if not self._taps:
                    self._link = link
            tap = MatTap(self, link, status)
            self._taps.append(tap)
        if usable and link.mode and status is not None:
            status("Pressure mat connected: " + link.describe())     # the line a fresh open would log
        return tap

    def _release(self, tap):
        with self._lock:
            if tap in self._taps:
                self._taps.remove(tap)
            link = tap._link
            link.remove_listener(tap._q)
            if any(t._link is link for t in self._taps):
                return                                   # another test still reads this connection
            keep = (link is self._link and self._idle and not self._demo and link.port == self._port
                    and not link.error and link.alive)
            if keep:
                return
            if link is self._link:
                if link.error:
                    self._last_error = link.error
                self._link = None
                self._retry_at = time.perf_counter() + (RETRY_S if link.error else 0.3)
        link.close()                                     # as before: the port is free once the test has ended

    def _relay(self, msg):
        with self._lock:
            taps = list(self._taps)
        for tap in taps:
            try:
                tap._status(msg)
            except Exception:
                pass

    def _close_link(self, wait=True):
        link, self._link = self._link, None
        if link is None:
            return
        if wait:
            link.close()
        else:                                            # a dead link: its thread has ended or is ending
            threading.Thread(target=link.close, name="MatLink-close", daemon=True).start()

    def close(self):
        """App exit."""
        with self._lock:
            self._idle = False
            if not self._taps:
                self._close_link()


def short_reason(error, port=""):
    """A MatLink error text (written for a test that had to stop) as one line for the idle preview."""
    low = str(error or "").lower()
    name = port or "the port"
    if "pyserial" in low:
        return "pyserial is not installed (python -m pip install pyserial)."
    if "could not open" in low:
        return "%s could not be opened. Check the USB cable, the COM port in Settings, and that no other " \
               "program is using it." % name
    if "no valid sensor packets" in low:
        return "%s is open but sends no mat data. Is it the right COM port?" % name
    if "stopped sending" in low or "disconnected" in low:
        return "The mat stopped sending data. Check the USB cable."
    return str(error).splitlines()[0][:160] if error else ""


# ---------------------------------------------------------------------------------------------------------
# The app has one hub. The capture modules reach it through open_link() so their signatures stay as they are.
# ---------------------------------------------------------------------------------------------------------
_HUB = MatHub()


def hub():
    return _HUB


def open_link(port, status=None):
    """Drop-in for MatLink(port, status=status).start() in the capture modules."""
    return _HUB.acquire(port, status)
