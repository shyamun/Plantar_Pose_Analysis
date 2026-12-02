"""Pressure-mat link: reads the Arduino on a background thread.

Two firmware formats are understood, and the right one is found by itself:

* binary (Plantar_data_collection_binary.ino, 1 000 000 baud) - the fast one:
      A5 5A | rows | cols | frame no. (uint32) | scan start us (uint32) | scan end us (uint32)
      | rows*cols values (uint16, row by row) | checksum (uint16)
  All numbers little-endian; checksum = sum of the bytes from `rows` to the last value, mod 65536.
  Every frame carries the Arduino's own clock, so its time is the moment it was MEASURED,
  not the moment it reached the PC.

* text (the original sketch, 115 200 baud): START / 16 lines "v,v,...,v" / END.
  These frames are timed on arrival, as before.

Frame times are given on the PC's time.perf_counter() clock either way, so the rest of
the app keeps comparing them with perf_counter() values exactly as it did.
"""
import collections
import threading
import time

import numpy as np

BINARY_BAUD = 1_000_000
TEXT_BAUD = 115_200
SYNC = b"\xA5\x5A"
HEAD_LEN = 2 + 2 + 12                     # sync + rows/cols + frame/start/end
DETECT_S = 3.5                            # opening the port restarts the Uno: ~2 s before data
NO_DATA_S = 5.0                           # silence after data had been flowing
USB_LATENCY_S = 0.001                     # USB-serial chip forwarding (small, nearly constant)

_last_mode = {}                           # port -> "binary" / "text": try that one first next time


class MatFrame:
    __slots__ = ("matrix", "t", "arrival", "number", "scan_s")

    def __init__(self, matrix, t, arrival, number=None, scan_s=None):
        self.matrix = matrix                # float array (rows, cols), raw ADC values
        self.t = t                          # perf_counter time the frame was measured (middle of the scan)
        self.arrival = arrival              # perf_counter time it was received
        self.number = number                # Arduino frame counter (binary firmware only)
        self.scan_s = scan_s                # how long the scan took (binary firmware only)


class ClockMap:
    """Arduino micros() -> PC perf_counter.

    Every packet gives one pair (Arduino time it finished, PC time it arrived). The arrival is
    late by the sending time plus a random delay (USB, the reader thread), never early, so the
    LOWEST arrival-minus-Arduino values are the true offset. Those minima are taken per half
    second and a straight line is fitted through them, which also follows the small rate
    difference between the Arduino's clock and the PC's.
    """

    BIN_S = 0.5
    KEEP_S = 30.0

    def __init__(self):
        self.bins = collections.OrderedDict()   # bin index -> (x, offset)
        self.fit = None                         # (c0, c1): offset(x) = c0 + c1 * x
        self.dirty = False

    def add(self, x, offset):
        k = int(x // self.BIN_S)
        cur = self.bins.get(k)
        if cur is None or offset < cur[1]:
            self.bins[k] = (x, offset)
            self.dirty = True
        while self.bins and next(iter(self.bins)) < k - int(self.KEEP_S / self.BIN_S):
            self.bins.popitem(last=False)
            self.dirty = True

    def _refit(self):
        pts = np.array(list(self.bins.values()), dtype=np.float64)
        if len(pts) >= 4 and pts[-1, 0] - pts[0, 0] >= 2.0:
            c1, c0 = np.polyfit(pts[:, 0] - pts[0, 0], pts[:, 1], 1)
            self.fit = (c0 - c1 * pts[0, 0], c1)
        else:
            self.fit = (float(pts[:, 1].min()), 0.0)
        self.dirty = False

    def to_pc(self, x):
        if self.dirty or self.fit is None:
            self._refit()
        c0, c1 = self.fit
        return x + c0 + c1 * x


class MatLink:
    """Open with MatLink(port).start(); then poll .read() (new frames) or .latest()."""

    def __init__(self, port, status=None, max_queue=4000):
        self.port = str(port)
        self.status = status or (lambda msg: None)
        self.mode = None                    # "binary" / "text" once data flows
        self.error = None                   # text when the link failed (port lost, no data)
        self.dropped = 0                    # binary: frames the Arduino sent that never arrived
        self.bad_packets = 0
        self.frames_received = 0
        self._ser = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._queue = collections.deque(maxlen=max_queue)
        self._listeners = []                # extra queues that get every frame too (core/mat_hub.py)
        self._latest = None
        self._thread = None
        self._clock = ClockMap()
        self._wrap = 0
        self._last_raw_us = None
        self._last_number = None
        self._last_t = None

    # ------------------------------------------------------------------ public
    def start(self):
        self._thread = threading.Thread(target=self._run, name="MatLink", daemon=True)
        self._thread.start()
        return self

    def close(self):
        self._stop.set()
        ser = self._ser
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.5)

    def read(self, timeout=0.0):
        """All frames received since the last call (oldest first). Waits up to `timeout` s for one."""
        end = time.perf_counter() + timeout
        while True:
            with self._lock:
                if self._queue:
                    out = list(self._queue)
                    self._queue.clear()
                    return out
            if self.error or time.perf_counter() >= end:
                return []
            time.sleep(0.002)

    def latest(self):
        """Newest frame or None."""
        with self._lock:
            return self._latest

    @property
    def alive(self):
        """True while the reader thread runs (it ends when the link failed or was closed)."""
        return self._thread is not None and self._thread.is_alive()

    def add_listener(self, q):
        """q (a deque) gets every frame from now on, besides the link's own queue."""
        with self._lock:
            if q not in self._listeners:
                self._listeners.append(q)

    def remove_listener(self, q):
        with self._lock:
            self._listeners = [x for x in self._listeners if x is not q]

    @property
    def fps(self):
        with self._lock:
            q = list(self._queue)
        return None if len(q) < 2 or q[-1].t <= q[0].t else (len(q) - 1) / (q[-1].t - q[0].t)

    def describe(self):
        if self.mode == "binary":
            return "fast binary (1 000 000 baud, Arduino timestamps)"
        if self.mode == "text":
            return "text (115 200 baud, timed on arrival)"
        return "connecting"

    # ------------------------------------------------------------------ thread
    def _run(self):
        try:
            import serial
        except ImportError:
            self.error = "pyserial is not installed (python -m pip install pyserial)."
            return
        order = ["binary", "text"]
        if _last_mode.get(self.port) == "text":
            order.reverse()
        try:
            for i, mode in enumerate(order):
                if self._stop.is_set():
                    return
                if self._try_mode(serial, mode, last=(i == len(order) - 1)):
                    return
            if not self._stop.is_set() and not self.error:
                self.error = ("No valid sensor packets received from %s. Check the mat connection, the selected "
                              "COM port, and that the Arduino has the mat program on it." % self.port)
        except Exception as exc:                            # port vanished, access denied, ...
            if not self._stop.is_set():
                if self._ser is None:
                    self.error = ("Could not open the serial port %s. Check that the mat is plugged in, that "
                                  "Settings has the right COM port, and that no other program (e.g. the Arduino "
                                  "Serial Monitor) is using it.\n\nSerial error: %s" % (self.port, exc))
                else:
                    self.error = ("Arduino / pressure mat disconnected during the test. "
                                  "The test was stopped and no data was saved.\n\nSerial error: %s" % exc)
        finally:
            try:
                if self._ser is not None:
                    self._ser.close()
            except Exception:
                pass

    def _open(self, serial, baud):
        if self._ser is not None:
            try:
                self._ser.close()
            except Exception:
                pass
        ser = serial.Serial(self.port, baud, timeout=0.02)
        self._ser = ser
        try:
            self._ser.reset_input_buffer()
        except Exception:
            pass
        return self._ser

    def _try_mode(self, serial, mode, last):
        """Read in this format. False if nothing valid arrived in DETECT_S (wrong format)."""
        ser = self._open(serial, BINARY_BAUD if mode == "binary" else TEXT_BAUD)
        parse = self._parse_binary if mode == "binary" else self._parse_text
        buf = bytearray()
        state = {"in_packet": False, "rows": []}
        t_open = time.perf_counter()
        last_frame = None
        while not self._stop.is_set():
            chunk = ser.read(max(1, min(ser.in_waiting, 65536)))
            now = time.perf_counter()
            if chunk:
                buf += chunk
                got = parse(buf, now, state)
                if got:
                    if self.mode is None:
                        self.mode = mode
                        _last_mode[self.port] = mode
                        self.status("Pressure mat connected: " + self.describe())
                    last_frame = now
            if self.mode is None:
                if now - t_open > DETECT_S:
                    return False                            # try the other format
            elif last_frame is not None and now - last_frame > NO_DATA_S:
                self.error = ("The pressure mat stopped sending data. The test was stopped and no data was "
                              "saved. Check the USB cable.")
                return True
        return True

    def _push(self, frame):
        with self._lock:
            self._queue.append(frame)
            self._latest = frame
            for q in self._listeners:
                q.append(frame)
        self.frames_received += 1

    # ------------------------------------------------------------------ binary
    def _parse_binary(self, buf, now, _state):
        got = 0
        while True:
            i = buf.find(SYNC)
            if i < 0:
                del buf[:max(0, len(buf) - 1)]
                return got
            if i:
                del buf[:i]
            if len(buf) < HEAD_LEN:
                return got
            rows, cols = buf[2], buf[3]
            if not (2 <= rows <= 64 and 2 <= cols <= 64):
                del buf[:2]
                self.bad_packets += 1
                continue
            n = rows * cols
            total = HEAD_LEN + 2 * n + 2
            if len(buf) < total:
                return got
            body = bytes(buf[2:total - 2])
            check = buf[total - 2] | (buf[total - 1] << 8)
            if (sum(body) & 0xFFFF) != check:
                del buf[:2]                                 # not a real packet start: look further
                self.bad_packets += 1
                continue
            number = int.from_bytes(body[2:6], "little")
            t_start = int.from_bytes(body[6:10], "little")
            t_end = int.from_bytes(body[10:14], "little")
            values = np.frombuffer(body, dtype="<u2", count=n, offset=14).astype(np.float64).reshape(rows, cols)
            del buf[:total]
            self._binary_frame(values, number, t_start, t_end, total, now)
            got += 1

    def _unwrap(self, raw_us):
        if self._last_raw_us is not None and raw_us < self._last_raw_us and self._last_raw_us - raw_us > 2 ** 31:
            self._wrap += 1                                  # micros() rolls over every ~71.6 minutes
        self._last_raw_us = raw_us
        return (self._wrap * 2 ** 32 + raw_us) * 1e-6

    def _binary_frame(self, values, number, t_start_raw, t_end_raw, nbytes, arrival):
        if self._last_number is not None:
            gap = (number - self._last_number) & 0xFFFFFFFF
            if 1 < gap < 1_000_000:
                self.dropped += gap - 1
            elif gap == 0 or gap >= 1_000_000:              # the Arduino restarted: new clock
                self._clock = ClockMap()
                self._wrap, self._last_raw_us = 0, None
        self._last_number = number
        scan_s = ((t_end_raw - t_start_raw) & 0xFFFFFFFF) * 1e-6
        t_end = self._unwrap(t_end_raw)
        send_s = nbytes * 10.0 / BINARY_BAUD                # 8 data bits + start + stop per byte
        self._clock.add(t_end, arrival - send_s - USB_LATENCY_S - t_end)
        t = self._clock.to_pc(t_end - scan_s / 2.0)         # middle of the scan
        if self._last_t is not None and t <= self._last_t:  # the fit moved a little: keep time running forward
            t = self._last_t + 1e-6
        self._last_t = t
        self._push(MatFrame(values, t, arrival, number, scan_s))

    # -------------------------------------------------------------------- text
    def _parse_text(self, buf, now, state):
        got = 0
        while True:
            j = buf.find(b"\n")
            if j < 0:
                if len(buf) > 65536:
                    del buf[:]
                return got
            line = bytes(buf[:j]).decode("utf-8", errors="ignore").strip()
            del buf[:j + 1]
            if line == "START":
                state["in_packet"], state["rows"] = True, []
            elif line == "END" and state["in_packet"]:
                state["in_packet"] = False
                mat = parse_text_rows(state["rows"])
                state["rows"] = []
                if mat is not None:
                    self._push(MatFrame(mat, now, now))
                    got += 1
            elif state["in_packet"] and line:
                state["rows"].append(line)


def parse_text_rows(rows):
    """['v,v,v', ...] -> float array, or None if malformed or ragged."""
    try:
        mat = [[int(v) for v in line.split(",")] for line in rows if line.strip()]
    except ValueError:
        return None
    if len(mat) < 2 or any(len(r) != len(mat[0]) for r in mat) or len(mat[0]) < 2:
        return None
    return np.asarray(mat, dtype=np.float64)
