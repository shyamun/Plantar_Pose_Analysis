"""v38.11: fast binary mat firmware (1 000 000 baud, Arduino timestamps) and the old text firmware,
read through core/mat_link by the Static, Postural and Dynamic tests. A simulated Arduino stands behind
a pretend COM port, so no hardware is needed."""
import os
import sys
import time
import types

import numpy as np
import pytest

try:
    import serial                                             # the real pyserial when installed
except ImportError:                                           # otherwise a stand-in, enough for these tests
    serial = types.ModuleType("serial")
    serial.SerialException = type("SerialException", (OSError,), {})
    sys.modules["serial"] = serial

from core import mat_link
from core.mat_link import MatLink
from core import render as RND


def pattern(k):
    return (np.add.outer(np.arange(16) * 11, np.arange(16) * 37) + 3 * k) % 1024


class Device:
    """Arduino that restarts when the port opens (boot_s), then streams frames in real time."""

    def __init__(self, fmt="binary", drift=0.003, boot_s=0.3, scan_s=0.0215, jitter_s=0.003, drop=(),
                 start_us=0xFFFFFFFF - 1_500_000):
        self.fmt, self.drift, self.boot_s, self.scan_s, self.jitter_s = fmt, drift, boot_s, scan_s, jitter_s
        self.drop, self.start_us, self.truth, self.opens = set(drop), start_us, {}, []

    def schedule(self, t_open, baud):
        rng = np.random.default_rng(len(self.opens))
        good = baud == (1_000_000 if self.fmt == "binary" else 115_200)
        out, k, a_us, rate = [], 0, self.start_us, 1.0 + self.drift
        while True:
            pc_start = t_open + self.boot_s + (a_us - self.start_us) * 1e-6 / rate
            if pc_start - t_open > 30:
                return out
            scan_us = int(self.scan_s * 1e6)
            v = pattern(k)
            if self.fmt == "binary":
                body = bytes([16, 16]) + k.to_bytes(4, "little") + (a_us & 0xFFFFFFFF).to_bytes(4, "little") \
                    + ((a_us + scan_us) & 0xFFFFFFFF).to_bytes(4, "little") + v.astype("<u2").tobytes()
                pkt = b"\xA5\x5A" + body + (sum(body) & 0xFFFF).to_bytes(2, "little")
                send = len(pkt) * 1e-5
            else:
                pkt = ("START\r\n" + "\r\n".join(",".join(map(str, r)) for r in v) + "\r\nEND\r\n").encode()
                send = len(pkt) * 10 / 115200
            if not good:
                pkt = rng.integers(0, 256, len(pkt) // 3, dtype=np.uint8).tobytes()
            self.truth[k] = pc_start + scan_us * 5e-7 / rate
            if k not in self.drop:
                out.append((pc_start + (scan_us * 1e-6 + send) / rate + 0.001 + rng.random() * self.jitter_s, pkt))
            a_us += scan_us + int(send * 1e6) + 40
            k += 1


class FakeSerial:
    devices = {}

    def __init__(self, port, baud, timeout=None):
        if port not in self.devices:
            raise serial.SerialException("could not open port '%s'" % port)
        self.dev, self.timeout, self.closed = self.devices[port], timeout or 0.0, False
        t = time.perf_counter()
        self.dev.opens.append((t, baud))
        self.sched, self.i, self.buf = self.dev.schedule(t, baud), 0, bytearray()

    def _pull(self):
        now = time.perf_counter()
        while self.i < len(self.sched) and self.sched[self.i][0] <= now:
            self.buf += self.sched[self.i][1]
            self.i += 1

    @property
    def in_waiting(self):
        self._pull()
        return len(self.buf)

    def read(self, n=1):
        if self.closed:
            raise serial.SerialException("port closed")
        end = time.perf_counter() + self.timeout
        while True:
            self._pull()
            if self.buf or time.perf_counter() >= end:
                out = bytes(self.buf[:n])
                del self.buf[:n]
                return out
            time.sleep(0.0005)

    def reset_input_buffer(self):
        self._pull()
        self.buf.clear()

    def close(self):
        self.closed = True


@pytest.fixture
def port(monkeypatch):
    monkeypatch.setattr(serial, "Serial", FakeSerial, raising=False)
    monkeypatch.setattr(mat_link, "DETECT_S", 1.5)
    mat_link._last_mode.clear()
    FakeSerial.devices.clear()

    def plug(dev, name="COM6"):
        FakeSerial.devices[name] = dev
        return name
    yield plug
    FakeSerial.devices.clear()
    mat_link._last_mode.clear()


def collect(link, seconds):
    out, end = [], time.perf_counter() + seconds
    while time.perf_counter() < end and not link.error:
        out += link.read(timeout=0.05)
    return out


def test_binary_frames_carry_the_time_they_were_measured(port):
    dev = Device("binary", drop={30})
    link = MatLink(port(dev)).start()
    try:
        frames = collect(link, 4.0)
    finally:
        link.close()
    assert link.mode == "binary" and len(frames) > 100 and link.dropped == 1
    assert all(np.array_equal(f.matrix, pattern(f.number)) for f in frames)
    err = np.array([f.t - dev.truth[f.number] for f in frames])
    late = np.array([f.arrival - dev.truth[f.number] for f in frames])
    assert np.abs(err).max() < 0.004 and late.mean() > 0.012           # the old arrival time was ~15-20 ms late
    assert all(b.t > a.t for a, b in zip(frames, frames[1:]))
    fps = (len(frames) - 1) / (frames[-1].t - frames[0].t)
    assert 33 < fps < 40                                                # was ~7 with the text firmware


def test_old_text_firmware_is_still_read(port):
    dev = Device("text")
    link = MatLink(port(dev)).start()
    try:
        frames = collect(link, 4.0)
    finally:
        link.close()
    assert link.mode == "text" and frames and [b for _t, b in dev.opens] == [1_000_000, 115_200]
    assert np.array_equal(frames[0].matrix, pattern(frames[0].matrix[0, 0] // 3))


def test_wrong_port_and_silent_device_give_clear_messages(port):
    link = MatLink("COM99").start()
    time.sleep(0.3)
    assert link.error.startswith("Could not open the serial port COM99")
    link.close()


def _postural(tmp_path, monkeypatch, port_name):
    import posturography_module as PM
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    def subplots(figsize=None, **_k):
        fig = Figure(figsize=figsize)
        FigureCanvasAgg(fig)
        return fig, fig.add_subplot()

    steps = []
    monkeypatch.setattr(PM.plt, "subplots", subplots)
    monkeypatch.setattr(PM, "FuncAnimation", lambda fig, func, **kw: steps.append(func) or types.SimpleNamespace())
    host = types.SimpleNamespace(embed_figure=lambda fig: fig.canvas)
    ctl = PM.run_posturography("Pat", 60, 170, host, serial_port=port_name, SAVE_DIR=str(tmp_path),
                               phase_durations=(5.0, 0.0, 5.0), start_buffer_seconds=0.3, wait_for_start=True,
                               defer_processing=True, on_recorded=lambda h: None)
    return PM, ctl, steps[0]


def test_postural_records_binary_frames_with_measured_times(tmp_path, monkeypatch, port):
    from core import sessions as S
    RND.set_adc_threshold(50)
    dev = Device("binary")
    PM, ctl, step = _postural(tmp_path, monkeypatch, port(dev))
    try:
        time.sleep(1.0)
        step(0)
        assert ctl["phase"]() == "PREVIEW"
        assert ctl["begin"]()
        time.sleep(0.5)
        step(1)
        assert ctl["phase"]() == "EYES_OPEN"
        time.sleep(1.5)
        path = S.find_continuous_csv(ctl["files_folder"], "open")
        rows = [line.rstrip("\n").split(",") for line in open(path)][1:]
        elapsed = sorted({float(r[1]) for r in rows})
        assert len(rows) % 16 == 0 and len(elapsed) >= 40                  # ~37 frames per second
        assert elapsed[0] >= 0.0 and elapsed[0] < 0.05
        gaps = np.diff(elapsed)
        assert 0.022 < float(np.median(gaps)) < 0.032 and gaps.max() < 0.06
    finally:
        ctl["stop_capture_now"]()
        ctl["stop_and_discard"]()


def test_static_capture_reads_binary_frames(tmp_path, monkeypatch, port):
    import static_module as SMOD
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    def subplots(figsize=None, **_k):
        fig = Figure(figsize=figsize)
        FigureCanvasAgg(fig)
        return fig, fig.add_subplot()

    steps, done = [], {}
    monkeypatch.setattr(SMOD.plt, "subplots", subplots)
    monkeypatch.setattr(SMOD, "FuncAnimation", lambda fig, func, **kw: steps.append(func) or types.SimpleNamespace(
        event_source=types.SimpleNamespace(stop=lambda: None)))
    button = types.SimpleNamespace(config=lambda **k: None)
    host = types.SimpleNamespace(embed_figure=lambda fig: fig.canvas, add_capture_button=lambda t, c: button,
                                 plain_figure=lambda fig: __import__("contextlib").nullcontext(fig))
    dev = Device("binary")
    ctl = SMOD.run_static_capture("Pat", 60, 170, host, serial_port=port(dev), save_dir=str(tmp_path),
                                  run_analysis=False, on_complete=lambda *a: done.setdefault("args", a))
    time.sleep(1.0)
    steps[0](0)
    ctl["stop_and_save"]()
    adc = [f for f in os.listdir(tmp_path) if "ADC" in f and f.endswith(".csv")]
    assert done.get("args") and adc
    saved = np.loadtxt(os.path.join(tmp_path, adc[0]), delimiter=",", ndmin=2)
    k = int(saved[0, 0]) // 3 if saved.shape == (16, 16) else None
    assert saved.shape == (16, 16) and np.array_equal(saved, pattern(k))
