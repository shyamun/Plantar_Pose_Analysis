"""Plantar Pose Analysis - the parts added to Plantar Analysis v38.11:

    core/mat_hub.py     one mat connection shared by the always-on preview and the tests
    core/camera.py      cameras: preview, a clip per recorded phase, stills, save / discard
    pose/               OpenPose with the box tracker - here with a stand-in network that reads coloured joint dots
                        from the picture it is given, so crops, scaling, the tracker and the real output parser
                        all do their real work
    the main window     live view while idle (both toggles), a test records the camera into <session>/Camera,
                        the pose queue analyses it, the Pose Analysis page shows it
"""
import collections
import json
import math
import os
import threading
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from core import camera as CAM
from core import mat_hub as MH
from pose import analysis as A
from pose import clips as C
from pose import media as M
from pose.engine import MODELS, PoseEngine

B25 = MODELS["BODY_25"]


# =====================================================================================================
# a picture-reading stand-in for the OpenPose network
# =====================================================================================================
COLORS = [(40 + (p % 5) * 50, 40 + (p // 5) * 50, 250) for p in range(25)]      # BGR of joint p's dot


def figure(cx, knee_r, knee_l, lean, h=720.0, scale=1.0):
    """BODY_25 joints (x, y) in pixels of a picture `h` tall: a person facing right, knees bent to the given
    hip-knee-ankle angles (180 = straight), trunk leaning `lean` degrees."""
    s = 0.33 * scale
    up = np.array([math.sin(math.radians(lean)), -math.cos(math.radians(lean))])
    side = np.array([math.cos(math.radians(lean)), math.sin(math.radians(lean))])
    mid_hip = np.array([cx, 0.47])
    neck = mid_hip + up * s * 0.75
    kp = np.zeros((25, 2))
    kp[8], kp[1] = mid_hip, neck
    kp[0] = neck + up * s * 0.28
    kp[15], kp[16] = kp[0] + side * -0.02 + up * 0.02, kp[0] + side * 0.02 + up * 0.02
    kp[17], kp[18] = kp[0] + side * -0.045, kp[0] + side * 0.045
    kp[2], kp[5] = neck - side * s * 0.25, neck + side * s * 0.25
    kp[3], kp[6] = kp[2] + np.array([-0.01, s * 0.38]), kp[5] + np.array([0.01, s * 0.38])
    kp[4], kp[7] = kp[3] + np.array([0.0, s * 0.36]), kp[6] + np.array([0.0, s * 0.36])
    kp[9], kp[12] = mid_hip - side * s * 0.14, mid_hip + side * s * 0.14
    # the legs spread apart (a side view would put the knees on top of each other, and the stand-in network
    # below reads every joint as its own coloured dot)
    for hip, knee, ank, ang, swing, big, small, heel in ((9, 10, 11, knee_r, -0.25, 22, 23, 24),
                                                         (12, 13, 14, knee_l, 0.2, 19, 20, 21)):
        thigh = np.array([math.sin(swing), math.cos(swing)])
        kp[knee] = kp[hip] + thigh * s * 0.62
        bend = math.radians(180.0 - ang)
        rot = np.array([[math.cos(bend), -math.sin(bend)], [math.sin(bend), math.cos(bend)]])
        kp[ank] = kp[knee] + rot @ thigh * s * 0.6
        kp[heel] = kp[ank] + np.array([-0.05, 0.10]) * s
        kp[big] = kp[ank] + np.array([0.24, 0.12]) * s
        kp[small] = kp[ank] + np.array([0.17, 0.17]) * s
    return kp * h


def draw_figure(img, pts):
    radius = max(3, int(round(7 * img.shape[0] / 720.0)))
    for p, (x, y) in enumerate(pts):
        cv2.circle(img, (int(round(x)), int(round(y))), radius, COLORS[p], -1, cv2.LINE_8)
    return img


def fake_output(people, in_w, in_h, spec):
    """Network-shaped output (heat maps + part affinity fields) for joints given in input pixels; NaN = not seen."""
    ow, oh = in_w // 8, in_h // 8
    out = np.zeros((spec["channels"], oh, ow), np.float32)
    gy, gx = np.mgrid[0:oh, 0:ow].astype(np.float32)
    px, py = gx * 8 + 3.5, gy * 8 + 3.5
    for kp in people:
        for p in range(spec["n"]):
            if np.isfinite(kp[p]).all():
                out[p] = np.maximum(out[p], np.exp(-((px - kp[p, 0]) ** 2 + (py - kp[p, 1]) ** 2) / (2 * 7.0 ** 2)))
        for k, (a, b) in enumerate(spec["pairs"]):
            if not (np.isfinite(kp[a]).all() and np.isfinite(kp[b]).all()):
                continue
            d = kp[b] - kp[a]
            n = float(np.linalg.norm(d))
            if n < 1e-6:
                continue
            u = d / n
            rx, ry = px - kp[a, 0], py - kp[a, 1]
            along, across = rx * u[0] + ry * u[1], np.abs(rx * u[1] - ry * u[0])
            m = (along >= -4) & (along <= n + 4) & (across <= 8)
            out[spec["map_idx"][k][0]][m] = u[0]
            out[spec["map_idx"][k][1]][m] = u[1]
    out[spec["n"]] = 1 - out[:spec["n"]].max(axis=0)
    return out


class PictureNet:
    """Finds the coloured joint dots in the network input (the picture or the tracker's box, already scaled)."""

    def __init__(self):
        self.blob, self.calls, self.sizes = None, 0, []

    def setInput(self, blob):
        self.blob = blob

    def forward(self):
        img = self.blob[0].transpose(1, 2, 0) * 255.0
        h, w = img.shape[:2]
        kp = np.full((25, 2), np.nan)
        for p, (b, g, r) in enumerate(COLORS):
            # only pixels fully inside a dot (red at full strength): the rim of a dot, blended with the background
            # by the scaling, has the blue / green of another joint's colour
            m = (np.abs(img[..., 0] - b) < 22) & (np.abs(img[..., 1] - g) < 22) & (img[..., 2] >= 240)
            if m.any():
                ys, xs = np.nonzero(m)
                kp[p] = (xs.mean() + 0.5, ys.mean() + 0.5)
        self.calls += 1
        self.sizes.append((w, h))
        return fake_output([kp] if np.isfinite(kp).any() else [], w, h, B25)[None]


def picture_engine():
    return PoseEngine(None, model="BODY_25", net=PictureNet())


def walking(n, fps):
    t = np.arange(n) / fps
    return 160 + 18 * np.sin(2 * np.pi * t), 160 - 18 * np.sin(2 * np.pi * t), 4 * np.sin(np.pi * t)


def write_session_clip(folder, n=60, fps=30.0, size=(1280, 720)):
    """A Camera folder like core/camera.py writes it: one clip of a walking dot figure + camera_meta.json."""
    cam = os.path.join(folder, "Camera")
    os.makedirs(cam, exist_ok=True)
    right, left, lean = walking(n, fps)
    w, h = size
    path = os.path.join(cam, "front_side_Walk.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(n):
        img = np.full((h, w, 3), 30, np.uint8)
        draw_figure(img, figure(w * (0.25 + 0.4 * i / n) / h, right[i], left[i], lean[i], h=h) )
        out.write(img)
    out.release()
    meta = {"test": "Dynamic", "clips": [{"name": "Walk", "label": "Walk", "file": os.path.basename(path),
                                          "views": ["front", "side"], "fps": fps, "frames": n}],
            "stills": []}
    with open(os.path.join(cam, CAM.META_NAME), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return right, left, lean


# =====================================================================================================
# pose pipeline
# =====================================================================================================
def test_engine_box_pass_returns_frame_coordinates():
    img = np.full((720, 1280, 3), 30, np.uint8)
    truth = figure(0.9, 150.0, 172.0, 6.0)
    draw_figure(img, truth)
    eng = picture_engine()
    whole, people = eng.infer(img)
    assert people == 1 and np.isfinite(whole[:, 0]).all()
    assert np.abs(whole[:, :2] - truth).max() < 4.0                      # within about a dot of the truth
    x0, y0 = truth[:, 0].min() - 60, truth[:, 1].min() - 60
    box = (x0, y0, truth[:, 0].max() + 60, truth[:, 1].max() + 60)
    part, _ = eng.infer(img, box=box, in_height=288)
    assert eng.last_input[1] == 288 and eng.last_input[0] < 288           # only the box went in, scaled
    assert np.abs(part[:, :2] - truth).max() < 4.0
    a = A.angles_from_xy(part[:, :2], B25)
    assert abs(a["right_knee"] - 150) < 3 and abs(a["left_knee"] - 172) < 3 and abs(a["trunk_lean_signed"] - 6) < 2


@pytest.mark.parametrize("speed", ["fast", "balanced", "accurate"])
def test_clip_analysis_follows_the_walk(tmp_path, speed):
    session = str(tmp_path / "Asha" / "Dynamic_Analysis" / "17-11-2026_10-00")
    right, left, lean = write_session_clip(session)
    clips = C.session_clips(session)
    assert len(clips) == 1 and clips[0].view == "both" and C.status(clips[0]) == "none"
    clip = clips[0]
    eng = picture_engine()
    seen = []
    result = C.analyse(clip, eng, speed=speed, on_frame=lambda d, t, *_: seen.append((d, t)))
    info = result["info"]
    # the tracker: one whole-picture pass to find the person, the rest are box passes
    assert info["whole_picture_passes"] <= 3 and info["box_passes"] >= info["analysed_frames"] - 3
    assert info["step"] == C.step_for(30.0, C.SPEEDS[speed]["rate"])
    assert seen and seen[-1][0] <= seen[-1][1] == 60
    s = result["series"]
    inner = slice(4, 56)
    assert np.nanmax(np.abs(s["right_knee"][inner] - right[inner])) < 4.0
    assert np.nanmax(np.abs(s["left_knee"][inner] - left[inner])) < 4.0
    assert np.nanmax(np.abs(s["trunk_lean_signed"][inner] - lean[inner])) < 2.5
    assert result["quality"]["detection_pct"] == 100.0
    # saved next to the clip, found again, read back the same
    files = clip.files()
    for key in ("keypoints", "angles", "xlsx", "json"):
        assert os.path.isfile(files[key]), key
    assert C.status(clip) == "done" and os.path.dirname(files["json"]) == os.path.join(session, "Camera", "pose")
    again = C.load_result(clip)
    assert np.allclose(again["kps"], result["kps"], equal_nan=True)
    assert C.delete_result(clip) >= 4 and C.status(clip) == "none" and os.path.isfile(clip.path)


def test_repeated_and_stale_camera_pictures(tmp_path):
    """A frame the camera delivered twice is analysed once; a frame with no picture of its own time gets none."""
    session = str(tmp_path / "s")
    write_session_clip(session, n=20)
    clip = C.session_clips(session)[0]
    rows = ["Frame,Time_Sec,Camera_Picture,Picture_Time_Sec"]
    for i in range(20):
        number = i if i not in (5, 6) else 4                     # pictures 5 and 6 never came: 4 is repeated
        gap = 0.0 if i != 6 else 0.4                             # frame 6 is 0.4 s away from its picture: stale
        rows.append(f"{i},{i / 30:.4f},{number},{i / 30 - gap:.4f}")
    frames_file = os.path.join(session, "Camera", "front_side_Walk_frames.csv")
    with open(frames_file, "w", encoding="utf-8") as f:
        f.write("\n".join(rows) + "\n")
    clip.frames_file = frames_file
    fmap = C.frame_map(clip)
    assert fmap[5] == 4 and fmap[6] == -1
    eng = picture_engine()
    result = C.analyse(clip, eng, speed="accurate", export=False)
    kps = result["kps"]
    assert np.array_equal(kps[5], kps[4], equal_nan=True)              # the same picture, the same skeleton
    assert np.isnan(kps[6, :, 0]).all()                                # no picture of its own: no skeleton
    assert eng.net.calls <= 20 - 2 + 3                                 # neither of them went through the network


def test_jitter_not_reported_when_nothing_is_smoothed():
    kps = np.zeros((30, 25, 3), np.float32)
    for i in range(30):
        kps[i, :, :2] = figure(0.5, 150 + 5 * (i % 2), 170, 3)
        kps[i, :, 2] = 0.9
    slow = A.quality(kps, A.compute_series(kps, 10.0, B25), B25)        # 10 fps: smoothing window 1
    fast = A.quality(kps, A.compute_series(kps, 30.0, B25), B25)
    assert slow["noise"]["right_knee"] == "" and fast["noise"]["right_knee"] > 1.0


# =====================================================================================================
# mat connection
# =====================================================================================================
class FakeLink:
    """MatLink stand-in: frames every 20 ms from a thread; can be 'unplugged'."""
    opened = []

    def __init__(self, port, status=None):
        self.port, self.status = port, status
        self.error, self.mode, self.alive = "", None, True
        self._lock = threading.RLock()
        self._listeners = []
        self._latest = None
        self.frames_received = self.dropped = self.bad_packets = 0
        self._stop = threading.Event()
        self.closed = False
        FakeLink.opened.append(self)

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self):
        from core.mat_link import MatFrame
        self.mode = "binary"
        n = 0
        while not self._stop.is_set():
            now = time.perf_counter()
            frame = MatFrame(np.full((16, 16), float(n % 50)), now, now, n)
            with self._lock:
                self._latest = frame
                self.frames_received += 1
                for q in self._listeners:
                    q.append(frame)
            n += 1
            time.sleep(0.02)

    def unplug(self):
        self.error = "could not read from port: device disconnected"
        self._stop.set()

    def latest(self):
        with self._lock:
            return self._latest

    def describe(self):
        return "fake binary link"

    def add_listener(self, q):
        with self._lock:
            self._listeners.append(q)

    def remove_listener(self, q):
        with self._lock:
            if q in self._listeners:
                self._listeners.remove(q)

    def close(self):
        self._stop.set()
        self.closed = True
        self.alive = False


def _until(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_mat_hub_preview_test_handover_and_reconnect(monkeypatch):
    monkeypatch.setattr(MH, "RETRY_S", 0.2)
    FakeLink.opened = []
    hub = MH.MatHub(link_factory=FakeLink)

    # off: nothing is opened, a test opens its own connection and closes it after (Plantar Analysis behaviour)
    hub.configure("COM6", idle=False)
    hub.poll()
    assert not FakeLink.opened and hub.snapshot()["state"] == "off"
    tap = hub.acquire("COM6")
    assert len(FakeLink.opened) == 1 and _until(lambda: tap.read(0.2))
    tap.close()
    assert FakeLink.opened[0].closed

    # idle on: the preview opens the port and shows live frames
    hub.configure("COM6", idle=True)
    hub.poll()
    link = FakeLink.opened[-1]
    assert len(FakeLink.opened) == 2 and _until(lambda: hub.snapshot()["state"] == "live")
    assert hub.snapshot()["matrix"].shape == (16, 16)

    # a test takes over the SAME connection (no reopen = no Arduino reset), frames flow at once
    tap = hub.acquire("COM6")
    assert len(FakeLink.opened) == 2 and hub.busy
    t0 = time.perf_counter()
    assert _until(lambda: tap.read(0.0) != [], 1.0) and time.perf_counter() - t0 < 0.5
    tap.close()
    assert not link.closed and not hub.busy                            # stays open for the preview

    # unplugged: "not connected" with a reason, then it reconnects by itself
    link.unplug()
    hub.poll()
    snap = hub.snapshot()
    assert snap["state"] == "error" and snap["text"] == "Pressure mat not connected" and snap["detail"]
    assert _until(lambda: (hub.poll(), len(FakeLink.opened) == 3)[1], 3.0)
    assert _until(lambda: hub.snapshot()["state"] == "live", 3.0)

    # demo: no port at all
    hub.configure("COM6", demo=True, idle=True)
    assert hub.snapshot()["state"] == "demo" and FakeLink.opened[-1].closed
    hub.close()


# =====================================================================================================
# cameras
# =====================================================================================================
def test_one_camera_for_both_views_records_once(tmp_path):
    hub = CAM.CameraHub()
    hub.configure("demo:front", "demo:front", size=(640, 360), fps=20)
    hub.want("test", True)
    try:
        assert hub.shared() and len(hub.streams()) == 1
        assert _until(lambda: hub.live("front") and hub.live("side"), 5)
        phase = {"name": "PREVIEW", "start": None}
        lock = threading.Lock()

        def info():
            with lock:
                return phase["name"], phase["start"]

        def to(name):
            with lock:
                phase["name"], phase["start"] = name, time.perf_counter()

        run = CAM.CameraRun(hub, "Postural")
        run.follow(info, {"EYES_OPEN": ("EyesOpen", "Eyes open"), "EYES_CLOSED": ("EyesClosed", "Eyes closed")})
        assert run.still("Preview", "Preview")
        time.sleep(0.3)
        assert not run.recording                                         # nothing while the preview runs
        to("EYES_OPEN")
        assert _until(lambda: run.recording, 2)
        time.sleep(1.0)
        to("PAUSE")
        assert _until(lambda: not run.recording, 2)
        to("EYES_CLOSED")
        time.sleep(1.0)
        to("FINISHED")
        meta = run.finalize(str(tmp_path))
        # 1.2: recorded once, saved as a front AND a side file (identical copies that name each other)
        assert [(c["name"], c["views"]) for c in meta["clips"]] == [
            ("EyesOpen", ["front"]), ("EyesOpen", ["side"]), ("EyesClosed", ["front"]), ("EyesClosed", ["side"])]
        cam = os.path.join(tmp_path, "Camera")
        assert sorted(os.listdir(cam)) == sorted(
            ["camera_meta.json", "front_EyesOpen.mp4", "side_EyesOpen.mp4", "front_EyesClosed.mp4",
             "side_EyesClosed.mp4", "front_EyesOpen_frames.csv", "side_EyesOpen_frames.csv",
             "front_EyesClosed_frames.csv", "side_EyesClosed_frames.csv", "front_Preview.jpg", "side_Preview.jpg"])
        for clip in meta["clips"]:
            assert 0.8 < clip["duration_s"] < 1.4 and clip["camera"] == "front_side"
            twin = clip["same_as"]
            assert twin != clip["file"] and twin.split("_", 1)[1] == clip["file"].split("_", 1)[1]
            with open(os.path.join(cam, clip["file"]), "rb") as a, open(os.path.join(cam, twin), "rb") as b:
                assert a.read() == b.read()
        assert [s_["file"] for s_ in meta["stills"]] == ["front_Preview.jpg", "side_Preview.jpg"]
        assert not os.path.exists(run.dir)
        clips = C.session_clips(str(tmp_path))
        assert [c.view for c in clips] == ["front", "side", "front", "side", "front", "side"]
        takes = C.takes(clips)
        assert [(t.name, t.front.view, t.side.view) for t in takes] == [
            ("EyesOpen", "front", "side"), ("EyesClosed", "front", "side"), ("Preview", "front", "side")]
        assert C.twin_of(clips[1]).key == clips[0].key and C.twin_of(clips[0]).key == clips[1].key
        assert CAM.summary(str(tmp_path))["clips"] == 4
        # discard leaves nothing behind
        run2 = CAM.CameraRun(hub, "Static")
        run2.start_clip("Walk", "Walk")
        time.sleep(0.3)
        d = run2.dir
        run2.discard()
        assert _until(lambda: not os.path.exists(d), 5)
    finally:
        hub.close()


def test_missing_camera_says_not_connected():
    def opener(spec, size, fps):
        raise IOError("Camera 0 was not found, or another program is using it")

    hub = CAM.CameraHub(opener=opener)
    hub.configure("webcam:0", "none")
    hub.want("idle", True)
    try:
        assert _until(lambda: hub.snapshot("front")["state"] == "error", 5)
        assert "not found" in hub.snapshot("front")["error"] and hub.snapshot("side")["state"] == "unused"
    finally:
        hub.close()


# =====================================================================================================
# the main window
# =====================================================================================================
@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    from ui import workers
    workers.init()
    return app


def wait(app, pred, timeout=60.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    app.processEvents()
    return pred()


class FigureCamera(CAM.DemoCamera):
    """A 'webcam' that films the walking dot figure."""

    def picture(self, t):
        img = np.full((self.h, self.w, 3), 30, np.uint8)
        k = 160 + 18 * math.sin(2 * math.pi * t)
        return draw_figure(img, figure(self.w / self.h * 0.45, k, 320 - k, 3.0, h=self.h))


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    import app_settings
    saved = dict(app_settings._current)
    monkeypatch.setattr(app_settings, "SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(app_settings, "REPORT_SETTINGS_PATH", str(tmp_path / "report_settings.json"))
    monkeypatch.setattr(CAM, "open_capture", lambda spec, size=(1280, 720), fps=30: FigureCamera(
        spec.get("name", "front"), (960, 540), 20))
    data = tmp_path / "data"
    data.mkdir()
    settings = app_settings.load()
    settings.update(base_directory=str(data), demo_mat_enabled=True, window_geometry="",
                    camera_enabled=True, camera_front_source="webcam:0", camera_side_source="webcam:0",
                    live_mat_idle=True, live_camera_idle=True, pose_after_test=True, pose_speed="fast",
                    postural_phase_open=2, postural_phase_pause=0, postural_phase_closed=2, postural_start_buffer=0)
    settings["report_window_enabled"] = False
    from ui import theme
    theme.manager().apply(settings.get("theme"), settings.get("accent"), settings.get("plots_white"), notify=False)
    from ui.main_window import MainWindow
    win = MainWindow(settings)
    win.pose._engine_factory = picture_engine
    win.show()
    qapp.processEvents()
    yield win, qapp
    try:
        win.pose.cancel_all()
        wait(qapp, lambda: not win.pose.busy(), 30)
        win.processing.cancel_all()
        win.close()
    finally:
        app_settings._current.clear()
        app_settings._current.update(saved)


def test_live_view_toggles(window):
    win, app = window
    col = win.collection
    assert [b.text().strip() for b in win.topnav.buttons] == ["Data Collection", "Data Retrieval",
                                                              "Data Processing", "Pose Analysis"]
    assert win.windowTitle() == "Plantar Pose Analysis"
    # both on: the mat and the cameras are live before any test
    assert wait(app, lambda: col.camera_column.isVisible() and col.camera_column.states() == ("live", "live"), 15)
    assert col.idle.live_shown() and win.mat_hub.snapshot()["state"] == "demo"
    assert win.cameras.wanted()
    # mat off, camera on
    win.apply_settings({"live_mat_idle": False})
    assert wait(app, lambda: not col.idle.live_shown(), 5) and col.camera_column.isVisible()
    # both off: as in Plantar Analysis - nothing until a test starts, the cameras are closed
    win.apply_settings({"live_camera_idle": False})
    assert wait(app, lambda: not col.camera_column.isVisible() and not win.cameras.wanted(), 5)
    assert wait(app, lambda: all(not s.running for _n, _v, s in win.cameras.streams()), 5)
    # cameras switched off altogether: no badge, no panels
    win.apply_settings({"camera_enabled": False, "live_camera_idle": True, "live_mat_idle": True})
    assert wait(app, lambda: not col.camera_badge.isVisible() and not col.camera_column.isVisible(), 5)
    assert col.idle.live_shown()


def test_tests_record_camera_and_get_analysed(window):
    win, app = window
    col = win.collection
    col.name_edit.setText("Asha")
    col.weight_edit.setText("55")
    col.height_edit.setText("160")

    def finished():
        return col.stack.currentWidget() is col.saved_view and not col.running and not col.busy_paths()

    assert wait(app, lambda: win.cameras.live("front"), 15)
    # ---- Static: one picture at the moment of the capture
    col._set_mode("Static")
    col.on_start()
    assert wait(app, lambda: col._active_static_run is not None, 30)
    assert wait(app, lambda: col.camera_column.isVisible(), 5)
    time.sleep(0.4)
    app.processEvents()
    col._shortcut_capture()
    assert wait(app, finished, 30)
    static_dir = col._session_dir
    assert wait(app, lambda: CAM.summary(static_dir)["stills"] == 2, 20)          # 1.2: front_ + side_Static.jpg
    assert wait(app, lambda: col.saved_view.pose_btn.isVisible(), 10)

    # ---- Postural: one clip per phase, nothing of the preview
    col._set_mode("Postural")
    col.on_start()
    assert wait(app, lambda: col._phase == "preview" and col._active_postural_run is not None, 30)
    time.sleep(0.5)
    app.processEvents()
    assert not col._camera_recording()
    col._begin_postural()
    assert wait(app, lambda: col._camera_recording(), 10)
    assert win.pose.paused() or not win.pose.busy()                      # the analysis waits during the test
    assert wait(app, finished, 90)
    post_dir = col._session_dir
    assert wait(app, lambda: CAM.summary(post_dir)["clips"] == 4, 30)
    meta = CAM.read_meta(post_dir)
    assert [c["file"] for c in meta["clips"]] == ["front_EyesOpen.mp4", "side_EyesOpen.mp4",
                                                  "front_EyesClosed.mp4", "side_EyesClosed.mp4"]
    for c in meta["clips"]:
        assert 1.6 < c["duration_s"] < 2.6, c
    # the mat files are where they always were - the camera has its own folder
    names = os.listdir(post_dir)
    assert sum(n.endswith(".mp4") for n in names) == 2 and "Camera" in names

    # ---- analysed by itself after the tests (pose_after_test), with the picture-reading network
    clips = C.session_clips(post_dir) + C.session_clips(static_dir)
    assert len(clips) == 6 and len(C.takes(clips)) == 3
    assert wait(app, lambda: all(C.status(c) == "done" for c in clips), 240)
    assert wait(app, lambda: not win.pose.busy(), 60)
    for c in clips:
        info = C.read_info(c)
        assert info["detection_pct"] == 100.0 and info["speed"] == "fast", info
        # one camera: OpenPose ran on the front file, the side file took its keypoints
        assert info.get("keypoints_from", "") == ("" if c.view == "front" else c.same_as), (c.path, info)
        f = c.files()
        assert os.path.isfile(f["angles"]) and os.path.isfile(f["summary"]), c.path
        if c.kind == "video":                                           # written by itself after the analysis
            assert os.path.basename(c.skeleton_file()) == f"{c.view}_skeleton_{c.name}.mp4"
            assert os.path.dirname(c.skeleton_file()) == os.path.dirname(c.path)
    front_csv = C.session_clips(post_dir)[0].files()["angles"]
    side_csv = C.session_clips(post_dir)[1].files()["angles"]
    with open(front_csv, encoding="utf-8") as f:
        head = f.readline().strip().split(",")
    assert "right_ankle_turn_deg" in head and "pelvic_tilt_deg" in head and "right_ankle_flex_deg" not in head
    with open(side_csv, encoding="utf-8") as f:
        head = f.readline().strip().split(",")
    assert "right_ankle_flex_deg" in head and "plumb_ear_cm" in head and "right_ankle_turn_deg" not in head
    summary = A.read_summary(os.path.join(post_dir, "Camera", "pose", A.FOLDER_SUMMARY))
    assert {r["parameter"] for r in summary if r["section"] == "romberg"} >= {"hip_path_cm", "hip_rms_cm"}

    # ---- Pose Analysis page
    win.show_pose(post_dir)
    page = win.pose_page
    assert wait(app, lambda: page.clip is not None and page.result is not None, 30)
    assert page.clip.session and os.path.normcase(page.clip.session) == os.path.normcase(os.path.abspath(post_dir))
    assert wait(app, lambda: page.header.state.text() == "Analysed", 30) and page.curves_card.isVisible()
    assert page.panels[0].isVisible() and page.panels[1].isVisible()             # front | side side by side
    assert page.panels[0].caption.text() == "Front camera" and page.panels[1].caption.text() == "Side camera"
    assert "right_ankle_turn" in page.panels[0].tiles and "right_ankle_flex" in page.panels[1].tiles
    assert "pelvic_tilt" in page.panels[0].tiles and "plumb_ear_cm" in page.panels[1].tiles
    assert "right_knee_align" not in page.panels[0].tiles                       # off by default
    page.seek(10)
    app.processEvents()
    value = page.tiles["right_knee"].value.text()
    assert value.endswith("°") and 135 < float(value[:-1]) < 185
    assert page.count_label.text() == "2 sessions · 3 clips"
    assert page.curves.rows >= 5
    # the Parameters switches: a group off -> its tiles and curve row go, on -> back
    page._set_group("tilt", False)
    assert "pelvic_tilt" not in page.panels[0].tiles
    page._set_group("tilt", True)
    assert "pelvic_tilt" in page.panels[0].tiles

    # ---- Data Retrieval offers the clips of the session too
    win.show_session(post_dir)
    retr = win.retrieval
    assert wait(app, lambda: retr.current is not None and retr.header.pose_btn.isVisibleTo(retr.header), 30)


def test_settings_dialog_has_the_toggles(window, monkeypatch):
    from ui.settings_dialog import SettingsDialog
    win, app = window
    dlg = SettingsDialog(win)
    assert dlg.live_mat.isChecked() and dlg.live_camera.isChecked()
    dlg.live_mat.setChecked(False)
    dlg.camera_front.setEditText("http://raspberrypi.local:8000/stream.mjpg")
    dlg.camera_side.setCurrentIndex(dlg.camera_side.findData("none"))
    assert dlg._source_value(dlg.camera_front) == "url:http://raspberrypi.local:8000/stream.mjpg"
    applied = {}
    monkeypatch.setattr(win, "apply_settings", lambda new: applied.update(new))
    dlg._save()
    assert applied["live_mat_idle"] is False and applied["live_camera_idle"] is True
    assert applied["camera_front_source"] == "url:http://raspberrypi.local:8000/stream.mjpg"
    assert applied["camera_side_source"] == "none"
