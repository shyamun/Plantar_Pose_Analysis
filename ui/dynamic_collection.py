"""
ui/dynamic_collection.py - the Dynamic (walking) test on the Collection page.

Mixed into CollectionPage. Everything specific to the walking test lives here so the other
tests' code stays untouched.

Flow (v37)
    Start -> 3 s countdown -> STATIC STANCE: live view of the start of the mat, the subject stands still on
    both feet -> Capture (or S / Space) -> 3 s countdown -> WALK: live full-mat heatmap (45 x 135 cm, true
    proportions, long axis vertical, footprints stay visible as a fading trail) -> the walk ends
        demo mat   automatically when the virtual walker has crossed the whole mat
        real mat   automatically a moment after the last footstep has left the far end of the mat,
                   or with the Stop button at any time (Save / Discard)
    -> background save (raw ADC + timestamps + metadata, walking video, static stance, analysis) -> result
    view. Stop before the walk has started saves nothing.

Demo Mat: every test picks its walk at random from the value lists in Settings -> Dynamic (foot angle of
each foot, foot index / arch, left and right stride, step width, speed, foot length; 4 footprints) - see
dynamic_demo.py. The picked values are saved with the session.

No recording duration exists: the walk decides. Eyes open only.

Saved layout   <data folder>/<patient>/Dynamic_Analysis/<timestamp>/
    session_info_Dynamic_<patient>_<timestamp>.csv   subject + test type (same file the other tests write)
    dynamic_walk.mp4                                 heatmap video of the whole walk (no overlay)
    dynamic_session.json                             what was recorded, source (DEMO / REAL), file index
    raw/        dynamic_raw_adc.csv, dynamic_raw_frames.npz, dynamic_frame_times.csv, recording_meta.json,
                static_stance_adc.csv (v37: the static stance matrix)
    analysis/   dynamic_analysis.json, dynamic_steps.csv, dynamic_frame_tracks.csv, dynamic_labels.npz,
                dynamic_overlay.png, analysis_config.json          (derived data, never mixed with raw/)
                v37: dynamic_static.json (static stance), dynamic_frames.json (every frame: each foot's area,
                force, pressures, COP, angle; distance between the feet), static_heatmap.png / static_cop.png /
                static_cop4q.png / static_max.png / static_angle.png
"""

import json
import os
import threading
import time
from datetime import datetime, timedelta

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QMessageBox, QVBoxLayout, QWidget

import app_settings
import dynamic_demo as DD
import dynamic_frames as F
import dynamic_gait as G
from core import sessions as S
from ui import workers
from ui.widgets import ImageView, badge, button, label, set_badge

LIVE_PX_PER_CM = 4                 # live preview resolution (180 x 540); the video is written at 8 px/cm
MIN_FRAMES = 10                    # shorter recordings are not a walk
AUTO_STOP_EMPTY_S = 1.0            # real mat: seconds of empty mat after the far end was reached
FAR_END_FRACTION = 0.80            # real mat: "far end" = the last 20 % of the mat length
NO_DATA_TIMEOUT_S = 3.0
STARTUP_TIMEOUT_S = 9.0       # v38.11: opening the port restarts the Uno and the firmware format is detected


def dynamic_settings():
    """Mat size and thresholds used by the Dynamic test (Settings -> Dynamic)."""
    return {
        "mat_width_cm": float(app_settings.get("dynamic_mat_width_cm", 45) or 45),
        "mat_length_cm": float(app_settings.get("dynamic_mat_length_cm", 135) or 135),
        "adc_threshold": float(app_settings.get("adc_threshold", 50) or 0),
        "gaussian_sigma": float(app_settings.get("gaussian_sigma", 0.6) or 0),
    }


def demo_choices():
    """v37: the value lists the Demo Mat walker picks from (Settings -> Dynamic -> Demo Mat walker)."""
    return DD.demo_choices({
        "foot_angles_deg": app_settings.get("dynamic_demo_foot_angles"),
        "strides_cm": app_settings.get("dynamic_demo_strides"),
        "step_widths_cm": app_settings.get("dynamic_demo_step_widths"),
        "speeds_m_s": app_settings.get("dynamic_demo_speeds"),
        "foot_lengths_cm": app_settings.get("dynamic_demo_foot_lengths"),
        "arches": app_settings.get("dynamic_demo_arches"),
    })


STATIC_VIEW_CM = 60.0              # the static stance view shows the first 60 cm of the mat


def static_view_rows(frame, mat_length_cm):
    """Rows of the static stance view: the first STATIC_VIEW_CM of the mat, or around the feet if they
    stand further in."""
    R = frame.shape[0]
    ch = mat_length_cm / R
    on = np.nonzero((frame >= 25).any(axis=1))[0]
    centre = float(on.mean() + 0.5) * ch if on.size else STATIC_VIEW_CM / 2.0
    return F.crop_rows(max(centre, STATIC_VIEW_CM / 2.0), STATIC_VIEW_CM / 2.0, mat_length_cm, R)


def save_static_images(frame, static, folder, cfg=None):
    """static_heatmap.png / _cop.png / _cop4q.png / _max.png / _angle.png of the static stance (drawn by
    dynamic_frames.static_pictures, the same pictures Data Retrieval -> Dynamic -> Static shows)."""
    import cv2
    _pic, images = F.static_pictures(frame, static)
    out = {}
    for key, img in images.items():
        path = os.path.join(folder, f"static_{key}.png")
        cv2.imwrite(path, img)
        out[key] = path
    return out


def parse_packet_rows(rows):
    """START .. END packet (list of 'v,v,v' lines) -> float32 matrix, or None if malformed / ragged."""
    try:
        mat = [[int(v) for v in line.split(",")] for line in rows if line.strip()]
    except ValueError:
        return None
    if len(mat) < 2 or any(len(r) != len(mat[0]) for r in mat) or len(mat[0]) < 2:
        return None
    return np.asarray(mat, dtype=np.float32)


# ============================================================
# background save (runs on a worker thread)
# ============================================================

def save_dynamic_session(payload, progress=None):
    """Write raw/, the video, analysis/ and the session files. Returns a result dict."""
    def prog(done, total, text=""):
        if progress is not None:
            progress(done, total, text)

    folder = payload["folder"]
    frames = np.asarray(payload["frames"], dtype=np.float32)
    times = np.asarray(payload["times"], dtype=np.float64)
    stamp = payload["stamp"]
    cfg = payload["settings"]
    raw_dir = os.path.join(folder, "raw")
    ana_dir = os.path.join(folder, "analysis")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(ana_dir, exist_ok=True)
    T, R, C = frames.shape
    fps = (T - 1) / float(times[-1] - times[0]) if T > 1 and times[-1] > times[0] else 25.0

    static_frame = payload.get("static_frame")
    # 1) raw recording
    prog(0, 100, "Saving the raw ADC recording…")
    meta = {
        "test_type": "Dynamic", "eyes": "open", "source": "DEMO (virtual mat, synthetic)" if payload["demo"] else "REAL (pressure mat)",
        "is_demo": bool(payload["demo"]), "serial_port": payload.get("serial_port"),
        "mat_width_cm": cfg["mat_width_cm"], "mat_length_cm": cfg["mat_length_cm"],
        "cell_width_cm": cfg["mat_width_cm"] / C, "cell_height_cm": cfg["mat_length_cm"] / R,
        "sampling_hz_mean": fps, "recording_start": payload["start_iso"], "recording_end": payload["end_iso"],
        "adc_range": [0, 1023], "end_reason": payload.get("end_reason", ""),
        "timestamps": ("demo: simulated sample clock (frame / fps)" if payload["demo"] else
                       "real: time each frame was measured, from the Arduino's clock (perf_counter)"
                       if (payload.get("mat_link") or {}).get("format", "").startswith("fast binary") else
                       "real: time each frame arrived (perf_counter)"),
        "mat_link": payload.get("mat_link"),
        "demo_seed": payload.get("demo_seed"), "demo_plan": payload.get("demo_plan"),
        "static_stance": None,
    }
    if static_frame is not None:
        # v37: the static stance at the start of the test, one matrix like snapshot_ADC_*.csv
        static_frame = np.asarray(static_frame, dtype=np.float32)
        np.savetxt(os.path.join(raw_dir, "static_stance_adc.csv"), static_frame, fmt="%d", delimiter=",")
        meta["static_stance"] = {"file": "static_stance_adc.csv", "captured": payload.get("static_iso"),
                                 "rows": int(static_frame.shape[0]), "cols": int(static_frame.shape[1])}
    G.save_raw(raw_dir, frames, times, payload["iso"], meta)
    prog(25, 100, "Writing the walking video…")

    # 2) video (one fixed colour scale for the whole walk)
    vmax = G.session_vmax(frames)
    video = os.path.join(folder, "dynamic_walk.mp4")
    G.write_walk_video(frames, video, fps, vmax, G.PX_PER_CM, cfg["mat_width_cm"], cfg["mat_length_cm"],
                       progress=lambda d, t: prog(25 + int(45 * d / max(1, t)), 100, "Writing the walking video…"))
    prog(70, 100, "Detecting footprints and calculating gait parameters…")

    # 3) analysis (derived data, separate folder)
    result = G.analyse_walk(frames, times, cfg["mat_width_cm"], cfg["mat_length_cm"], cfg["adc_threshold"],
                            demo=payload["demo"])
    prog(78, 100, "Static stance and frame-by-frame values…")
    weight = payload.get("weight")
    static = None
    if static_frame is not None:
        static = F.analyse_static(static_frame, weight, cfg["mat_width_cm"], cfg["mat_length_cm"], cfg["adc_threshold"])
    if static and static.get("ok") and (static.get("calibration") or {}).get("n_per_adc"):
        calibration = static["calibration"]
    else:
        calibration = F.calibration_from_walk(frames, result["_labels"], weight)
    result["calibration"] = calibration
    records = F.frame_records(frames, times, result["_labels"], result, calibration,
                              progress=lambda d, t: prog(78 + int(10 * d / max(1, t)), 100,
                                                         "Frame-by-frame values…"))
    G.save_analysis(result, ana_dir, extra_config={"video_px_per_cm": G.PX_PER_CM, "video_vmax_adc": vmax,
                                                   "settings_used": cfg, "calibration": calibration})
    F.save_json(os.path.join(ana_dir, "dynamic_frames.json"),
                {"version": F.FRAMES_VERSION, "valid_ratio": F.VALID_RATIO, "calibration": calibration,
                 "summary": F.summarise_frames(records), "frames": records})
    if static is not None:
        F.save_json(os.path.join(ana_dir, "dynamic_static.json"), static)
        try:
            save_static_images(static_frame, static, ana_dir, {})
        except Exception as exc:                        # pictures only - the numbers are saved
            print(f"Static stance pictures failed: {exc}")
    prog(90, 100, "Drawing the analysis overlay…")
    try:
        import cv2
        peak = np.max(frames, axis=0)
        base = G.draw_scale(G.render_frame(peak, vmax, G.PX_PER_CM, cfg["mat_width_cm"], cfg["mat_length_cm"]),
                            cfg["mat_length_cm"])
        over = G.draw_overlay(base, result)
        cv2.imwrite(os.path.join(ana_dir, "dynamic_overlay.png"), over)
        cv2.imwrite(os.path.join(ana_dir, "dynamic_heatmap_maxprojection.png"), base)
    except Exception:
        pass

    # 4) session files
    S.write_session_info(
        os.path.join(folder, f"session_info_Dynamic_{payload['name']}_{stamp}.csv"),
        payload["name"], payload["weight"], payload["height"], stamp,
        age=payload["demographics"].get("age"), gender=payload["demographics"].get("gender"),
        shoe_size=payload["demographics"].get("shoe_size"), test_type="Dynamic",
        adc_threshold=cfg["adc_threshold"], foot_joint_condition=payload["demographics"].get("foot_joint_condition"))
    summary = {
        "test_type": "Dynamic", "eyes": "open", "source": meta["source"], "is_demo": bool(payload["demo"]),
        "subject": payload["name"], "demographics": payload["demographics"], "session_timestamp": stamp,
        "frames": int(T), "duration_s": float(times[-1] - times[0]) if T > 1 else 0.0, "sampling_hz_mean": fps,
        "mat": {"width_cm": cfg["mat_width_cm"], "length_cm": cfg["mat_length_cm"], "rows": int(R), "cols": int(C)},
        "end_reason": payload.get("end_reason", ""),
        "files": {"video": "dynamic_walk.mp4", "raw": "raw/", "analysis": "analysis/"},
        "valid_steps": result["summary"]["valid_steps"], "warnings": result["warnings"],
        "static_stance": static is not None, "calibration": calibration,
        "demo_picked": (payload.get("demo_plan") or {}).get("picked"),
    }
    with open(os.path.join(folder, "dynamic_session.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    prog(100, 100, "Done")
    return {"folder": folder, "summary": summary, "analysis": result["summary"], "warnings": result["warnings"],
            "overlay": os.path.join(ana_dir, "dynamic_overlay.png"), "static": static,
            "info": F.info_table(result, static, payload.get("demo_plan"))}


# ============================================================
# the mixin
# ============================================================

class DynamicCollectionMixin:

    # ---------------- state ----------------

    def _dynamic_init(self):
        self._dynamic_timer = QTimer(self)
        self._dynamic_timer.setInterval(33)
        self._dynamic_timer.timeout.connect(self._dynamic_tick)
        self._dyn = None                        # the running recording (dict) or None
        self._dyn_lock = threading.Lock()
        self._dyn_stop = threading.Event()
        self._dyn_serial = None
        self._dyn_thread = None
        self._dyn_results = None

    def _dynamic_active(self):
        return self._dyn is not None and self._dynamic_timer.isActive()

    def _dynamic_shutdown(self):
        self._dynamic_timer.stop()
        self._dyn_stop.set()
        try:
            if self._dyn_serial:
                self._dyn_serial.close()
        except Exception:
            pass
        if self._dyn is not None:
            self._camera_discard(self._dyn.pop("cam", None))
        self._dyn = None

    # ---------------- launch ----------------

    def _launch_dynamic(self, name, weight, height):
        """v37: the test starts with the static stance (Capture / S / Space), then the walk."""
        self._configure_background_for("dynamic")
        cfg = dynamic_settings()
        demo = bool(self.demo_mat_enabled)
        now = datetime.now()
        stamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        folder = os.path.join(self.base_directory, name, "Dynamic_Analysis", stamp)
        self._dyn_stop.clear()
        run = {"name": name, "weight": float(weight), "height": float(height), "demo": demo, "cfg": cfg,
               "stamp": stamp, "folder": folder, "demographics": self._demographics(),
               "serial_port": str(self.serial_port), "frames": [], "times": [], "iso": [], "error": None,
               "start_dt": now, "t0": time.perf_counter(), "mono0": time.monotonic(),
               "trail": None, "vmax": 200.0, "far_seen": False, "empty_since": None, "checked": 0,
               "mat": None, "seed": None, "shape": None, "latest": None, "end_reason": "",
               "stage": "static", "recording": False, "static_frame": None, "static_iso": None, "static_k": 0}
        if demo:
            seed = int(time.time_ns() % (2 ** 31))
            run["mat"] = DD.VirtualWalkMat(seed=seed, width_cm=cfg["mat_width_cm"], length_cm=cfg["mat_length_cm"],
                                           weight_kg=float(weight), choices=demo_choices())
            run["seed"] = seed
            run["shape"] = run["mat"].shape
            run["fps"] = run["mat"].fps
        else:
            run["fps"] = None
        # Plantar Pose Analysis: a picture at the static stance, a clip of the walk (saved with the session)
        run["cam"] = self._camera_start("Dynamic")
        self._dyn = run
        self._build_dynamic_live(run)
        self.stack.setCurrentWidget(self.live_view)
        self.phase_tracker.setVisible(False)
        self._set_state("Static stance", "success")
        self._live_name = "Dynamic walking"
        if demo:
            self.live_hint.setText("DEMO MAT: the virtual subject stands still at the start of the mat. Press Capture "
                                   "(or S / Space) for the static stance - the walk starts 3 seconds later.")
            self._status(f"Dynamic test · static stance (demo mat · {run['mat'].describe()})")
        else:
            self.live_hint.setText("REAL MAT: ask the subject to stand still on both feet at the start of the mat, then "
                                   "press Capture (or S / Space). The walk starts 3 seconds later.")
            self._status("Dynamic test · static stance (real mat) · press Capture when the subject stands still")
            self._dyn_thread = threading.Thread(target=self._dynamic_serial_reader, args=(run,), daemon=True)
            self._dyn_thread.start()
        self.stop_button.setEnabled(True)
        for sc in self._capture_shortcuts:
            sc.setEnabled(True)
        self._dynamic_timer.start()
        self._publish_live("Dynamic · static stance · press Capture (S / Space) when the subject stands still", "success")

    def _dynamic_capture_static(self):
        """Capture / S / Space during the static stance: keep this frame, then count down to the walk."""
        run = self._dyn
        if run is None or run.get("stage") != "static":
            return
        frame = run.get("latest")
        if frame is None or float(np.max(frame)) < max(1.0, run["cfg"]["adc_threshold"]):
            self.app.toast("Nobody is standing on the mat yet.", "info", duration=2500)
            return
        run["static_frame"] = np.array(frame, dtype=np.float32, copy=True)
        run["static_iso"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        self._camera_still(run.get("cam"), "StaticStance", "Static stance")
        run["stage"] = "countdown"
        self._dynamic_timer.stop()
        for sc in self._capture_shortcuts:
            sc.setEnabled(False)
        self._pending = ("Dynamic Walk", run["name"], run["weight"], run["height"])
        self._start_countdown("Static stance captured – walk from the start of the mat")
        self._status("Static stance captured. The walk starts in 3 seconds…")

    def _launch_dynamic_walk(self):
        """After the countdown: record the walk (same run, the static stance is kept)."""
        run = self._dyn
        if run is None:
            return
        now = datetime.now()
        with self._dyn_lock:
            run.update(stage="walk", start_dt=now, t0=time.perf_counter(), mono0=time.monotonic(), frames=[], times=[],
                       iso=[], checked=0, trail=None, latest=None, empty_since=None, far_seen=False, vmax=200.0)
            run["recording"] = True
        cam = run.get("cam")
        if cam is not None and not cam.closed:
            try:                                        # clip time 0 = time 0 of the mat frames of the walk
                cam.start_clip("Walk", "Walk", t0=run["t0"])
            except Exception as e:
                self._status(f"The camera recording could not start: {e}", "warning")
        self._build_dynamic_live(run)
        self.stack.setCurrentWidget(self.live_view)
        self.phase_tracker.setVisible(True)
        self.phase_tracker.set_test("Dynamic", "Walk")
        self.phase_tracker.set_phase("eyes_open")
        self._set_state("Recording", "danger")
        if run["demo"]:
            self.live_hint.setText("DEMO MAT: a virtual walker (synthetic Gaussian footprints) crosses the mat. "
                                   "The recording ends by itself at the far end. Not a real measurement.")
            self._status(f"Dynamic walking started (demo mat · {run['mat'].describe()})")
        else:
            self.live_hint.setText("REAL MAT: walk along the mat from the starting end to the far end. "
                                   "Recording stops by itself after the last step leaves the mat, or press Stop.")
            self._status("Dynamic walking started (real mat) · walk to the far end of the mat")
        self.stop_button.setEnabled(True)
        self._dynamic_timer.start()
        self._publish_dynamic_status(run, 0.0, 0.0)

    def _build_dynamic_live(self, run):
        self._new_host()
        container = QWidget()
        outer = QVBoxLayout(container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(10)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(14)
        self.dynamic_preview = QLabel("Waiting for the first frame…")
        self.dynamic_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.dynamic_preview.setMinimumSize(200, 300)
        from PySide6.QtWidgets import QSizePolicy
        self.dynamic_preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        row.addWidget(self.dynamic_preview, 3)
        side = QVBoxLayout()
        side.setSpacing(8)
        self.dynamic_source_badge = badge("DEMO MAT · synthetic" if run["demo"] else "REAL MAT", "warning" if run["demo"] else "success")
        side.addWidget(self.dynamic_source_badge, 0, Qt.AlignmentFlag.AlignLeft)
        self.dynamic_stage_label = label("Static stance" if run.get("stage") == "static" else "Walk", "accent")
        side.addWidget(self.dynamic_stage_label)
        self.dynamic_info = label("", "secondary")
        self.dynamic_info.setWordWrap(True)
        side.addWidget(self.dynamic_info)
        side.addStretch(1)
        row.addLayout(side, 2)
        outer.addLayout(row, 1)
        self.dynamic_capture_btn = None
        if run.get("stage") == "static":
            btn = button("  Capture static stance", icon="camera", variant="primary", size="lg", icon_size=18)
            btn.setToolTip("Keep the current frame as the static stance  (S or Space)")
            btn.clicked.connect(self._dynamic_capture_static)
            outer.addWidget(btn)
            self.dynamic_capture_btn = btn
            QTimer.singleShot(0, btn.setFocus)          # S / Space work right away
        while self.host_slot.count():
            item = self.host_slot.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self.host_slot.addWidget(container, 1)

    # ---------------- real mat reader ----------------

    def _dynamic_serial_reader(self, run):
        """Mat frames (any matrix size) from core/mat_link: the fast binary firmware gives each frame the
        time it was measured, the old text firmware the time it arrived (v38.11)."""
        from core.mat_hub import open_link      # the connection the live preview holds, or a fresh one
        link = None
        try:
            link = open_link(run["serial_port"])
            self._dyn_serial = link
            while not self._dyn_stop.is_set():
                if link.error:
                    run["error"] = link.error
                    break
                for frame in link.read(timeout=0.05):
                    mat = frame.matrix.astype(np.float32)
                    with self._dyn_lock:
                        t = frame.t - run["t0"]
                        if run["shape"] is None:
                            run["shape"] = mat.shape
                        if mat.shape != run["shape"]:
                            continue
                        run["latest"] = mat
                        run["last_packet"] = time.monotonic()
                        # v37: the static stance is shown, not recorded; v38.11: nor a frame measured
                        # before the walk began
                        if run.get("recording") and t >= 0:
                            run["frames"].append(mat)
                            run["times"].append(t)
                            run["iso"].append((run["start_dt"] + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])
                    run["mat_link"] = {"format": link.describe(), "lost_frames": int(link.dropped)}
        except Exception as exc:
            run["error"] = ("Arduino / pressure mat disconnected during the test. "
                            "The test was stopped and no data was saved.\n\n" f"Serial error: {exc}")
        finally:
            try:
                if link is not None:
                    link.close()
            except Exception:
                pass

    # ---------------- tick ----------------

    def _dynamic_tick(self):
        run = self._dyn
        if run is None:
            self._dynamic_timer.stop()
            return
        thr = run["cfg"]["adc_threshold"]
        if run.get("stage") == "static":
            if run["demo"]:
                k = run["static_k"]
                run["static_k"] = k + 1
                run["latest"] = run["mat"].static_frame(k)
            else:
                if run["error"]:
                    self._finish_dynamic(False, run["error"])
                    return
                if run["latest"] is None and time.monotonic() - run["mono0"] > STARTUP_TIMEOUT_S:
                    self._finish_dynamic(False, "No valid sensor packets received. Check the mat connection and the selected COM port.")
                    return
            if run["latest"] is not None:
                self._dynamic_show_static(run, run["latest"])
            return
        if run.get("stage") != "walk":
            return
        if run["demo"]:
            mat = run["mat"]
            target = min(mat.n_frames, int((time.monotonic() - run["mono0"]) * mat.fps) + 1)
            k = len(run["frames"])
            while k < target:
                run["frames"].append(mat.frame(k))
                t = mat.time_of(k)
                run["times"].append(t)
                run["iso"].append((run["start_dt"] + timedelta(seconds=t)).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3])
                k += 1
            run["latest"] = run["frames"][-1] if run["frames"] else None
            if k >= mat.n_frames:
                run["end_reason"] = "demo walker reached the far end of the mat"
                self._finish_dynamic(True)
                return
        else:
            if run["error"]:
                self._finish_dynamic(False, run["error"])
                return
            if not run["frames"] and time.monotonic() - run["mono0"] > NO_DATA_TIMEOUT_S:
                self._finish_dynamic(False, "No valid sensor packets received. Check the mat connection and the selected COM port.")
                return
            with self._dyn_lock:
                n = len(run["frames"])
                new = run["frames"][run["checked"]:n]
                new_t = run["times"][run["checked"]:n]
                run["checked"] = n
            R = run["shape"][0] if run["shape"] else 0
            for fr, t in zip(new, new_t):
                active = fr >= max(1.0, thr)
                if active.any():
                    run["empty_since"] = None
                    if np.nonzero(active.any(axis=1))[0].max() >= int(FAR_END_FRACTION * R):
                        run["far_seen"] = True
                elif run["empty_since"] is None:
                    run["empty_since"] = t
                elif run["far_seen"] and t - run["empty_since"] >= AUTO_STOP_EMPTY_S:
                    run["end_reason"] = "walk reached the far end of the mat"
                    self._finish_dynamic(True)
                    return
        frame = run["latest"]
        if frame is None:
            return
        self._dynamic_show(run, frame)

    def _dynamic_show_static(self, run, frame):
        """Static stance: the start of the mat, larger, with each foot's contact area and load share."""
        import cv2
        cfg = run["cfg"]
        rows = static_view_rows(frame, cfg["mat_length_cm"])
        R, C = frame.shape
        mat = {"rows": R, "cols": C, "cell_height_cm": cfg["mat_length_cm"] / R, "cell_width_cm": cfg["mat_width_cm"] / C,
               "width_cm": cfg["mat_width_cm"], "length_cm": cfg["mat_length_cm"]}
        run["vmax"] = max(run["vmax"] * 0.98, float(frame.max()), 100.0)
        # v38.3: drawn like the Postural / Spot Marching live mat (ADC threshold, light gaussian) - display only
        pic = F.Picture(G.display_clean(frame, cfg["adc_threshold"], mat["cell_height_cm"]), run["vmax"], mat,
                        rows=rows, px_per_cm=8)
        img = pic.img.copy()
        if run["demo"]:
            cv2.putText(img, "DEMO", (img.shape[1] - 62, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.dynamic_preview.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.dynamic_preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        # quick read-out (every 5th frame: the regions are found the same way as in the analysis)
        run["static_tick"] = run.get("static_tick", 0) + 1
        if run["static_tick"] % 5 == 1:
            gcfg = F._cfg(cfg["adc_threshold"])
            feet, _note = F.static_regions(frame, gcfg, mat["cell_height_cm"], mat["cell_width_cm"])
            total = float(sum(np.maximum(frame[m], 0).sum() for m in feet)) or 1.0
            lines = [f"Static stance – the subject stands still on both feet ({len(feet)} foot region"
                     f"{'s' if len(feet) != 1 else ''} found)"]
            for name, m in zip(("Left", "Right"), feet):
                area = m.sum() * mat["cell_height_cm"] * mat["cell_width_cm"]
                share = 100.0 * float(np.maximum(frame[m], 0).sum()) / total
                lines.append(f"{name}: {area:.0f} cm² · {share:.0f} % of the load")
            lines.append(f"Mat: {cfg['mat_width_cm']:g} × {cfg['mat_length_cm']:g} cm · {C} × {R} sensors")
            if run["demo"]:
                t = run["mat"].truth()
                lines.append(f"\nDemo walk picked for this test:\n  foot angle L {t['fpa_left_deg']:+g}° / R "
                             f"{t['fpa_right_deg']:+g}° · {t['foot_type']}\n  stride L {t['stride_left_cm']:g} / R "
                             f"{t['stride_right_cm']:g} cm · width {t['step_width_cm']:g} cm\n  speed "
                             f"{t['speed_m_s']:g} m/s · foot {t['foot_length_cm']:g} cm · 4 footprints")
            lines.append("\nPress Capture (S / Space) when the subject stands still.")
            self.dynamic_info.setText("\n".join(lines))
        self._publish_live("Dynamic · static stance · press Capture (S / Space) when the subject stands still", "success")

    def _dynamic_show(self, run, frame):
        import cv2
        cfg = run["cfg"]
        thr = max(1.0, cfg["adc_threshold"])
        if run["trail"] is None or run["trail"].shape != frame.shape:
            run["trail"] = np.zeros_like(frame)
            run["trail_view"] = None
        run["trail"] = np.maximum(run["trail"], np.where(frame >= thr, frame, 0.0))
        # v38.3: drawn like the Postural / Spot Marching live mat - below the ADC threshold = 0, the same light
        # gaussian - so the demo (and a real mat) look as clean as there. Display only: the recording is raw.
        clean = G.display_clean(frame, cfg["adc_threshold"], cfg["mat_length_cm"] / frame.shape[0])
        view = run.get("trail_view")
        run["trail_view"] = clean if view is None or view.shape != clean.shape else np.maximum(view, clean)
        run["vmax"] = max(run["vmax"], float(clean.max()))
        shown = np.maximum(clean, 0.40 * run["trail_view"])
        img = G.render_frame(shown, run["vmax"], LIVE_PX_PER_CM, cfg["mat_width_cm"], cfg["mat_length_cm"])
        img = G.draw_scale(img, cfg["mat_length_cm"], LIVE_PX_PER_CM)
        if run["demo"]:
            cv2.putText(img, "DEMO", (img.shape[1] - 62, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.dynamic_preview.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.dynamic_preview.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))
        elapsed = run["times"][-1] if run["times"] else 0.0
        active_rows = np.nonzero((frame >= thr).any(axis=1))[0]
        reach_cm = float((run["trail"] >= thr).any(axis=1).nonzero()[0].max() + 1) * cfg["mat_length_cm"] / frame.shape[0] \
            if (run["trail"] >= thr).any() else 0.0
        feet = ""
        if run["demo"]:
            feet = f"\nFootprints planned: {len(run['mat'].plan['steps'])}"
        self.dynamic_info.setText(
            f"Frames: {len(run['frames'])}\nElapsed: {elapsed:.1f} s\nFurthest contact: {reach_cm:.0f} / {cfg['mat_length_cm']:g} cm\n"
            f"Mat: {cfg['mat_width_cm']:g} × {cfg['mat_length_cm']:g} cm · {frame.shape[1]} × {frame.shape[0]} sensors{feet}\n"
            f"Colour scale: 0–{run['vmax']:.0f} ADC")
        if run["demo"]:
            frac = len(run["frames"]) / max(1, run["mat"].n_frames)
        else:
            frac = reach_cm / max(1.0, cfg["mat_length_cm"])
        self.phase_tracker.set_progress(frac)
        self.phase_tracker.remaining.setText(f"{elapsed:.1f} s · {reach_cm:.0f} cm")
        self._publish_dynamic_status(run, elapsed, reach_cm)

    def _publish_dynamic_status(self, run, elapsed, reach_cm):
        src = "demo mat" if run["demo"] else "real mat"
        self._publish_live(f"Dynamic walking started · eyes open · {elapsed:.1f} s · {reach_cm:.0f}/{run['cfg']['mat_length_cm']:g} cm ({src})",
                           "danger")

    # ---------------- stop / finish ----------------

    def _dynamic_stop_clicked(self):
        run = self._dyn
        if run is None:
            return
        if run.get("stage") in ("static", "countdown"):
            # nothing has been recorded yet: stop without asking
            self._finish_dynamic(False, None, discard_quietly=True)
            return
        self._dynamic_timer.stop()
        n = len(run["frames"])
        if n < MIN_FRAMES:
            self._finish_dynamic(False, None, discard_quietly=True)
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("Stop Dynamic test")
        box.setText("Do you want to save this walk?")
        box.setInformativeText(f"{n} frames ({run['times'][-1]:.1f} s) were recorded. Save keeps the raw data, "
                               "creates the video and runs the analysis.")
        discard = box.addButton("Discard", QMessageBox.ButtonRole.DestructiveRole)
        save = box.addButton("Yes, save", QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(save)
        box.exec()
        if box.clickedButton() is discard:
            self._finish_dynamic(False, None, discard_quietly=True)
        else:
            run["end_reason"] = "stopped by the operator"
            self._finish_dynamic(True)

    def _finish_dynamic(self, success, error=None, discard_quietly=False):
        run = self._dyn
        self._dynamic_timer.stop()
        self._dyn_stop.set()
        try:
            if self._dyn_serial:
                self._dyn_serial.close()
        except Exception:
            pass
        if run is None:
            return
        cam = run.pop("cam", None)
        if cam is not None:
            cam.end_recording()
        for sc in self._capture_shortcuts:
            sc.setEnabled(False)
        if not success:
            self._camera_discard(cam)
            self._dyn = None
            self._reset_controls()
            self.phase_tracker.setVisible(False)
            if discard_quietly:
                self.stack.setCurrentWidget(self.idle)
                self._set_state("Idle", "neutral")
                self._status("Dynamic test discarded - nothing was saved.", "idle")
            elif error and "disconnected" in str(error).lower():
                self.stack.setCurrentWidget(self.idle)
                self._set_state("Idle", "neutral")
                self._status("Arduino / pressure mat disconnected - Dynamic test discarded.", "warning")
                self._show_hardware_disconnect_warning(error)
            else:
                self._show_error("Dynamic capture failed", error or "Capture failed.")
            return
        with self._dyn_lock:
            frames = list(run["frames"])
            times = list(run["times"])
            iso = list(run["iso"])
        if len(frames) < MIN_FRAMES:
            self._camera_discard(cam)
            self._dyn = None
            self._reset_controls()
            self._show_error("Dynamic capture failed", "Too few frames were recorded to be a walk.")
            return
        self._dyn = None
        end_dt = run["start_dt"] + timedelta(seconds=float(times[-1]))
        payload = {
            "folder": run["folder"], "frames": np.stack(frames), "times": np.asarray(times), "iso": iso,
            "stamp": run["stamp"], "settings": run["cfg"], "demo": run["demo"], "name": run["name"],
            "weight": run["weight"], "height": run["height"], "demographics": run["demographics"],
            "serial_port": None if run["demo"] else run["serial_port"], "demo_seed": run["seed"],
            "demo_plan": run["mat"].plan if run["demo"] else None, "end_reason": run["end_reason"],
            "start_iso": run["start_dt"].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "end_iso": end_dt.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "static_frame": run.get("static_frame"), "static_iso": run.get("static_iso"),
            "mat_link": run.get("mat_link"),
        }
        self._dynamic_saving(payload, cam)

    def _dynamic_saving(self, payload, cam=None):
        self._enter_processing("Saving the raw recording, writing the walking video and analysing the footprints…")
        self._proc_timer.stop()            # the postural frame counter does not apply here
        self._session_dir = None
        self._processing_jobs += 1
        self._set_background_status("Dynamic walk · saving…", busy=True)
        folder = payload["folder"]

        def progress(done, total, text=""):
            if text:
                self.processing_view.detail.setText(text)
                self._set_background_status(f"Dynamic walk · {text}", value=min(99, int(100 * done / max(1, total))))
            self.processing_view.progress.setRange(0, total)
            self.processing_view.progress.setValue(done)

        def done(res):
            self._processing_jobs = max(0, self._processing_jobs - 1)
            self.processing = bool(self._processing_jobs or self._postural_processing_jobs)
            self._set_background_status("Dynamic walk saved", busy=False, value=100)
            self._proc_timer.stop()
            self._reset_controls()
            self.phase_tracker.setVisible(False)
            self._session_dir = res["folder"]
            self._last_result = ("dynamic", res["folder"])
            self.app.mark_sessions_dirty()
            self.app.sync_cloud_session(res["folder"])
            self._show_dynamic_results(res)
            self._camera_save(cam, res["folder"])       # the picture + the walk clip -> <session>/Camera
            self._status(f"Dynamic session saved: {res['folder']}", "success")
            self.app.toast("Dynamic walk saved", "success", actions=[("Open", self._open_last_session)])
            self._update_outputs()                      # v38.3: All_Patients_Details.csv

        def failed(detail):
            self._processing_jobs = max(0, self._processing_jobs - 1)
            self.processing = bool(self._processing_jobs or self._postural_processing_jobs)
            self._set_background_status("", busy=False, value=100)
            self._proc_timer.stop()
            self._camera_discard(cam)
            self._reset_controls()
            self.phase_tracker.setVisible(False)
            self._show_error("Could not save the Dynamic session", detail)

        workers.run_task(save_dynamic_session, payload, on_done=done, on_error=failed, on_progress=progress, owner=self)

    # ---------------- result view ----------------

    def _show_dynamic_results(self, res):
        if getattr(self, "dynamic_results", None) is None:
            self.dynamic_results = QWidget()
            lay = QHBoxLayout(self.dynamic_results)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(14)
            self.dynamic_result_image = ImageView(placeholder="Loading…")
            lay.addWidget(self.dynamic_result_image, 2)
            side = QVBoxLayout()
            side.setSpacing(8)
            self.dynamic_result_title = label("", "accent")
            side.addWidget(self.dynamic_result_title)
            from ui.widgets import KeyValueTable
            self.dynamic_result_table = KeyValueTable(compact=True)
            side.addWidget(self.dynamic_result_table)
            self.dynamic_result_text = label("", "secondary")
            self.dynamic_result_text.setWordWrap(True)
            side.addWidget(self.dynamic_result_text)
            side.addStretch(1)
            open_btn = button("  Open in Data Retrieval", icon="folder", variant="primary")
            open_btn.clicked.connect(self._open_last_session)
            buttons = QHBoxLayout()
            buttons.setSpacing(8)
            buttons.addWidget(open_btn)
            # Plantar Pose Analysis: shown once the camera clip of the walk is in the session
            self.dynamic_pose_btn = button("  Pose Analysis", icon="posture", icon_size=14,
                                           tooltip="The camera clip of this walk and its skeleton analysis")
            self.dynamic_pose_btn.clicked.connect(
                lambda: self._session_dir and hasattr(self.app, "show_pose") and self.app.show_pose(self._session_dir))
            buttons.addWidget(self.dynamic_pose_btn)
            buttons.addStretch(1)
            side.addLayout(buttons)
            lay.addLayout(side, 3)
            self.stack.addWidget(self.dynamic_results)
        self.dynamic_pose_btn.setVisible(False)
        s = res["summary"]
        demo_note = "  ·  DEMO MAT (synthetic)" if s["is_demo"] else ""
        self.dynamic_result_title.setText(f"Dynamic walk · eyes open{demo_note}")
        rows = []
        for key, text, measured, demo, _unit in res.get("info") or []:
            rows.append((key, text, measured if demo is None else f"{measured}   (demo: {demo})"))
        self.dynamic_result_table.set_rows(rows)
        lines = [f"{s['frames']} frames · {s['duration_s']:.1f} s · {s['sampling_hz_mean']:.0f} Hz · "
                 f"static stance {'captured' if s.get('static_stance') else 'not captured'}"]
        for w in res.get("warnings", []):
            lines.append("⚠ " + w)
        self.dynamic_result_text.setText("\n".join(lines))
        self.stack.setCurrentWidget(self.dynamic_results)
        self._set_state("Saved", "success")
        path = res["overlay"]

        def load():
            from ui.widgets import load_qimage
            return load_qimage(path)

        def show(img):
            if img is not None:
                self.dynamic_result_image.set_image(img)

        workers.run_task(load, on_done=show, owner=self)
