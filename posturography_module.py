'''
POSTUROGRAPHY DATA COLLECTION MODULE
====================================

Architecture
------------

Arduino acquisition is completely independent from Matplotlib.

Arduino
    |
    | whatever rate it actually sends
    v
Serial Reader Thread
    |
    +----> CSV
    |
    +----> complete sensor matrices in memory
    |
    +----> latest matrix for Matplotlib
    |
    v
Matplotlib
    |
    | independent display FPS
    | e.g. 20 FPS
    v
Live heatmap


VIDEO
-----

The video is NOT recorded from the Matplotlib window.

After acquisition finishes:

    recorded Arduino matrices
            |
            v
       video generation
            |
            v
    EVERY received matrix
    becomes one video frame

The video's FPS is calculated from the actual timestamps of
the received Arduino matrices.

Therefore:

    If Arduino sends ~8.5 matrices/sec
        -> video ~8.5 FPS

    If Arduino sends ~20 matrices/sec
        -> video ~20 FPS

    If Arduino sends ~100 matrices/sec
        -> video ~100 FPS

No fixed Arduino sampling rate is assumed.


VIDEO RESOLUTION
----------------

3840 x 3840 pixels.

This only enlarges the visualization.
The actual sensor information remains 16 x 16.
'''

import os
import csv
import time
import threading
from datetime import datetime

import cv2
import numpy as np
import serial

import matplotlib

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

import video_to_cop
from capture_host import as_host
from core import render as RND
from core import sessions as S


# ==============================================================
# SETTINGS
# ==============================================================

BAUD_RATE = 115200   # old text firmware; v38.11: core/mat_link picks 1 000 000 (binary) or this
DEMO_MAT_PORT = "DEMO"

# --------------------------------------------------------------
# POSTUROGRAPHY PHASES
# --------------------------------------------------------------
Duration=30
PHASE1_DURATION = Duration
PAUSE_DURATION = 5.0
PHASE2_DURATION = Duration


# --------------------------------------------------------------
# MATPLOTLIB DISPLAY
#
# ONLY the live GUI.
#
# This has NO effect on Arduino acquisition.
# --------------------------------------------------------------

DISPLAY_FPS = 20


# --------------------------------------------------------------
# VIDEO
#
# FPS IS NOT FIXED.
#
# It is calculated from actual Arduino data.
# --------------------------------------------------------------

RECORDING_SIZE = 480


# ==============================================================
# PROCESSING (module level so a recording can be processed later)
# ==============================================================

def actual_fps(samples):
    """Matrices per second from the recorded timestamps (N samples -> N-1 intervals)."""
    if len(samples) < 2:
        return None
    t = np.array([item[0] for item in samples], dtype=float)
    duration = t[-1] - t[0]
    if duration <= 0:
        return None
    return (len(samples) - 1) / duration


def _render_frame_job(job):
    """One matrix -> its frame image (+ the lossless PNG on disk when frames_dir is given). Runs in a worker process."""
    i, matrix, size, threshold, frames_dir = job
    frame = RND.render_for_saving(matrix, size, threshold=threshold)       # + Remove background
    if frames_dir:
        RND.write_image(os.path.join(frames_dir, f"frame_{i:05d}.png"), frame, png_level=6)
    return frame


def write_frames_and_video(samples, frames_dir, video_path, fps, status=print, phase_name="", adc_threshold=None):
    """EVERY recorded matrix -> one lossless PNG frame (frame_00000.png ...) and/or one video frame.

    frames_dir  folder for the PNG frames, or None (v38 collection: video only)
    video_path  .mp4 to write, or None (v38 processing of a session that already has its video)
    adc_threshold: raw values below it are set to 0 before drawing (core/render.py step 0);
    None = the current Settings value.

    The PNG frames are what COP/MAX, Static Info, Mid-Frame Overview and the
    Spot Marching analysis decode. They used to be read back out of the
    compressed .mp4 (mp4v), which shifts colours and therefore decoded
    pressure and contact area. The video is still written for the Videos tab.

    v35: the frames are rendered on a pool of worker processes (core/parallel.py). They are the
    same pixels render_for_saving() always produced, collected in order, so the PNG files and
    the video are identical to the serial run.

    v38: a Data Processing job can cancel between two frames (core.parallel.scope); a video that was
    being created is then removed, never left half-written.
    """
    from core import parallel
    if frames_dir:
        os.makedirs(frames_dir, exist_ok=True)
    writer = None
    video_ok = False
    if video_path:
        writer = cv2.VideoWriter(video_path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps),
                                 (RECORDING_SIZE, RECORDING_SIZE))
        video_ok = writer.isOpened()
        if not video_ok:
            status(f"ERROR: Could not create video:\n{video_path}")
    if adc_threshold is None:
        adc_threshold = RND.adc_threshold()
    total = len(samples)
    what = "frames/video" if frames_dir and video_path else ("frames" if frames_dir else "video")
    jobs = [(i, np.asarray(matrix, dtype=float), RECORDING_SIZE, int(adc_threshold), frames_dir)
            for i, (_t, matrix) in enumerate(samples)]
    finished = False
    try:
        for i, frame in enumerate(parallel.imap_ordered(_render_frame_job, jobs, min_parallel=24)):
            if video_ok:
                writer.write(frame)
            if i % 100 == 0 or i == total - 1:
                status(f"Creating {phase_name} {what}: {i + 1}/{total}")
        finished = True
    finally:
        if writer is not None:
            writer.release()
        if video_path and not finished:
            try:
                os.remove(video_path)
            except OSError:
                pass
    return video_ok


def recording_parts(session_dir, subject_tag, session_timestamp):
    """{"EYES_OPEN": (eye name, Frames folder, video path, CG prefix, title), ...} of a recording folder."""
    out = {}
    for phase, eye_name, cg_prefix, title in (
        ("EYES_OPEN", "EyesOpen", "Eyes_open_", "Eyes Open"),
        ("EYES_CLOSED", "EyesClosed", "Eyes_close_", "Eyes Closed"),
    ):
        out[phase] = (eye_name, os.path.join(session_dir, f"Frames_{eye_name}"),
                      os.path.join(session_dir, f"video_{eye_name}_{subject_tag}_{session_timestamp}.mp4"), cg_prefix, title)
    return out


def write_recording_meta(session_dir, subject_tag, session_timestamp, samples, mode="postural", adc_threshold=None,
                         gaussian_sigma=None):
    """recording_meta.json: mode, ADC threshold, gaussian sigma and every frame's time of each phase."""
    import json
    meta = {"mode": mode, "recording_size": RECORDING_SIZE, "subject_tag": subject_tag,
            "session_timestamp": session_timestamp, "adc_threshold": int(adc_threshold)}
    if gaussian_sigma is not None:
        meta["gaussian_sigma"] = float(gaussian_sigma)
    for phase in ("EYES_OPEN", "EYES_CLOSED"):
        data = list(samples.get(phase) or [])
        fps = actual_fps(data) if len(data) >= 2 else None
        if fps:
            t = np.array([d[0] for d in data], dtype=float)
            meta[phase] = {"count": len(data), "fps": fps, "elapsed": [round(float(v), 6) for v in t]}
    try:
        with open(os.path.join(session_dir, "recording_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
    except OSError:
        pass
    return meta


def process_recording(session_dir, subject_tag, session_timestamp, samples, subject_weight,
                      status=print, mode="postural", adc_threshold=None, frames=True, video="always",
                      meta="always", on_stage=None):
    """Video, frames, COP/MAX/COP 4Q, CG CSV + plot and Static Info for both phases.

    samples = {"EYES_OPEN": [(elapsed_s, 16x16 matrix), ...], "EYES_CLOSED": [...]}
    adc_threshold: see write_frames_and_video (None = current Settings value).

    v38 split (the defaults keep the v37 behaviour for scripts):
        frames  True   PNG frames + COP / MAX / CG / COP 4Q / Static Info   (Data Processing)
                False  nothing derived                                       (collection)
        video   "always" | "missing" (only if the .mp4 is not there yet) | False
        meta    "always" | "missing" - recording_meta.json (per-frame times, fps, mode, ADC threshold,
                gaussian sigma); written by the collection, never rewritten by processing
        on_stage(text) is told which step runs (Data Processing progress).
    Returns True when every phase with data was handled.
    """
    from core import parallel

    def stage(text):
        if on_stage:
            try:
                on_stage(text)
            except Exception:
                pass

    start = time.perf_counter()
    if adc_threshold is None:
        adc_threshold = RND.adc_threshold()
    meta_path = os.path.join(session_dir, "recording_meta.json")
    if meta == "always" or (meta == "missing" and not os.path.isfile(meta_path)):
        write_recording_meta(session_dir, subject_tag, session_timestamp, samples, mode, adc_threshold,
                             gaussian_sigma=RND.gaussian_sigma())
    parts = recording_parts(session_dir, subject_tag, session_timestamp)
    ran_any = False
    all_ok = True
    for phase in ("EYES_OPEN", "EYES_CLOSED"):
        eye_name, frames_dir, video_path, cg_prefix, title = parts[phase]
        data = list(samples.get(phase) or [])
        status(f"{title}: {len(data)} matrices received.")
        if len(data) < 2:
            status(f"Not enough {title} matrices for video.")
            continue
        fps = actual_fps(data)
        if not fps:
            status(f"{phase}: could not calculate actual FPS.")
            continue
        status(f"{phase}: {len(data)} Arduino matrices received at approximately {fps:.3f} samples/sec.")
        want_video = video == "always" or (video == "missing" and not _existing_video(session_dir, eye_name))
        if not frames and not want_video:
            ran_any = True
            continue
        try:
            stage(f"{title}: {'frames' if frames else 'video'}")
            write_frames_and_video(data, frames_dir if frames else None, video_path if want_video else None, fps,
                                   status, phase, adc_threshold=adc_threshold)
            if frames:
                parallel.check_cancel()
                status(f"Processing {title} COP/MAX...")
                video_to_cop.run_pipeline_on_frames(
                    frames_output_dir=frames_dir,
                    cop_output_root=os.path.join(session_dir, f"COP_{eye_name}_{subject_tag}"),
                    max_output_root=os.path.join(session_dir, f"MAX_{eye_name}_{subject_tag}"),
                    cg_csv_path=os.path.join(session_dir, f"{cg_prefix}CG_variation_csv.csv"),
                    cg_image_path=os.path.join(session_dir, f"{cg_prefix}CG_variation_plot.png"),
                    quadrant_cop_output_root=os.path.join(session_dir, f"COP4Q_{eye_name}_{subject_tag}"),
                    weight_kg=subject_weight,
                    image_ext=".png",
                    on_stage=lambda text, t=title: stage(f"{t}: {text}"),
                )
            ran_any = True
        except parallel.Cancelled:
            raise
        except Exception as e:
            all_ok = False
            status(f"{title} COP/MAX error: {e}")
    status(f"{'Processing' if frames else 'Saving the video'} completed in {time.perf_counter() - start:.2f} seconds.")
    if frames:
        status("Report is ready." if ran_any else "No sufficient data was captured for reporting.")
    return ran_any and all_ok


def _existing_video(session_dir, eye_name):
    """True if the folder already has the .mp4 of this phase (any tag / timestamp in the name)."""
    prefix = f"video_{eye_name}".lower()
    try:
        return any(n.lower().startswith(prefix) and n.lower().endswith(".mp4") for n in os.listdir(session_dir))
    except OSError:
        return False


# ==============================================================
# MAIN FUNCTION
# ==============================================================

def run_posturography(
    subject_name,
    subject_weight,
    subject_height,
    parent_frame,
    serial_port="COM6",
    on_status=None,
    on_complete=None,
    on_abort=None,
    on_hardware_error=None,
    test_completed_callback=None,
    SAVE_DIR=fr"research internship\Dept Data\Our_Pipeline_outputs",
    analysis_dir_name="Postural_Analysis",
    phase_durations=None,
    session_dir=None,
    mode="postural",
    defer_processing=False,
    on_recorded=None,
    demographics=None,
    write_session_info=True,
    adc_threshold=None,
    start_buffer_seconds=5,
    process_frames=False,
    wait_for_start=False,
):
    """
    Run posturography capture.

    Arduino acquisition:
        Independent background thread.

    Matplotlib:
        Independent display loop.

    CSV:
        Every complete matrix received from Arduino is recorded.

    Video:
        Created after acquisition from every received matrix.

    v26 options:
        mode              "postural" or "spot_marching" (Demo Mat behaviour,
                          stored in recording_meta.json)
        defer_processing  True: when the recording ends (or Stop -> save),
                          acquisition stops and on_recorded(handle) is called
                          instead of processing right away. handle["process"]
                          (status) runs the processing later - used to chain
                          Spot Marching -> Postural and process both at the end.
        demographics      {"age", "gender", "shoe_size"} for session_info
        write_session_info False when the folder already has one (Spot session)

    v29:
        adc_threshold     raw values below it are set to 0 before anything is
                          drawn (live view, frames, video) or calculated. None =
                          Settings value when the test starts; it is kept for the
                          whole test. The continuous_*.csv files keep raw values.

    v38:
        process_frames    False (default): when the recording ends only the
                          video and recording_meta.json are written - the raw
                          continuous_*.csv files are already on disk. Frames,
                          COP / MAX / COP 4Q, CG and Static Info are made later
                          on request (Data Processing page, core/processing.py).
                          True: the v37 behaviour (everything at once).

    v38.3:
        wait_for_start    True: the test opens with a LIVE PREVIEW (the mat is shown, nothing is
                          recorded, no timer) so the position on the mat can be checked; controls
                          ["begin"]() starts the start buffer, then the recording.
        start buffer      the live mat is shown during the buffer too (before, the picture stood
                          still); nothing of the preview or the buffer is recorded, so neither is
                          in the raw recording or the video.

    Returns:
        Dictionary containing GUI and stop controls.
    """

    # ==========================================================
    # STATUS
    # ==========================================================

    def status(msg):

        print(msg)

        if on_status:

            try:
                on_status(msg)
            except Exception:
                pass

    # The GUI this test is shown in (capture_host.py): the Qt GUI passes
    # a host object, the old Tk GUI passes a frame.
    host = as_host(parent_frame)

    # one ADC threshold for the whole test (live view, frames, analysis)
    adc_threshold = (RND.adc_threshold() if adc_threshold is None
                     else RND.clean_adc_threshold(adc_threshold, 0))
    # v38: the drawing settings of THIS test, kept for the video written after the recording (another
    # test may start - and set its own Remove background - while the video is still being written)
    draw_settings = {"white": (RND.white_background_enabled(), RND._white_threshold()),
                     "sigma": RND.gaussian_sigma()}

    # ==========================================================
    # DIRECTORY
    # ==========================================================

    base_save_dir = os.path.join(
        SAVE_DIR,
        str(subject_name),
        str(analysis_dir_name)
    )

    # For an appended Postural test (for example, after Spot Marching),
    # session_dir is already the Spot session's own folder/subfolder.
    # Do not create a separate top-level Postural_Analysis directory.
    if session_dir is None:
        os.makedirs(
            base_save_dir,
            exist_ok=True
        )

    # ==========================================================
    # SERIAL CONNECTION
    # ==========================================================

    demo_mode = str(serial_port).strip().upper() == DEMO_MAT_PORT
    ser = None
    if demo_mode:
        from demo_mat import generate_matrix
        status("Demo Mat selected - generating synthetic pressure frames.")
    else:
        try:
            # v38.11: core/mat_link reads the fast binary firmware and the old text one,
            # and gives every frame the time it was measured.
            # Plantar Pose Analysis: the connection comes from core/mat_hub (shared with the live preview
            # when "mat live data" is on, a fresh one otherwise). Same methods either way.
            from core.mat_hub import open_link
            ser = open_link(serial_port, status=status)
        except Exception as e:
            status(
                f"Error opening serial port "
                f"{serial_port}: {e}"
            )
            if on_complete:
                try:
                    on_complete(base_save_dir)
                except TypeError:
                    on_complete()
            return None

    # Optional per-test phase durations. The existing module defaults are
    # preserved for normal Postural tests; Spot Marching passes (15, 2, 15).
    global PHASE1_DURATION, PAUSE_DURATION, PHASE2_DURATION
    if phase_durations is not None:
        _phase1 = float(phase_durations[0])
        _pause = float(phase_durations[1])
        _phase2 = float(phase_durations[2])
    else:
        _phase1, _pause, _phase2 = PHASE1_DURATION, PAUSE_DURATION, PHASE2_DURATION

    # ==========================================================
    # SESSION
    # ==========================================================

    session_timestamp = datetime.now().strftime(
        "%d-%m-%Y_%H-%M"
    )

    subject_tag = (
        f"{subject_name}_{subject_weight}kg"
    )

    if session_dir is None:
        session_dir = os.path.join(
            base_save_dir,
            session_timestamp
        )
    else:
        session_dir = os.path.abspath(str(session_dir))

    os.makedirs(
        session_dir,
        exist_ok=True
    )

    # ==========================================================
    # FILE PATHS
    # ==========================================================

    csv_eyes_open = os.path.join(
        session_dir,
        f"continuous_EyesOpen_"
        f"{subject_tag}_{session_timestamp}.csv"
    )

    csv_eyes_closed = os.path.join(
        session_dir,
        f"continuous_EyesClosed_"
        f"{subject_tag}_{session_timestamp}.csv"
    )

    session_info_path = os.path.join(
        session_dir,
        f"session_info_"
        f"{subject_tag}_{session_timestamp}.csv"
    )

    # ==========================================================
    # INITIALIZE CSV
    # ==========================================================

    def init_csv(filepath):

        with open(
            filepath,
            "w",
            newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow(
                [
                    "Timestamp",
                    "Elapsed_Sec",
                    "Row_Index"
                ]
                +
                [
                    f"Col_{c}"
                    for c in range(16)
                ]
            )

    init_csv(csv_eyes_open)
    init_csv(csv_eyes_closed)

    # ==========================================================
    # SESSION INFO
    # ==========================================================

    demographics = demographics or {}
    if write_session_info:
        S.write_session_info(
            session_info_path, subject_name, subject_weight, subject_height, session_timestamp,
            age=demographics.get("age"), gender=demographics.get("gender"),
            shoe_size=demographics.get("shoe_size"), foot_joint_condition=demographics.get("foot_joint_condition"),
            test_type="Spot Marching" if mode == "spot_marching" else "Postural",
            adc_threshold=adc_threshold,
        )
    else:
        session_info_path = None

    # ==========================================================
    # SHARED DATA
    # ==========================================================

    #
    # Latest matrix ONLY for Matplotlib.
    #

    latest_raw_data = np.zeros(
        (16, 16),
        dtype=float
    )

    data_lock = threading.Lock()

    #
    # Acquisition state.
    #

    acquisition_running = {
        "running": True
    }

    #
    # Phase state.
    #

    _start_buffer = max(0.0, float(start_buffer_seconds or 0))
    phase_state = {
        "phase": "PREVIEW" if wait_for_start else ("BUFFER" if _start_buffer > 0 else "EYES_OPEN"),
        "start_time": time.perf_counter()
    }

    phase_lock = threading.Lock()

    #
    # ALL RECEIVED SENSOR DATA.
    #
    # Every complete matrix received from Arduino
    # is stored here.
    #
    # Format:
    #
    # {
    #     "EYES_OPEN": [
    #         (timestamp, matrix),
    #         (timestamp, matrix),
    #         ...
    #     ],
    #
    #     "EYES_CLOSED": [...]
    # }
    #

    recorded_data = {
        "EYES_OPEN": [],
        "EYES_CLOSED": []
    }

    recorded_data_lock = threading.Lock()

    # ==========================================================
    # FIGURE
    # ==========================================================

    fig, ax = plt.subplots(
        figsize=(6, 6)
    )

    matrix_data = np.zeros(
        (16, 16)
    )

    im = ax.imshow(
        matrix_data,
        cmap=plt.cm.jet,
        origin="lower",
        vmin=0,
        vmax=100,
        interpolation="bicubic"
    )

    status_text = ax.text(
        0.5,
        0.93,
        "",
        transform=ax.transAxes,
        color="white",
        fontsize=12,
        fontweight="bold",
        ha="center",
        va="center",
        bbox=dict(
            boxstyle="round,pad=0.5",
            facecolor="black",
            alpha=0.7
        )
    )

    ax.set_title(
        "Plantar Pressure Distribution",
        fontsize=11,
        fontweight="bold"
    )

    fig.colorbar(
        im,
        ax=ax,
        label="Pressure Intensity (ADC Value)"
    )

    ax.axis("off")

    # ==========================================================
    # CURRENT PHASE
    # ==========================================================

    def get_current_phase():

        with phase_lock:

            return phase_state["phase"]

    def get_phase_info():
        """(phase, perf_counter time it started) - for the camera recorder (Plantar Pose Analysis)."""
        with phase_lock:
            return phase_state["phase"], phase_state["start_time"]

    def begin():
        """v38.3: the position on the mat is fine - leave the live preview; the start buffer (live mat, nothing
        recorded) and then the recording begin. False if the test is not in the preview."""
        with phase_lock:
            if phase_state["phase"] != "PREVIEW":
                return False
            phase_state["phase"] = "BUFFER" if _start_buffer > 0 else "EYES_OPEN"
            phase_state["start_time"] = time.perf_counter()
        status(f"Start pressed: {_start_buffer:g} s start buffer (live mat, not recorded), then the recording."
               if _start_buffer > 0 else f"Start pressed: eyes-open recording started for {_phase1:g} seconds.")
        return True

    # ==========================================================
    # SERIAL READER
    #
    # THIS IS THE MOST IMPORTANT PART.
    #
    # It does NOT depend on Matplotlib.
    #
    # It continuously reads the Arduino.
    # ==========================================================

    def serial_reader():

        nonlocal latest_raw_data

        if demo_mode:
            status("Demo Mat acquisition started.")
            while acquisition_running["running"]:
                receive_time = time.perf_counter()
                with phase_lock:
                    current_phase = phase_state["phase"]
                    phase_start = phase_state["start_time"]
                elapsed = receive_time - phase_start

                if current_phase == "FINISHED":
                    time.sleep(0.02)
                    continue

                matrix = generate_matrix(elapsed, current_phase, mode=mode)
                with data_lock:
                    latest_raw_data = matrix.copy()

                if current_phase in ("EYES_OPEN", "EYES_CLOSED"):
                    with recorded_data_lock:
                        recorded_data[current_phase].append((elapsed, matrix.copy()))
                    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    csv_path = csv_eyes_open if current_phase == "EYES_OPEN" else csv_eyes_closed
                    with open(csv_path, "a", newline="") as file:
                        writer = csv.writer(file)
                        for r_idx, row in enumerate(matrix):
                            writer.writerow([timestamp_str, f"{elapsed:.6f}", r_idx] + list(row))
                time.sleep(0.05)
            return

        status("Arduino acquisition started.")
        while acquisition_running["running"]:
            if ser.error:
                serial_error["message"] = ser.error
                acquisition_running["running"] = False
                break
            for frame in ser.read(timeout=0.05):
                matrix = frame.matrix
                if matrix.shape != (16, 16):
                    continue
                with phase_lock:
                    current_phase = phase_state["phase"]
                    phase_start = phase_state["start_time"]
                # v38.11: frame.t is when the mat MEASURED the frame (fast firmware) or when it
                # arrived (old firmware). A frame measured before this phase began belongs to
                # the time before it, so it is shown but not recorded.
                elapsed = frame.t - phase_start
                with data_lock:
                    latest_raw_data = matrix.copy()
                if current_phase in ("EYES_OPEN", "EYES_CLOSED") and elapsed >= 0:
                    with recorded_data_lock:
                        recorded_data[current_phase].append((elapsed, matrix.copy()))
                    timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
                    csv_path = csv_eyes_open if current_phase == "EYES_OPEN" else csv_eyes_closed
                    with open(csv_path, "a", newline="") as file:
                        writer = csv.writer(file)
                        for r_idx, row in enumerate(matrix):
                            writer.writerow([timestamp_str, f"{elapsed:.6f}", r_idx] + list(row))
        if ser.dropped:
            status(f"Pressure mat: {ser.dropped} frame(s) were lost on the USB cable during this test.")

    # ==========================================================
    # START ACQUISITION THREAD
    # ==========================================================

    serial_thread = threading.Thread(
        target=serial_reader,
        daemon=True
    )

    serial_thread.start()

    # ==========================================================
    # SNAPSHOT
    # ==========================================================

    def save_snapshot():

        with data_lock:

            snapshot_data = (
                latest_raw_data.copy()
            )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )[:-3]

        current_phase = (
            get_current_phase()
        )

        # ------------------------------------------------------
        # PNG
        # ------------------------------------------------------

        img_filename = os.path.join(
            session_dir,
            f"snapshot_Heatmap_"
            f"{current_phase}_{timestamp}.png"
        )

        # Saved with matplotlib's default white look regardless of the
        # UI theme, so snapshot PNGs are identical to before theming.
        with host.plain_figure(fig):

            fig.savefig(
                img_filename,
                bbox_inches="tight",
                dpi=300
            )

        if RND.white_background_enabled():          # Settings -> Remove background
            RND.remove_background_file(img_filename, "matplotlib")

        # ------------------------------------------------------
        # ADC
        # ------------------------------------------------------

        adc_filename = os.path.join(
            session_dir,
            f"snapshot_ADC_"
            f"{current_phase}_{timestamp}.csv"
        )

        np.savetxt(
            adc_filename,
            snapshot_data,
            fmt="%d",
            delimiter=","
        )

        # ------------------------------------------------------
        # VOLTAGE
        # ------------------------------------------------------

        voltage_matrix = (
            snapshot_data / 1023.0
        ) * 5.0

        voltage_filename = os.path.join(
            session_dir,
            f"snapshot_Voltage_"
            f"{current_phase}_{timestamp}.csv"
        )

        np.savetxt(
            voltage_filename,
            voltage_matrix,
            fmt="%.3f",
            delimiter=","
        )

        status(
            f"Manual snapshot saved "
            f"({current_phase})"
        )

    # ==========================================================
    # KEYBOARD
    # ==========================================================

    def on_key_press(event):

        if event.key in [
            "s",
            "S",
            " "
        ]:

            save_snapshot()

    fig.canvas.mpl_connect(
        "key_press_event",
        on_key_press
    )

    # ==========================================================
    # PROCESSING IMAGE → VIDEO FRAME
    # ==========================================================

    def matrix_to_video_frame(matrix):
        # Same processing as the live view (noise floor, gaussian, per-frame
        # scaling, 480 px, JET) - now defined once in core/render.py so the
        # Spot Marching baseline is drawn by exactly the same code.
        return RND.render_heatmap(matrix, RECORDING_SIZE, threshold=adc_threshold)

    # ==========================================================
    # FINISH FLAGS
    # ==========================================================

    finished_flag = {
        "done": False
    }

    # A physical serial disconnect is different from an operator choosing
    # Stop -> Discard. It must abort the test automatically and discard all
    # partial files without entering Matplotlib's exception dialog.
    serial_error = {"message": None}

    capture_stopped_flag = {
        "stopped": False
    }

    # ==========================================================
    # STOP CAPTURE
    # ==========================================================

    def stop_capture_now():

        if capture_stopped_flag["stopped"]:

            return

        capture_stopped_flag["stopped"] = True

        # ------------------------------------------------------
        # Stop Matplotlib
        # ------------------------------------------------------

        try:

            ani.event_source.stop()

        except Exception:

            pass

        # ------------------------------------------------------
        # Stop acquisition
        # ------------------------------------------------------

        acquisition_running[
            "running"
        ] = False

        try:

            if ser is not None:
                ser.close()

        except Exception:

            pass

        # ------------------------------------------------------
        # Allow reader thread to finish
        # ------------------------------------------------------

        try:

            if serial_thread.is_alive():

                serial_thread.join(
                    timeout=1.0
                )

        except Exception:

            pass

    # ==========================================================
    # FINALIZE
    # ==========================================================

    def finalize():

        if finished_flag["done"]:

            return

        finished_flag["done"] = True

        # STOP ACQUISITION IMMEDIATELY
        stop_capture_now()

        with recorded_data_lock:
            samples = {k: list(v) for k, v in recorded_data.items()}

        def process(status_cb=None):
            with RND.overrides(white=draw_settings["white"], sigma=draw_settings["sigma"]):
                return process_recording(
                    session_dir, subject_tag, session_timestamp, samples, subject_weight,
                    status=status_cb or status, mode=mode, adc_threshold=adc_threshold,
                    frames=bool(process_frames), video="always", meta="always",
                )

        if defer_processing:
            # Spot Marching -> (Postural) chain: keep the recording, process later.
            status("Recording finished - processing starts after the last test.")
            if on_recorded:
                try:
                    on_recorded({
                        "session_dir": session_dir,
                        "process": process,
                        "counts": {k: len(v) for k, v in samples.items()},
                        "mode": mode,
                    })
                except Exception as e:
                    status(f"Could not hand over the recording: {e}")
            return

        def worker():
            status("Arduino acquisition finished.")
            try:
                process()
            except Exception as e:
                status(f"Processing error: {e}")
            if on_complete:
                try:
                    on_complete(session_dir)
                except TypeError:
                    try:
                        on_complete()
                    except Exception:
                        pass

        threading.Thread(target=worker, daemon=True).start()

    # ==========================================================
    # DISCARD
    # ==========================================================

    def discard():

        if finished_flag["done"]:

            return

        finished_flag["done"] = True

        stop_capture_now()

        # ------------------------------------------------------
        # Delete CSV/session files
        # ------------------------------------------------------

        for path in (
            csv_eyes_open,
            csv_eyes_closed,
            session_info_path
        ):

            if not path:
                continue

            try:

                os.remove(path)

            except OSError:

                pass

        # ------------------------------------------------------
        # Remove empty directory
        # ------------------------------------------------------

        try:

            if os.path.isdir(
                session_dir
            ):

                if not os.listdir(
                    session_dir
                ):

                    os.rmdir(
                        session_dir
                    )

        except OSError:

            pass

        status(
            f"Test stopped and discarded "
            f"for {subject_name}."
        )

        if on_abort:

            try:
                on_abort()
            except Exception:
                pass

        elif on_complete:

            try:
                on_complete(
                    session_dir
                )
            except TypeError:
                try:
                    on_complete()
                except Exception:
                    pass

    def abort_hardware_error():
        """Stop acquisition and discard the entire incomplete test."""
        if finished_flag["done"]:
            return
        finished_flag["done"] = True
        stop_capture_now()

        for path in (csv_eyes_open, csv_eyes_closed, session_info_path):
            if not path:
                continue
            try:
                os.remove(path)
            except OSError:
                pass

        try:
            if os.path.isdir(session_dir) and not os.listdir(session_dir):
                os.rmdir(session_dir)
        except OSError:
            pass

        reason = serial_error["message"] or (
            "Arduino / pressure mat disconnected during the test. "
            "The test was stopped and no data was saved."
        )
        status(reason)
        callback = on_hardware_error or on_abort
        if callback:
            try:
                callback(reason)
            except TypeError:
                callback()
            except Exception:
                pass

    # ==========================================================
    # MATPLOTLIB DISPLAY UPDATE
    #
    # IMPORTANT:
    #
    # NO SERIAL READING HERE.
    #
    # This function only displays latest_raw_data.
    # ==========================================================

    def update_display(frame):

        if serial_error["message"]:
            abort_hardware_error()
            return []

        # ------------------------------------------------------
        # Current phase
        # ------------------------------------------------------

        now = time.perf_counter()

        with phase_lock:

            phase = (
                phase_state["phase"]
            )

            phase_start = (
                phase_state["start_time"]
            )

        elapsed_in_phase = (
            now -
            phase_start
        )

        # ======================================================
        # PRE-TEST BUFFER (no frames are recorded during this phase)
        # ======================================================

        if phase == "PREVIEW":
            # v38.3: live mat, nothing recorded, no timer - the operator checks the position, then presses Start
            status_text.set_text("LIVE — CHECK THE POSITION, THEN PRESS START")
            status_text.set_color("#7FDBFF")

        if phase == "BUFFER":
            remaining = max(0.0, _start_buffer - elapsed_in_phase)
            status_text.set_text(f"GET READY — {'SPOT MATCHING' if mode == 'spot_marching' else 'EYES OPEN'} "
                                 f"({remaining:.1f}s)")
            status_text.set_color("#FFD700")
            if elapsed_in_phase >= _start_buffer:
                with phase_lock:
                    phase_state["phase"] = "EYES_OPEN"
                    phase_state["start_time"] = time.perf_counter()
                status(f"Start buffer complete. Eyes-open recording started for {_phase1:g} seconds.")
            # v38.3: no early return - the live mat keeps being drawn during the buffer (nothing is recorded)

        # ======================================================
        # EYES OPEN
        # ======================================================

        if phase == "EYES_OPEN":

            remaining = max(
                0.0,
                _phase1
                -
                elapsed_in_phase
            )

            status_text.set_text(
                (f"SPOT MATCHING ({remaining:.1f}s)" if mode == "spot_marching"
                 else f"PHASE 1: EYES OPEN ({remaining:.1f}s)")
            )

            status_text.set_color(
                "#00FF00"
            )

            if (
                elapsed_in_phase
                >=
                _phase1
            ):

                with phase_lock:

                    phase_state["phase"] = (
                        "PAUSE"
                    )

                    phase_state[
                        "start_time"
                    ] = time.perf_counter()

                status(
                    ("Spot Matching capture complete; finalizing recording." if mode == "spot_marching"
                     else f"Phase 1 complete. Pausing for {_pause:g} seconds...")
                )

                return [
                    im,
                    status_text
                ]

        # ======================================================
        # PAUSE
        # ======================================================

        elif phase == "PAUSE":

            remaining = max(
                0.0,
                _pause
                -
                elapsed_in_phase
            )

            status_text.set_text(
                ("Transition" if mode == "spot_marching" else f"PAUSE - CLOSE EYES ({remaining:.1f}s)")
            )

            status_text.set_color(
                "#FFD700"
            )

            if (
                elapsed_in_phase
                >=
                _pause
            ):

                with phase_lock:

                    phase_state["phase"] = (
                        "EYES_CLOSED"
                    )

                    phase_state[
                        "start_time"
                    ] = time.perf_counter()

                status(
                    ("Spot Matching finalization phase." if mode == "spot_marching"
                     else f"Phase 2 started for {_phase2:g} seconds.")
                )

                return [
                    im,
                    status_text
                ]

        # ======================================================
        # EYES CLOSED
        # ======================================================

        elif phase == "EYES_CLOSED":

            remaining = max(
                0.0,
                _phase2
                -
                elapsed_in_phase
            )

            status_text.set_text(
                ("Finalizing Spot Matching…" if mode == "spot_marching"
                 else f"PHASE 2: EYES CLOSED ({remaining:.1f}s)")
            )

            status_text.set_color(
                "#FF3333"
            )

            if (
                elapsed_in_phase
                >=
                _phase2
            ):

                with phase_lock:

                    phase_state["phase"] = (
                        "FINISHED"
                    )

                status_text.set_text(
                    ("SPOT MATCHING COMPLETE!\n\nSaving the recording…" if mode == "spot_marching"
                     else "TEST COMPLETED!\n\nSaving the recording and its video…")
                )

                status_text.set_color(
                    "#00FFFF"
                )

                status(
                    "Test completely finished. "
                    + ("Saving the recording and its video..." if not process_frames else "Processing data...")
                )

                if test_completed_callback:

                    try:

                        test_completed_callback()

                    except Exception:

                        pass

                finalize()

                return [
                    im,
                    status_text
                ]

        # ======================================================
        # FINISHED
        # ======================================================

        elif phase == "FINISHED":

            return [
                im,
                status_text
            ]

        # ======================================================
        # GET LATEST ARDUINO MATRIX
        #
        # This is the ONLY data Matplotlib needs.
        # ======================================================

        with data_lock:

            data_float = (
                latest_raw_data.copy()
            )

        # ======================================================
        # DISPLAY PROCESSING
        #
        # ADC threshold (v29), noise floor, gaussian and dynamic
        # contrast - core/render.py, the same steps the recorded
        # frames are drawn with, so the live view shows what is saved.
        # ======================================================

        smoothed_data = RND.smoothed_matrix(
            data_float,
            adc_threshold
        )

        im.set_clim(
            vmin=0,
            vmax=RND.display_vmax(smoothed_data)
        )

        # ------------------------------------------------------
        # Display
        # ------------------------------------------------------

        im.set_data(
            smoothed_data
        )

        return [
            im,
            status_text
        ]

    # ==========================================================
    # EMBED MATPLOTLIB
    # ==========================================================

    canvas = host.embed_figure(
        fig
    )

    # ==========================================================
    # MATPLOTLIB ANIMATION
    #
    # ONLY DISPLAY RATE.
    #
    # Arduino acquisition is completely independent.
    # ==========================================================

    ani = FuncAnimation(
        fig,
        update_display,
        interval=1000 / DISPLAY_FPS,
        blit=False
    )

    canvas.draw()

    # ==========================================================
    # STATUS
    # ==========================================================

    status(
        f"Posturography initialized for "
        f"{subject_name} "
        f"({subject_weight} kg, "
        f"{subject_height} cm)."
    )

    status(
        "Arduino acquisition is running "
        "independently from Matplotlib."
    )

    status(
        f"Live Matplotlib display: "
        f"{DISPLAY_FPS} FPS."
    )

    status(
        f"Video resolution: "
        f"{RECORDING_SIZE} x "
        f"{RECORDING_SIZE}."
    )

    # ==========================================================
    # RETURN
    # ==========================================================

    return {

        "figure": fig,

        "canvas": canvas,

        "stop": finalize,

        "stop_and_save": finalize,

        "stop_and_discard": discard,

        "stop_capture_now": stop_capture_now,

        "begin": begin,                                # v38.3: live preview -> start buffer -> recording

        "phase": get_current_phase,

        # Plantar Pose Analysis: (phase, perf_counter time it started) - the camera recorder starts and
        # ends its clips on exactly the clock the mat frames are timed on (core/camera.py CameraRun.follow)
        "phase_info": get_phase_info,

        "files_folder": session_dir
    }