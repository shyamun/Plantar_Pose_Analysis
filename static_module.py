"""
Static capture pipeline - GUI-embeddable module
===================================================

Sibling module to posturography_module.py, for the "Static" test type.

Static is a SINGLE INSTANTANEOUS SNAPSHOT, not a timed multi-phase
video capture:
  - no Eyes Open / pause / Eyes Closed phase machine
  - no video recording, no fix_video_fps(), no video_to_cop report
  - just: show a live heatmap preview so the subject can be positioned
    on the mat, then on demand grab ONE frame and save it

This intentionally mirrors posturography_module.py's manual snapshot
feature (save_snapshot() / the 's'/space keybinding), since that is
already exactly "a single instantaneous snapshot, plus CSV" - Static
just makes that the whole test instead of a side-feature of a longer
recording.

Reused as-is from posturography_module.py's approach:
  - subject_name/subject_weight/subject_height as plain function
    parameters (no input() prompts)
  - the live heatmap embedded INSIDE a Tkinter frame via
    FigureCanvasTkAgg, not a separate plt.show() window
  - the same imshow/colorbar/title styling
  - the same read_matrix() serial-frame reader (hardware-reading body
    left commented out here too, since it isn't wired up yet - see
    the NOTE below)
  - the same ADC CSV + Voltage CSV (ADC/1023*5.0) snapshot format
  - closures/small mutable dicts instead of module-level globals,
    since this now lives inside a function, not a script

What's different from posturography_module.py, because a static test
has no fixed duration and no defined "done" moment on its own:
  - a "Capture Snapshot" button is added directly under the live
    heatmap (inside parent_frame) - the subject/operator watches the
    live preview and clicks it (or presses 's'/space) whenever ready
  - there's no automatic finalize()/background report thread, because
    there's no video to re-encode and no COP/MAX pipeline to run for
    a single frame - on_complete() fires right after the snapshot is
    written to disk

NOTE: the serial-reading body of read_matrix() is commented out below,
matching the current state of posturography_module.py (hardware not
connected yet). Until it's uncommented, current_raw_data stays all
zeros, so a captured snapshot will be an all-zero placeholder. A
status message says so explicitly at capture time instead of silently
saving a blank file and leaving you to wonder why - uncomment the
`ser = ...` block and the body of read_matrix() once the mat/Arduino
is connected, and this note becomes a no-op (a real frame arrives as
normal).
"""

import os
import csv
import time
from datetime import datetime

import numpy as np
import serial
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from capture_host import as_host
import snapshot_analysis_module
from core import pressure as PU
from core import render as RND
from core import sessions as S


# ------------------------------------------------------------------
# SAME CONSTANT AS posturography_module.py
# ------------------------------------------------------------------
BAUD_RATE = 115200   # old text firmware; v38.11: core/mat_link picks 1 000 000 (binary) or this
DEMO_MAT_PORT = "DEMO"


def _shown_pressures(result):
    """1.3: the snapshot's average / maximum pressure as text in the unit of Settings (N/m² by default).
    The analysis itself stays in kPa (its result also carries g/cm²); N/m² = kPa x 1000."""
    try:
        import app_settings
        unit = app_settings.pressure_unit()
    except Exception:
        unit = "N/m2"
    if unit == "g/cm2":
        avg, mx = result.get("average_pressure_g_cm2"), result.get("maximum_pressure_g_cm2")
    else:
        avg, mx = (PU.convert(result.get("average_pressure_kPa"), unit),
                   PU.convert(result.get("maximum_pressure_kPa"), unit))
    label = PU.unit_label(unit)
    return (f"{PU.format_pressure(avg, unit)} {label}", f"{PU.format_pressure(mx, unit)} {label}")


def run_static_capture(
    subject_name,
    subject_weight,
    subject_height,
    parent_frame,
    serial_port="COM6",
    on_status=None,
    on_complete=None,
    on_abort=None,
    on_hardware_error=None,
    SAVE_DIR=fr"research internship\Dept Data\Our_Pipeline_outputs",
    save_dir=None,
    run_analysis=True,
    on_matrix=None,
    demographics=None,
    adc_threshold=None,
):
    """
    Shows a live heatmap preview embedded in parent_frame and lets the
    operator capture a single snapshot (heatmap PNG + ADC CSV +
    Voltage CSV) via a "Capture" button (or the 's'/space keys, same
    as posturography_module.py).

    on_status(str)  - optional callback for short status-line updates
    on_complete()   - optional callback fired once the snapshot has
                      been written to disk (the normal Capture path,
                      OR a "Stop -> Yes, save" that forced a capture)
    on_abort()      - optional callback fired instead of on_complete
                      when the test is stopped before ever capturing
                      and the operator chose to discard ("Stop ->
                      Discard"). If not given, on_complete() is used
                      as a fallback so the GUI still resets either way.
    SAVE_DIR        - base output folder; the subject's own subfolder
                       is created under it below (defaults to the
                       original hardcoded path if the caller doesn't
                       pass one)
    save_dir        - v26: save the snapshot directly into this folder
                      (no <subject>/Static_Analysis/<timestamp> folder and
                      no session_info - used for the Spot Marching baseline,
                      which belongs to the Spot Marching session folder)
    run_analysis    - False skips the pressure_results_Static.xlsx analysis
    on_matrix(m)    - called with the captured raw 16 x 16 matrix
    demographics    - {"age", "gender", "shoe_size"} for session_info
    adc_threshold   - v29: raw values below it are set to 0 before the
                      heatmap is drawn (live preview and the saved snapshot,
                      so the analysis only sees cells at or above it).
                      v30: the saved snapshot's background is removed with
                      it - everything outside the cells at or above it is
                      white, so the contact area is those cells only.
                      None = Settings value at the start of the test.
                      The ADC / Voltage CSVs keep the raw values.

    Returns a dict with the figure/canvas and manual control functions,
    in case the caller wants to end the test early (e.g. a GUI Stop
    button):
      - "stop_capture_now" - freezes the live preview IMMEDIATELY
        (stops the animation timer), with no save/discard decision
        made yet. A GUI should call this the instant its Stop button
        is clicked, before it even asks the operator whether to save.
      - "stop_and_save" - forces a capture right now (the same
        capture() the Capture button/'s'/space triggers); safe to call
        whether or not stop_capture_now() was already called.
      - "stop_and_discard" - freezes (if not already frozen) and
        cancels without ever capturing a snapshot.
      - "stop" - alias for "stop_and_save", kept for backwards
        compatibility.
    """

    def status(msg):
        print(msg)
        if on_status:
            on_status(msg)

    # one threshold for the whole test, even if Settings change meanwhile
    adc_threshold = (RND.adc_threshold() if adc_threshold is None
                     else RND.clean_adc_threshold(adc_threshold, 0))

    # ================================================================
    # SAME AS POSTURAL: destination folder, serial port
    # ================================================================
    if save_dir is None:
        SAVE_DIR = os.path.join(SAVE_DIR, subject_name)
        os.makedirs(SAVE_DIR, exist_ok=True)

        # Pressure-analysis outputs (grid Excel, pressure-visualization
        # PNG, running per-subject summary) go in their own subfolder so
        # they don't get mixed in with the raw snapshot/ADC/voltage files
        # static_module.py already writes directly into SAVE_DIR.
        STATIC_FOLDER = os.path.join(SAVE_DIR, "Static_Analysis")
        os.makedirs(STATIC_FOLDER, exist_ok=True)
    else:
        STATIC_FOLDER = os.path.abspath(str(save_dir))
        os.makedirs(STATIC_FOLDER, exist_ok=True)

    demo_mode = str(serial_port).strip().upper() == DEMO_MAT_PORT
    ser = None
    if demo_mode:
        from demo_mat import generate_matrix
        status("Demo Mat selected - showing synthetic live pressure data.")
    else:
        try:
            # v38.11: core/mat_link reads the fast binary firmware and the old text one.
            # Plantar Pose Analysis: the connection comes from core/mat_hub - the one the live preview
            # already holds when "mat live data" is on, a fresh one otherwise. Same methods either way.
            from core.mat_hub import open_link
            ser = open_link(serial_port, status=status)
        except Exception as e:
            status(f"Error opening serial port {serial_port}: {e}")
            if on_complete:
                on_complete()
            return None

    # ================================================================
    # SAME AS POSTURAL: figure/axes setup, embedded not plt.show()
    # ================================================================
    fig, ax = plt.subplots(figsize=(6, 6))
    matrix_data = np.zeros((16, 16))

    im = ax.imshow(
        matrix_data,
        cmap=plt.cm.jet,
        origin="lower",
        vmin=0,
        vmax=100,
        interpolation="bicubic",
    )

    status_text = ax.text(
        0.5, 0.93, "LIVE - position foot, then Capture",
        transform=ax.transAxes,
        color="white", fontsize=11, fontweight="bold",
        ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="black", alpha=0.7),
    )

    ax.set_title("Plantar Pressure Distribution (Static)", fontsize=11, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Pressure Intensity (ADC Value)")
    ax.axis("off")

    # current_raw_data needs `nonlocal` (assigned inside update() and
    # read by capture())
    current_raw_data = np.zeros((16, 16))
    ever_saw_real_frame = {"value": False}

    session_timestamp = datetime.now().strftime("%d-%m-%Y_%H-%M")
    subject_tag = f"{subject_name}_{subject_weight}kg"
    demographics = demographics or {}
    session_info_path = None
    if save_dir is None:
        STATIC_FOLDER = os.path.join(STATIC_FOLDER, f"{session_timestamp}")
        os.makedirs(STATIC_FOLDER, exist_ok=True)
        # session_info written immediately, same fields/format as postural
        session_info_path = os.path.join(STATIC_FOLDER, f"session_info_Static_{subject_tag}_{session_timestamp}.csv")
        S.write_session_info(session_info_path, subject_name, subject_weight, subject_height, session_timestamp,
                             age=demographics.get("age"), gender=demographics.get("gender"),
                             shoe_size=demographics.get("shoe_size"), test_type="Static",
                             foot_joint_condition=demographics.get("foot_joint_condition"),
                             adc_threshold=adc_threshold)

    status(
        f"Static test initialized for {subject_name} "
        f"({subject_weight} kg, {subject_height} cm). Watch the live "
        f"preview and click 'Capture' (or press 's'/space) when ready."
    )

    # ================================================================
    # SAME AS POSTURAL: serial frame reader
    # ================================================================
    demo_started = time.perf_counter()

    def read_matrix():
        if demo_mode:
            return generate_matrix(time.perf_counter() - demo_started, "STATIC", mode="static")

        if ser.error:
            hardware_error["message"] = ser.error
            return None
        frames = ser.read()
        if not frames:
            return None
        matrix = frames[-1].matrix
        if matrix.shape != (16, 16):
            return None
        return matrix.astype(int)

    finished_flag = {"done": False}
    capture_stopped_flag = {"stopped": False}
    hardware_error = {"message": None}

    # ================================================================
    # STOP CAPTURE NOW: the actual, immediate halt. Stops the
    # animation timer (so update() below never runs again - the live
    # preview freezes and current_raw_data stops changing) and disables
    # the Capture button.
    #
    # Split out from capture()/discard() so a GUI Stop button can call
    # THIS the instant it's clicked, before it even asks "save or
    # discard?" - otherwise the live preview (and, if the operator
    # picks "Yes, save", whatever ends up getting captured) just keeps
    # updating for as long as that question sits on screen, since
    # Messagebox.show_question() is modal to mouse/keyboard input but
    # does NOT pause Tkinter's after()-based timers, so the
    # FuncAnimation keeps ticking underneath it. capture()/discard()
    # both call this too (it's idempotent via capture_stopped_flag), so
    # a direct call to stop_and_save()/stop_and_discard() (or the
    # normal Capture button / 's'/space path) still works correctly
    # whether or not capture was already halted.
    # ================================================================
    def stop_capture_now():
        if capture_stopped_flag["stopped"]:
            return
        capture_stopped_flag["stopped"] = True

        try:
            ani.event_source.stop()
        except Exception:
            pass

        if ser is not None:
            ser.close()

        try:
            capture_button.config(state="disabled")
        except Exception:
            pass

    # ================================================================
    # CAPTURE: grabs whatever current_raw_data holds right now and
    # saves it - heatmap PNG + ADC CSV + Voltage CSV. This is the
    # static test's entire "finish up" step - no video, no COP/MAX
    # report, since there's only ever one frame.
    # ================================================================
    def capture():
        nonlocal current_raw_data

        if finished_flag["done"]:
            return
        finished_flag["done"] = True

        stop_capture_now()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

        # -----------------------------------------------------------
        # Save ONLY the sensor heatmap itself - no title, no colorbar, no status text.
        #
        # v35: the snapshot is drawn by core/render.py - the SAME renderer, size (480 px) and
        # footprint rule as every Postural / Spot Marching frame and the Spot Marching baseline.
        # Before, Static used a separate matplotlib picture that was then cut again with an extra
        # "cells >= ADC threshold" mask, so the same feet measured ~35 % LESS contact area (and
        # a higher "maximum pressure") in a Static test than in a Postural test.
        # Settings -> Remove background is applied by render_for_saving() exactly as for frames.
        # -----------------------------------------------------------
        img_filename = os.path.join(STATIC_FOLDER, f"snapshot_Heatmap_Static_{subject_tag}_{timestamp}.png")
        RND.write_image(img_filename, RND.render_for_saving(current_raw_data, threshold=adc_threshold))

        adc_filename = os.path.join(STATIC_FOLDER, f"snapshot_ADC_Static_{subject_tag}_{timestamp}.csv")
        np.savetxt(adc_filename, current_raw_data, fmt="%d", delimiter=",")

        voltage_matrix = (current_raw_data.astype(float) / 1023.0) * 5.0
        voltage_filename = os.path.join(STATIC_FOLDER, f"snapshot_Voltage_Static_{subject_tag}_{timestamp}.csv")
        np.savetxt(voltage_filename, voltage_matrix, fmt="%.3f", delimiter=",")

        if on_matrix is not None:
            try:
                on_matrix(np.array(current_raw_data, dtype=float))
            except Exception as e:
                status(f"Could not hand over the captured matrix: {e}")

        # -----------------------------------------------------------
        # SAFETY CHECK: if no real frame was ever received (e.g. the
        # serial-reading code in read_matrix() is commented out, as it
        # currently is here, or the hardware isn't connected), the
        # saved snapshot is an all-zero placeholder. Say so explicitly
        # instead of silently saving a blank file - and don't bother
        # running the pressure analysis below on it either, since an
        # all-zero heatmap either throws "No valid heatmap pressure
        # pixels detected" or produces a meaningless result.
        # -----------------------------------------------------------
        if not ever_saw_real_frame["value"]:
            status(
                "Snapshot saved, but no real sensor data was ever received "
                "- this is an all-zero placeholder. Skipping pressure "
                "analysis. Check that the serial connection is active and "
                f"actually sending data (saved to {img_filename})."
            )

            if on_complete:
                on_complete(img_filename,STATIC_FOLDER)

            return

        status(f"Snapshot captured and saved for {subject_name} -> {img_filename}")

        # img_filename is already the clean, board-only heatmap (no
        # colorbar/title/text), so it doubles as the analysis input
        # directly - no need to render a second copy for that anymore.
        clean_heatmap_path = img_filename

        # =============================================================
        # RUN PRESSURE ANALYSIS ON THIS SNAPSHOT
        # =============================================================
        #
        # Wrapped in try/except so a problem in the analysis step
        # (e.g. a still-uncalibrated MAT_WIDTH_CM/MAT_HEIGHT_CM, or an
        # image that genuinely has no valid pressure pixels) can't take
        # down the GUI or hide the fact that the snapshot itself was
        # already safely saved above.
        # =============================================================

        if not run_analysis:
            if on_complete:
                on_complete(img_filename, STATIC_FOLDER)
            return

        try:
            analysis_result = snapshot_analysis_module.analyze_static_snapshot(
                image_path=clean_heatmap_path,
                base_name=fr"Static_{subject_tag}_{timestamp}",
                weight_kg=subject_weight,
                output_folder=STATIC_FOLDER,
                subject_name=subject_name,
            )

            avg_txt, max_txt = _shown_pressures(analysis_result)
            status(
                f"Pressure analysis done for {subject_name}: "
                f"avg {avg_txt}, max {max_txt} "
                f"-> {analysis_result['excel_path']}"
            )

        except Exception as e:
            status(f"Pressure analysis failed for this snapshot: {e}")

        if on_complete:
            on_complete(img_filename,STATIC_FOLDER)

    # ================================================================
    # STOP -> DISCARD: the operator ended the test early, before ever
    # capturing a snapshot, and chose NOT to save it. Unlike capture(),
    # this writes nothing - it just stops the live preview and cleans
    # up the one thing already on disk (session_info.csv, written
    # immediately when the test started), so a discarded Static test
    # leaves nothing behind.
    # ================================================================
    def discard():
        if finished_flag["done"]:
            return
        finished_flag["done"] = True

        stop_capture_now()

        if session_info_path:
            try:
                os.remove(session_info_path)
            except OSError:
                pass

        status(f"Static test stopped for {subject_name} - no snapshot was saved.")

        if on_abort:
            on_abort()
        elif on_complete:
            on_complete()

    def on_key_press(event):
        if event.key in ["s", "S", " "]:
            capture()

    fig.canvas.mpl_connect("key_press_event", on_key_press)

    def abort_hardware_error():
        """Abort immediately after a physical serial disconnect. Never save partial data."""
        if finished_flag["done"]:
            return
        finished_flag["done"] = True
        stop_capture_now()

        # session_info is created at test start; remove it so an aborted
        # test leaves no session behind. Spot Marching's outer session
        # cleanup is handled by the UI callback.
        if session_info_path:
            try:
                os.remove(session_info_path)
            except OSError:
                pass
        try:
            if os.path.isdir(STATIC_FOLDER) and not os.listdir(STATIC_FOLDER):
                os.rmdir(STATIC_FOLDER)
        except OSError:
            pass

        reason = hardware_error["message"] or (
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

    # ================================================================
    # LIVE PREVIEW LOOP: same display math as posturography_module.py
    # (noise floor, Gaussian smoothing, dynamic contrast scaling), but
    # no CSV logging and no video writing per-frame, since Static only
    # records at the moment of capture().
    # ================================================================
    def update(frame):
        nonlocal current_raw_data

        data = read_matrix()

        if hardware_error["message"]:
            abort_hardware_error()
            return []

        if data is not None and data.shape == (16, 16):
            current_raw_data = data.copy()
            ever_saw_real_frame["value"] = True

        # ADC threshold, noise floor, gaussian, dynamic contrast: core/render.py (the
        # same steps as before, with the v29 ADC threshold first), so the preview shows
        # exactly what the snapshot will contain
        smoothed_data = RND.smoothed_matrix(current_raw_data, adc_threshold)
        im.set_clim(vmin=0, vmax=RND.display_vmax(smoothed_data))

        im.set_data(smoothed_data)

        return [im, status_text]

    # ================================================================
    # EMBED through capture_host so the same module works in the Qt GUI
    # and the legacy Tk GUI. The Qt application must never load TkAgg.
    # the Capture Snapshot button that drives the whole static test.
    # ================================================================
    # Pack the button FIRST, pinned to the bottom of parent_frame, so it
    # always reserves its own slice of the frame's cavity. If the canvas
    # (packed next, with fill="both", expand=True) were packed first
    # instead, it would greedily claim the entire cavity in a
    # bounded-height frame (like the Live View pane in the new left/right
    # GUI layout) and leave zero room for the button - which is exactly
    # why the button wasn't visible before this fix.
    host = as_host(parent_frame)
    capture_button = host.add_capture_button("Capture", capture)
    canvas = host.embed_figure(fig)
    try:
        host.focus_canvas()
    except Exception:
        pass

    ani = FuncAnimation(fig, update, interval=30, blit=False)
    canvas.draw()

    return {
        "figure": fig,
        "canvas": canvas,
        "stop": capture,           # kept for backwards compatibility
        "stop_and_save": capture,
        "stop_and_discard": discard,
        "stop_capture_now": stop_capture_now,
    }
