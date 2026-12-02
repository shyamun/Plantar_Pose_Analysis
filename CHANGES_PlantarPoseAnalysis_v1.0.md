# Plantar Pose Analysis 1.0

Plantar Analysis Framework **v38.11** + the OpenPose part of **Gait Pose Studio**, merged into one app.
The pressure-mat side (tests, files, processing, reports, Data Retrieval, Data Processing) works exactly as
in v38.11; everything below is added.

## A separate app

| | Plantar Analysis (old) | Plantar Pose Analysis (new) |
|---|---|---|
| Desktop / Start-menu shortcut | `Plantar Analysis.lnk` | `Plantar Pose Analysis.lnk` |
| Launcher | `PlantarAnalysis.pyw` | `PlantarPoseAnalysis.pyw` |
| Taskbar identity (AppUserModelID) | old | `NITK.PlantarPoseAnalysis.1` |
| Log / cache folder (`%LOCALAPPDATA%`) | `PlantarAnalysis` | `PlantarPoseAnalysis` |
| Settings | its own `settings.json` | its own `settings.json` (started from yours: COM port, data folder) |

Running `Create Desktop Shortcut.bat` of the new app adds the new shortcut and leaves the old one alone.
Both apps can use the same data folder: the new one adds a `Camera` folder to a session, which the old one
ignores (its session scan and its processing look only at the files they know).

## 1. Live View from the start (Data Collection)

* The Live View card is live as soon as the app opens: the pressure mat on the left (the same jet heatmap a
  test shows, with a *LIVE – not recording* / *DEMO MAT – not recording* label), the front and side cameras
  on the right. A missing device shows **"Pressure mat not connected"** / **"Camera not connected"** with the
  reason; the mat is tried again every 2 s and reconnects by itself.
* The 3-2-1 countdown is drawn over the live mat. The result / error pages have a **Live view** button back.
* **Settings → General → Live view**: *Mat live data* and *Camera live data* (both on by default). Off = as
  before: nothing in that panel until a test starts.
* `core/mat_hub.py` keeps **one** connection to the mat for the whole app. The preview reads it while no test
  runs; a test gets a `MatTap` on the same open connection (same methods as `MatLink`, so `static_module`,
  `posturography_module` and the Dynamic reader only changed `MatLink(...).start()` to `open_link(...)`).
  A test therefore starts without reopening the port (no 2 s Arduino reset). With *Mat live data* off it opens
  and closes the port per test, exactly as v38.11.
* **Consequence:** while *Mat live data* is on, this app holds the COM port. Close it (or switch the toggle off)
  before uploading to the Arduino, opening the Serial Monitor or starting the old app on the same port.

## 2. Cameras (`core/camera.py`)

* Sources: `webcam:N` (a PC camera; on Windows DirectShow first, MJPG at the chosen size), `url:…` (a network
  stream – the Raspberry Pi cameras later), `demo:front|side` (a moving test pattern), `none`.
  Default: **PC webcam 0 for both views** – the same camera is opened once, recorded once and analysed once;
  its clips count as front *and* side.
* **Settings → Cameras & Pose**: use cameras on/off, front / side source (a list, or type an address),
  resolution 640×480 / 1280×720 / 1920×1080, frame rate, analyse-after-test, speed.
* What a test records (in a temporary folder first; moved into the session when the test is saved, deleted
  when it is discarded, stopped or fails – leftovers of a crash are removed at the next start):

  | Test | Pictures | Clips |
  |---|---|---|
  | Static | `Static` at the instant the mat frame is captured | – |
  | Postural | – | `EyesOpen`, `EyesClosed` (not the preview, not the pause) |
  | Spot Marching | `Baseline` at the baseline capture | `Marching`; its Postural test: `Postural/Camera/EyesOpen`, `EyesClosed` |
  | Dynamic | `StaticStance` | `Walk` (from the first frame of the walk to the end) |

* **Timing:** clip time 0 is the `perf_counter` time the mat phase started (the same clock the mat frames
  use). Clips are written at a constant frame rate on that clock; every video frame holds the camera picture
  nearest to its time. A picture that came late is repeated, never stretched, and `<clip>_frames.csv` lists
  for every frame its time, the camera picture it holds and that picture's time. Frames more than 0.25 s away
  from their picture get no skeleton.
* Files: `<session>/Camera/front_side_<Clip>.mp4` (+ `_frames.csv`), `front_side_<Picture>.jpg`,
  `camera_meta.json`. With two cameras: `front_*` and `side_*`. mp4v; falls back to MJPG `.avi`.
* A REC mark shows on a camera panel while it records; the saved-test panel lists the camera files.

## 3. Pose analysis (`pose/`, from Gait Pose Studio)

* `pose/engine.py` (OpenCV DNN, OpenPose BODY_25, CPU by default), `analysis.py` (angles, gap filling,
  smoothing, quality, CSV / Excel export), `media.py` (drawing, video export) come from Gait Pose Studio;
  new: `tracker.py`, `clips.py`, `models.py`.
* **Faster:** the person is found with one whole-picture pass, then only a box around them goes through the
  network (`PoseTracker`). The box stays put while the person is clear of its edges and moves in whole network
  blocks at a constant scale, so standing still gives the same angles every frame (a box that follows every
  frame added 1–2° of jitter). A whole-picture check runs about every 4 s of video and whenever the person is
  lost. Presets: **Fast** (box 224 px, 10 frames analysed per second of video), **Balanced** (288 px, 15/s,
  default), **Most accurate** (368 px, every frame). Frames in between get interpolated joints; a picture the
  camera repeated is not analysed twice.
* Measured on this 2-core test machine (no GPU), real BODY_25, a 3.3 s / 15 fps walking clip:
  whole picture every frame (Gait Pose Studio's way) 60 s · Most accurate 35 s · Balanced 25 s · Fast 15 s;
  median difference of the knee angles to the whole-picture result 1.3–2.3° (Fast: up to 4°), trunk lean 0.7°.
  A 30 fps webcam clip gains about twice as much from Balanced / Fast (half / a third of the frames).
  A modern 4–8-core PC is several times faster than this machine.
* `ui/pose_manager.py`: one clip at a time in a background thread; the network is loaded when first needed;
  **the analysis waits while a test is being recorded**; results are files, so closing the app loses only the
  clip being analysed (it can be analysed again). Status-bar chip: *Pose · Walk · 45 % · 2 waiting*.
* With *Analyse the clips right after a test* on (default) a saved test's clips are queued at once.
* **Pose Analysis page** (`Ctrl+4`): patient → session → clip (dot = analysed / not / waiting / running /
  failed), the picture with the skeleton, play / seek (`Space`, `←` `→`, `Shift` = 1 s), the five angles of the
  frame with the clip's range, the angle curves (click = jump), the quality line, *Analyse / Analyse again /
  Cancel / Export skeleton video / Open folder / Session / Delete analysis*, *Analyse all*, *Open file…* (any
  video or picture, results in a `Pose` folder next to it).
* Data Retrieval: a **Pose** button in the session header when the session has camera clips; the saved-test
  panel and the Dynamic results have a **Pose Analysis** button.
* The OpenPose model (`models/body_25/pose_iter_584000.caffemodel`, 105 MB) is in the zip. If it is ever
  missing: `Create Desktop Shortcut.bat` fetches it (copy from a Gait Pose Studio folder on this PC, else
  download, resumable), or *Pose Analysis → Get the model*.

## 4. Inconsistencies found and what was done

* **Gait Pose Studio jitter of 0.0° at low frame rates.** `compute_series` smooths with a window of
  `round(0.12 × fps)` frames, which is 1 (no smoothing) below about 12.5 fps; the jitter is defined as
  RMS(raw − smoothed), so it came out as exactly 0.0° – "perfectly steady" when it was simply not measured.
  Now it is reported as *not measured* (blank) in that case; nothing else in the formula changed.
* **Spot Marching phase name.** The marching is recorded in the `EYES_OPEN` phase of the posturography run;
  its camera clip is named `Marching`, not `EyesOpen`, so the file says what it shows.
* **One webcam for both views.** Angles are 2-D: knee / ankle angles are right only when the camera looks
  from the side, trunk lean (sideways) only when it looks from the front. The page says so under the picture;
  with two cameras each clip is labelled with its own view.

## 5. Settings added (`app_settings.DEFAULTS`)

`live_mat_idle`, `live_camera_idle` (True), `camera_enabled` (True), `camera_front_source`,
`camera_side_source` (`webcam:0`), `camera_resolution` (`1280x720`), `camera_fps` (30), `pose_after_test`
(True), `pose_speed` (`balanced`). Changes to the mat / cameras made while a test runs are applied when it ends.

## 6. Files

New: `app_info.py`, `core/mat_hub.py`, `core/camera.py`, `pose/` (engine, tracker, analysis, media, clips,
models), `ui/live_panels.py`, `ui/pose_manager.py`, `ui/pose_page.py`, `models/body_25/`,
`tests/test_pose_merge.py`, `PlantarPoseAnalysis.pyw` / `.spec` (renamed).
Changed: `main.py`, `app_settings.py`, `core/mat_link.py` (listeners), `core/pressure.py` (cache folder),
`static_module.py`, `posturography_module.py` (`open_link`, `phase_info`), `ui/collection_page.py`,
`ui/dynamic_collection.py`, `ui/main_window.py`, `ui/settings_dialog.py`, `ui/retrieval_page.py`,
`ui/theme.py`, `create_desktop_shortcut.py`, `Create Desktop Shortcut.bat`, `build_exe.py`, `Build EXE.bat`,
`requirements.txt` (opencv-python ≥ 4.8), `README.md`.

## 7. Tested here / not tested here

Tested (Linux, offscreen Qt): the 137 tests of v38.11 + 12 new ones (149 pass) – mat hub with a fake serial
link (off mode, shared hand-over, unplug → *not connected* → reconnect, demo), cameras with the test pattern
and with replayed real footage, all four tests recording into `<session>/Camera`, discard, the real BODY_25
model on CPU, the Pose Analysis page, Settings.

**Not tested here** (no such hardware in the test machine): a real webcam on Windows, a Raspberry Pi stream,
the real mat through the shared connection, creating the Windows shortcut, timing on your PC. First things to
check on the lab PC: the webcam opens at 1280×720 / 30 fps (Settings → Cameras & Pose can lower it), the mat
preview reconnects after unplugging, and a short Postural test gives two clips of the right length.
