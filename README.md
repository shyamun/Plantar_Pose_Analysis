# Plantar Pose Analysis 1.3

One desktop app for the 16 × 16 velostat pressure mat, the cameras and the cloud - four parts working together:

| Part | What it does | Where |
|---|---|---|
| **Plantar pipeline** (Plantar Analysis Framework) | Static, Postural, Spot Marching and Dynamic tests, local saving per patient, Data Retrieval, Data Processing, PDF reports | Data Collection / Retrieval / Processing |
| **OpenPose** (BODY_25, from Gait Pose Studio) | front / side camera recorded with every test, skeleton, joint angles, posture, sway, marching steps, walking events | Pose Analysis (`Ctrl+4`), Settings → Cameras & Pose |
| **Predictor** (from v38.17; 1.3: built-in arthritis model) | Spot Marching session → its report numbers → Healthy / Arthritis (default, built in) or Healthy / Patient; train and manage models | **Predict** beside *Open folder*, Settings → Predictor |
| **Google Drive** (new in 1.1) | every finished test uploaded to the user's own Google Drive, same folders as on the PC | Settings → Cloud Storage, status bar |

It is a **separate app**: its own folder, its own Desktop shortcut (**Plantar Pose Analysis**), its own
settings and taskbar icon. The older **Plantar Analysis** app and its shortcut are not touched and can stay
installed next to it (both can use the same data folder).

**New in 1.3** (details, the model check, file list and test report: `CHANGES_PlantarPoseAnalysis_v1.3.md`)

* **Built-in arthritis model, the Predict default** - the colleague's logistic regression
  (`arthritis_predictor_cleaned.joblib`: age, BMI and 36 numbers of the Spot Marching report → Healthy /
  Arthritis, cut-off 42.7 %) is written into the app (`core/arthritis_model.py`, identical to the file to
  1e-12). **Predict** uses it without any model being trained or saved and shows e.g.
  `Arthritis · P(arthritis) 45.8 %`. Settings → Predictor → *Set as default for Predict* chooses another model.
  Its accuracy could not be checked here (no validation data came with it) and it weighs age and BMI most -
  read section 1 of the CHANGES file before relying on it.
* **Pressures in N/m²** - average and maximum pressures everywhere (views, hover, reports) in N/m² (= Pa,
  1 kPa = 1000 N/m²), the new default; kPa and g/cm² stay in Settings → General. Stored files are unchanged.
* `tools/report_parameter_extraction.py` - the colleague's report extraction script, reading N/m² reports
  correctly too.

**From 1.2** (details, every parameter, file list and test report: `CHANGES_PlantarPoseAnalysis_v1.2.md`)

* **More pose parameters**, each from the view it belongs to - front camera: ankle turn (**0 = straight,
  + outward, − inward**), trunk lean sideways, pelvis / shoulder / head tilt, sideways sway, knee alignment;
  side camera: ankle up / down (0 = right angle, + toes up), forward trunk lean, head forward, plumb line, thigh
  (hip) angle, front-back sway, walking heel strike / toe off → stance, swing, stride, cadence; Spot Marching:
  steps, cadence, knee lift, symmetry; Postural: eyes closed / eyes open sway ratio. Knee angle as before.
* **Everything in CSV** - `pose/<clip>_angles.csv` (every parameter, every frame), `pose/<clip>_summary.csv`
  (every summary value), `pose/pose_summary.csv` (all clips of the folder + the eyes closed / open ratio).
* **Show / hide** - *Settings → Cameras & Pose → Shown in Pose Analysis* or the **Parameters** button choose
  the tiles and curves (the CSV files always have all).
* **Front and side side by side** on one time line, the values of each view under its video, taller curve
  rows (drag the bar under them, or **Enlarge** for a window with zoom).
* **One camera → two files**: `front_<test>.mp4` and `side_<test>.mp4` (identical copies, OpenPose runs once),
  skeleton videos `front_skeleton_<test>.mp4` / `side_skeleton_<test>.mp4` - written by themselves after the
  analysis (*Save the skeleton videos after each analysis*, on by default) or with *Export skeleton video*.
  All of them go to Google Drive with the session.

**From 1.1** (details, file list and test report: `CHANGES_PlantarPoseAnalysis_v1.1.md`)

* **Predictor** - the complete Spot Marching Predictor of v38.17: *Predict* in the session header (Data
  Retrieval and Data Processing), Settings → Predictor (datasets, models, *Predict all sessions*),
  `tools/spot_marching_pipeline.py`, `Predictor_Reference_Data/`. Unchanged: features, preprocessing, models.
  See `PREDICTOR_SETUP.md`.
* **Google Drive, direct** - each user connects his / her own Google account in the browser (OAuth 2.0); no
  Google Drive for Desktop, no JSON file per user. The developer adds the app's OAuth client once
  (`config/google_oauth_client.json`). Uploads run in the background and never touch the local test.
  See `GOOGLE_DRIVE_SETUP.md` (part A developer, part B users).

**From 1.0** (details: `CHANGES_PlantarPoseAnalysis_v1.0.md`)

* **Live View from the moment the app opens** - the pressure heatmap on the left, the front and side camera
  on the right. A panel whose device is missing says **"not connected"** (the mat reconnects by itself).
  *Settings → General → Live view* has two switches: **Mat live data** and **Camera live data**. Off = as
  before: the panel shows something only while a test runs.
* **Cameras** - for now the PC webcam serves as both front and side camera (it is opened, recorded and
  analysed once). When the Raspberry Pi cameras are ready, type their stream address in
  *Settings → Cameras & Pose* (`http://…/stream.mjpg` or `rtsp://…`).
* **Recording with every test** - Static: a picture at the capture. Postural: one clip per phase (eyes
  open, eyes closed - not the preview or the pause). Spot Marching: a picture of the baseline, a clip of
  the marching, and the clips of its Postural test. Dynamic: a picture of the static stance and a clip of
  the walk. Clips start on the same clock as the mat recording. They go to `<session>/Camera`; a discarded
  test leaves nothing behind.
* **Pose Analysis page** (`Ctrl+4`) - every clip with its skeleton, play / seek, the five angles of the
  frame shown, angle curves over the clip (click to jump), detection quality, Excel / CSV tables and an
  exported skeleton video. Clips are analysed **in the background right after a test** (switchable), one
  at a time, and the analysis **waits while a test is being recorded**.
* **Fast OpenPose** - the person is found once, then only a box around them goes through the network
  (several times fewer pixels, the same angles), at 10 / 15 / all frames per second of video
  (*Fast / Balanced / Most accurate*); frames in between get interpolated joints.

---

## 1. Put it on your Desktop (one time)

1. Open `create_desktop_shortcut.py` in VS Code and press **Run**
   (that way it uses the same Python as your project) - or double-click
   **`Create Desktop Shortcut.bat`**.
2. It installs any missing packages from `requirements.txt`, prepares the
   colour lookup tables, fetches the **OpenPose model** (`models/body_25/pose_iter_584000.caffemodel`,
   105 MB, once - copied from a Gait Pose Studio folder on this PC when there is one, otherwise
   downloaded) and creates **Plantar Pose Analysis** on your Desktop and in the Start menu.
   The **Plantar Analysis** shortcut of the older app stays as it is.
3. Double-click the icon. A splash screen shows while the libraries load,
   then the window opens (maximised the first time, afterwards where you
   left it).

The shortcut runs the code in this folder with `pythonw.exe` (no console
window), so changes you make in VS Code are used the next time you open
the app. Run the script again if you move the folder or install a new Python.

*Pin to taskbar:* right-click the Desktop icon → *Show more options* →
*Pin to taskbar*.

### Optional: a stand-alone .exe (for a PC without Python)

Double-click **`Build EXE.bat`** (or `python build_exe.py`). After 2–5 minutes
you get `dist\PlantarPoseAnalysis\PlantarPoseAnalysis.exe` and the Desktop shortcut
points to it. Copy the **whole** `dist\PlantarPoseAnalysis` folder (≈ 400–500 MB with the
OpenPose model) to the other PC. Your `settings.json` and the `models` folder are copied next to the .exe.
Rebuild after you change the code.

Build it from a clean environment, or packages from your other projects
(PyTorch, TensorFlow …) can end up in the folder and make it several GB:
run `py -3 -m venv .venv` once in this folder, then `Build EXE.bat` uses
`.venv` automatically (the .spec also leaves those libraries out).

### Still works from VS Code

```
python main.py
```

---

## 2. Using the app

**Data Collection** (`Ctrl+1`)
1. Enter name, weight (`61.5` or `61,5`) and height (age, gender and shoe size are
   optional), pick **Static**, **Postural**, **Spot Marching** or **Dynamic** (see *v37 – Dynamic* below)
   and press **Start**.
2. A 3-second countdown, then the live heatmap.
   - *Static:* press **Capture** (or `Space` / `S`). The snapshot image and its raw matrix are saved.
   - *Postural:* eyes open → pause → eyes closed run automatically (phase
     bar + remaining time). `S` saves a manual snapshot. The raw recording is saved and the
     videos are written in the background.
3. **Stop** asks whether to keep or discard a running test.
4. v38: **nothing is processed while collecting** – the **Saved** panel lists what was saved, and
   **Open in Data Processing** takes you to the session (see *v38 – Data Processing* below).
   v38.2: Settings → General → **Process each test right after it is saved** processes every test straight away
   (its processed data is kept) and opens it in Data Processing.

**Data Processing** (`Ctrl+3`) - the same session list. **Process** makes a session's frames,
COP / MAX pictures and analysis, then shows it exactly like Data Retrieval; **Delete processed data**
removes them again (never the raw recording, videos or static images). Settings → Data Processing →
*Save processed data permanently* decides whether processed data stays (on) or is deleted when you
select another session there / close the app (off, the default). The same tab can process or delete
**all** sessions or **multiple** ones (pick subjects / sessions in a list, *Select all*); a batch keeps its
processed data and runs in the background (status bar: progress, click to cancel).
v38.10: **Delete 1st 5 seconds** (same tab) cuts the first 5 s of the eyes-open Postural video of every session whose
processed data is deleted – once per video (a `video_EyesOpen_first_5s_removed.csv` mark is saved next to it), with a
progress bar and the stats at the end (`CHANGES_v38_10.md`).

**Data Retrieval** (`Ctrl+2`, `F5` refreshes) - pick subject → Static /
Postural → session (newest first, with search). A dot shows whether a session is processed; one
that isn't says *Not processed yet* with a button to open it in Data Processing.
- *Static:* heatmap, maximum pressure, COP + combined CG, Static Info and
  the left/right load split. Hover an image to read the pressure there.
- *Postural:*
  - **CG Variation** – eyes open vs closed sway plots (convex hull / lines /
    points, **Advanced View** with A-P and M-L time series), scroll-zoom,
    drag-pan, **Lock Zoom**, and a strip with the sway metrics.
  - **Videos** – both phases side by side, **Play both / Pause both /
    Restart both**, each with its own seek bar.
  - **Mid-Frame Overview** – frame slider, Frame / COP / MAX of both eyes,
    Static Info of the selected frame, hover read-out.
  - **Pressure** – max / average pressure per frame, eyes open vs closed
    (computed in parallel in the background, then cached), hover read-out.

**Print report** (`Ctrl+P` or the printer button) - choose the sections,
the PDF is built in the background and opens when it's ready. Charts use
what you see on screen (toggles, zoom, unit, Advanced View).

**Settings** (`Ctrl+,`) - theme (5), accent colour, white or themed graphs,
pressure unit (N/m² – the 1.3 default – / kPa / g/cm²), serial port (**Scan** lists connected ports),
data folder, reports folder, report options.

---

## 3. Where things are saved

| What | Where |
|---|---|
| Sessions (unchanged layout) | the data folder from Settings |
| v38: processed data (frames, COP / MAX, CG, Static Info, Spot Marching analysis) | inside each session folder, made by Data Processing; `processing_state.json` says whether it is temporary |
| PDF reports | reports folder from Settings (default: `PDF_Reports` next to the data folder) → `<subject>\Static Report` / `Postural Report` |
| Settings | `settings.json` + `report_settings.json` in this folder (or `%APPDATA%\PlantarAnalysis` if the folder is read-only) |
| Log file (errors, pipeline output) | `%LOCALAPPDATA%\PlantarAnalysis\logs\app.log` |
| Colour lookup tables (built once, ~5 s) | `%LOCALAPPDATA%\PlantarAnalysis\cache` |

Settings → Saved images → **Remove background**: heatmap images saved from then on
(snapshots, frames, videos, COP / MAX images, Spot Marching frames, report pictures)
get a white background instead of the dark-blue no-contact colour. Only pixels that every
calculation already treats as no contact turn white, and the decoder reads white as no
contact, so no number changes (`CHANGES_v28.md`).

Settings → Pressure mat → **ADC threshold** (default 30, 0 = off): raw sensor values below
it are set to 0 right after collection, before the heatmap is drawn, so contact area, force,
average / maximum pressure, COP, CG and the Spot Marching angles only use cells at or above
it. Each session stores the value it was recorded with (`session_info_*.csv`,
`recording_meta.json`); the raw ADC / voltage / continuous CSV files keep the values as
received (`CHANGES_v29.md`).

Saved PNG / CSV / video files are written exactly as before; the app's
theme never affects them.

---

## 4. Why it no longer freezes

Everything slow runs off the GUI thread and reports back when done:
snapshot saving + analysis, postural processing, opening a session,
pressure curves (several frames at a time, numpy/OpenCV release the GIL),
PDF building. The live heatmap is painted by a light Qt renderer instead of
a full matplotlib redraw per frame. The colour → pressure table is cached
on disk after the first build instead of being rebuilt every start.

---

## 5. Project layout

| File | Role |
|---|---|
| `main.py` | entry point: splash screen, dependency check, logging |
| `PlantarAnalysis.pyw` | window-less launcher used by the Desktop shortcut |
| `app_settings.py` | loads / saves settings, resolves the data and reports folders |
| `ui/` | the PySide6 interface (main window, pages, dialogs, widgets, themes, icons, plotting, live view, video player, background workers) |
| `core/pressure.py` | heatmap colour → pressure decoding, per-frame statistics (single source for GUI, curves and PDF) |
| `core/render.py` | the ONE 16 × 16 → heatmap renderer (recorded frames and the Spot Marching baseline) |
| `core/spot_geometry.py` | Spot Marching geometry: Point 1 / Point 2, angle, inner borders, distances, overlays |
| `spot_marching_module.py` | Spot Marching analysis (areas, angles, distances, stance / swing) → `spot_marching_analysis.json` |
| `standing_balance_report.py` | the Standing and Balance Analysis Report (clinic template) |
| `core/sessions.py` | finding sessions and their files, CSV / Excel readers |
| `core/sway.py` | sway metrics (NEW) |
| `core/charts.py` | chart drawing shared by the app and the PDF |
| `pdf_report_generator.py` | PDF reports (reportlab) |
| `capture_host.py` | lets the capture modules embed their live figure in Qt (or Tk) |
| `static_module.py`, `posturography_module.py` | live capture from the mat (your code; changed only where the live figure is embedded, and the static snapshot is saved + analysed on a background thread – same files, PNG byte-identical) |
| `static_result_module.py`, `snapshot_analysis_module.py`, `video_to_cop.py`, `cop_pipeline_2.py` | analysis pipeline (unchanged) |
| `create_desktop_shortcut.py`, `build_exe.py`, `PlantarAnalysis.spec` | Desktop shortcut / .exe build |
| `assets/` | app icon, Inter font (SIL Open Font License) |
| `legacy_tk_gui/` | the previous ttkbootstrap GUI, kept as a fallback: `python legacy_tk_gui/main.py` (needs `pip install ttkbootstrap`) |

---

## 6. Methods and known inconsistencies

**Pressure from heatmap colour.** Each pixel's level (0–255) is recovered by
inverting the exact jet colormap the image was drawn with (OpenCV JET for
postural frames, matplotlib jet for static snapshots). Level ≥ 10 counts as
contact. Body weight × 9.81 N is distributed over the footprint in
proportion to level/255 on a 28 × 28 cm mat. These are therefore *relative*
pressures scaled to body weight, not calibrated sensor pressures.

**NEW metrics** (added in this version; the old app did not compute them,
nothing existing was changed, and their definitions are printed in the
report's *Notes & methods*): sway area (convex hull), 95 % confidence
ellipse area (π·5.991·√det Σ), path length, mean velocity (uses the video
frame rate), RMS / range / mean offset in A-P and M-L, Romberg quotients
(EC/EO), and the left/right load split (image left half / right half).

**Changed:** the old PDF generator counted level ≥ 6 as contact while the app
used ≥ 10, so PDF contact area / average pressure could differ from the
screen. Both now use the same code (≥ 10).

**Not changed – worth checking:**
- CG deviation CSVs (`cop_pipeline_2.py`) convert pixels to mm with a
  300 mm frame width, while the pressure decoding uses a 28 cm mat.
- The COP / MAX pipeline finds contact with an HSV hue rule; Data
  Retrieval and the reports use the exact jet inversion above.

---

## 7. Troubleshooting

- **Nothing happens when I double-click** → look at the end of
  `%LOCALAPPDATA%\PlantarAnalysis\logs\app.log`. If Python was moved or
  reinstalled, run `create_desktop_shortcut.py` again.
- **"Some Python packages are missing"** → run `create_desktop_shortcut.py`
  (or `python -m pip install -r requirements.txt`).
- **`Create Desktop Shortcut.bat` waits at "Step 3/3"** → fixed in v38.1: step 3 no longer
  uses PowerShell first and never waits more than about a minute. If Windows or the antivirus
  blocks it, the window says so and prints the line to paste into *Desktop → New → Shortcut*;
  the app itself works either way (`python main.py`).
- **Mat not found** → Settings → Serial port → **Scan**, pick the Arduino's
  COM port. Close the Arduino IDE's Serial Monitor: it blocks the port.
- **Mat is slow (about 7 frames per second)** → the Arduino still has the old text sketch; upload
  `Plantar_data_collection_binary.ino` (v38.11).
- **Antivirus complains about the .exe** → that's common for PyInstaller
  builds; add an exception or use the Desktop shortcut instead.


## Spot Marching (v26)

Baseline capture → 3 s → 15 s eyes open → 2 s → 15 s eyes closed → *"Continue with the
Postural test?"* (asked immediately) → optional Postural test → everything is processed at
the end. Baseline, marching and Postural data all live in **one** folder:
`<subject>/Spot_Marching_Analysis/<timestamp>/` (Postural in its `Postural/` subfolder).

Data Retrieval shows two main tabs, **Spot Marching** (Static · Angle Data · Area Plot ·
Mid-Frame Overview) and **Postural**. *Print report* creates the clinic's
**Standing and Balance Analysis Report**. Definitions, folder layout and known limits:
`SPOT_MARCHING_IMPLEMENTATION.md`; what changed from v25: `CHANGES_v26.md`.

## v28

All three tests print the clinic template report, plots drag smoothly, CG Variation opens
fitted to the data, lines are the default in every plot, the Static Info images read out
pressure on hover, and Settings has *Remove background*. Details: `CHANGES_v28.md`.

## v29

Spot Marching angle: Point 1 / Point 2 are the centres of the forefoot and hindfoot contours
(contour at half of each zone's peak pressure; with two contours in a zone the first one from
the bottom is used). Settings has an **ADC threshold** applied before every calculation.
Details and checks: `CHANGES_v29.md`.

## v30

Static snapshots: the background outside the sensor cells at or above the ADC threshold is
removed (white) before anything is calculated, so the static contact area is exactly those
cells. Every hover read-out in Data Retrieval also shows the raw ADC value of the cell under
the pointer. Details, and a note on the HSV contact rule: `CHANGES_v30.md`.

## Demo Mat

Settings → Pressure mat → **Use Demo Mat** replaces the physical port with a virtual 16 × 16
mat that feeds the normal acquisition pipeline (not a fake COM port):

- **Static / baseline / Postural:** both feet planted in a slight V (toe-out), small sway,
  a bit more with eyes closed.
- **Spot Marching:** LEFT lifts → RIGHT lifts → LEFT …, with heel-off / toe-off,
  no contact in swing and short double-support phases. Each foot keeps a clear V angle
  (about ±15°) that varies a few degrees per step.

The data are synthetic - for testing the software only.

### Background processing (v31)

Static analysis and standalone Postural analysis can finish in the background after recording ends. The subject controls are released so another test can be configured and started. Results continue to be written to the original test's session folder, and a completed older job does not replace the live view of a newer test. The combined Spot Marching/Postural workflow remains locked during final combined processing for session safety. See `CHANGES_v31_background_processing.md`.


## v34 additions

Settings now has General, Static & Postural, Spot Matching, Dynamic, and Defaults tabs. Dynamic capture supports a configurable 45 × 180 cm virtual mat (1 px/cm by default) or real 16 × 16 hardware serial packets when Demo Mat is disabled. Synthetic gait parameters are randomized for demonstration only; they are not calibrated clinical measurements. Dynamic sessions save raw/processed arrays, per-frame metrics, metadata, a frame overview and COP trajectory, and can be inspected in Data Retrieval. See `CHANGES_v34_full_requested_edits.md` for details and limitations.

## v37 – Dynamic

Dynamic now starts with a **static stance** (stand still, **Capture** with the button, `S` or `Space`), then a
countdown, then the walk. With the Demo Mat every test picks a foot angle for each foot, an arch type, a stride for
each foot, a step width, a speed and a foot length at random from the lists in **Settings → Dynamic → Demo Mat
walker** (always 4 footprints). **Data Retrieval → Dynamic** has the tabs Static, Angle & Foot Distance, Video,
Area (L / R), Pressure (L / R), Mid-Frame Overview and Info (measured values next to the demo picks).
Distances are measured between **heel points** (heel-end 30 % of each footprint). Details, method changes and
verification: `CHANGES_v37_dynamic.md`.

## v38 – Data Processing

A Spot Marching session with its Postural test used to take 200–400 MB because every recorded
matrix was saved as four pictures while collecting. Now a test saves only what can't be made again –
the raw recording of every matrix, the video and the static image (a few MB) – and the pictures and
analysis are made on request on the new **Data Processing** page, from the raw recording, identical to
what v37 made at collection time. Settings → **Data Processing**: keep processed data permanently or
only while you look at it, see the storage of the data folder, and process or delete the processed
data of all sessions or of the ones you pick (v38.1). Details and verification:
`CHANGES_v38_processing.md`.

## v38.2 – Process after a test, one progress bar

Settings → General → **Process each test right after it is saved** (off by default): a Static, Postural or Spot
Marching test is processed as soon as it is saved and opens in Data Processing; its processed data is kept. Processing
a session now shows **one** progress bar from start to end (*Step 3 of 6 · 41 %* – Static 2 steps, Postural 6, Spot
Marching 11–14), and Settings → Data Processing shows batches and deletes as *Processing session 3 of 12* /
*Deleting processed data – session 3 of 12* with one bar. Details: `CHANGES_v38_2_processing.md`.

## v38.3 – Postural live preview, baseline choice, height in feet, outputs, report

Postural (also after Spot Marching) opens with the live mat and **Start Postural**, then a 10 s get-ready buffer that
shows the live mat but is not recorded (the Spot Marching buffer shows the live mat too). Settings → Spot Matching:
**Baseline image** (static capture or the Postural middle frame) and **Stance / swing threshold** (5 %). Height can be
typed in feet + inches (saved in cm; default unit in Settings → Defaults). Settings → General → **Outputs**:
`All_Patients_Details.csv`. The Dynamic demo mat looks as clean as the Postural one. The report shows the foot / joint
condition, a Doctor's Diagnosis row, and keeps the baseline picture on page 1. Details: `CHANGES_v38_3.md`.

## v38.4 – Foot type

Every test with a standing footprint (Static snapshot, Spot Marching baseline, Postural – mean of 9 frames per
recording) now gets the Cavanagh & Rodgers arch index per foot on the same axis as the foot length: ≤ 0.21 high arch,
0.21–0.26 mid arch, ≥ 0.26 flat foot, borderline within 0.01. The report's Foot Metrics table shows it in the
*Foot type (arch index)* row. Details: `CHANGES_v38_4.md`.

## v38.5 – Report areas and backgrounds

Foot Metrics: Contact area = sensors ≥ 100 ADC in one raw frame (Postural middle eyes-open frame), Insole area from the
shoe size (built-in UK chart), Contact / insole %. New Settings → **Report** tab: the contact threshold and *Remove the
background of the report pictures* (100 ADC, raw frame of each picture, annotations kept). The angle statistics values
are centred. Details: `CHANGES_v38_5.md`.

## v38.6 – Per-pixel ADC for the report

The report's background removal and the Foot Metrics contact area now use the ADC value of every pixel of the picture
after the gaussian smoothing (what the Mid-Frame Overview reads out), not the 16 × 16 sensors: smooth outlines and
continuous areas. Details: `CHANGES_v38_6.md`.

## v38.7 – Area threshold

The Foot Metrics contact area has its own **Area threshold** (Settings → Report and the Print report dialog, remembered
from the dialog), measured on the raw frame with only the gaussian smoothing – no other cut – and independent of the
picture background removal. Details: `CHANGES_v38_7.md`.

## v38.8 – Active pixels; foot type on the area footprint

The Area threshold counts only the active (coloured) pixels of the frame – 1 ADC = the footprint as drawn, never the
whole mat – and the Foot type row is measured on that same thresholded footprint when the report is printed.
Details: `CHANGES_v38_8.md`.

## v38.9 – Normal area + threshold; smoother pipeline

Contact area = the app's normal contact area of the frame, trimmed by the Area threshold (1 ADC = the normal area).
No worker processes start during live tests any more (they start when Data Processing opens), and the Data Processing
bar glides through quiet stretches. Details: `CHANGES_v38_9.md`.

## v38.11 – Fast binary mat firmware

New Arduino sketch `Plantar_data_collection_binary.ino` (same wiring): binary packets at 1 000 000 baud, faster
analog reads, each frame with a frame number and the Arduino's own time → about 35 frames per second instead of ~7,
each frame timed when it was measured rather than when it arrived. The app finds the firmware by itself and still
reads the old text sketch. Details, checks and the first-run steps: `CHANGES_v38_11.md`.

---

## Plantar Pose Analysis 1.0 – cameras and OpenPose

**Settings → General → Live view**
* *Mat live data* - the heatmap is live while no test runs. The COM port is then kept open by this app:
  close the app (or switch this off) before uploading to the Arduino, opening the Serial Monitor or starting
  the older Plantar Analysis app on the same port. A test takes over the open connection, so it starts
  without the 2 s Arduino restart.
* *Camera live data* - the camera panels are live while no test runs (the webcam light stays on). Off: the
  cameras switch on with a test and off after it.

**Settings → Cameras & Pose**
* *Use cameras* (off = the plain plantar app), *Front view* / *Side view*: PC camera 0/1/2, a test pattern,
  a network stream address, or *Not used*. The same camera in both = one clip that counts as both views.
* *Resolution* 640×480 / 1280×720 (default) / 1920×1080, *Frame rate* (default 30). A 1280×720 clip is about
  20–35 MB per minute per camera.
* *Analyse the clips right after a test*, *Speed*: Fast / Balanced (default) / Most accurate.

**Where the camera files go** - `<session>/Camera/`: `front_EyesOpen.mp4` + `side_EyesOpen.mp4` (1.2: one camera for
both views is saved as both files; sessions saved before 1.2 have `front_side_EyesOpen.mp4`), `<clip>_frames.csv` (the time of every video frame and of the camera
picture it holds - a picture the camera delivered late is repeated, never stretched), pictures such as
`front_side_Static.jpg`, and `camera_meta.json`. The analysis goes to `<session>/Camera/pose/`:
`<clip>_keypoints.npz`, `<clip>_angles.csv`, `<clip>_gait.xlsx`, `<clip>_pose.json` (how it was analysed,
written last) and, when exported, `<clip>_skeleton.mp4`. Spot Marching: its Postural test has its own
`Postural/Camera/`. Nothing else in a session changes: the mat files, videos and processing are as in v38.11.

**What to trust** - one camera standing in for both views gives knee / ankle angles that are right when it
looks at the subject from the side, and a trunk lean that is right when it looks from the front. With the
two Raspberry Pi cameras each view is analysed for what it shows. The angles are 2-D angles in the picture.
The quality line under the picture says how often the person was found, how sure OpenPose was and how much
the angles jitter frame to frame (not measured below about 12 frames a second, where nothing is smoothed).

## v38.16 / v38.17 – Spot Marching Predictor

Data Retrieval → Spot Marching session → **Predict** (beside Open folder): the session's 42 report numbers (the
same numbers its Spot Marching report prints, computed by the same code) go into a Spot Marching model trained on
`Predictor_Reference_Data/extracted_all_combined_metrics.csv` (273 reports, Healthy / Patient). It shows the
stronger group and its confidence, e.g. `Patient · 80.2 % confidence`; the result is saved with the session. (1.3: Predict uses the built-in
arthritis model by default – Settings → Predictor → *Set as default for Predict* chooses this model again.) Settings → Predictor trains your own models (**Use the reference
data**) and predicts every processed session at once; `tools/spot_marching_pipeline.py` does the same without the
window. Details: `PREDICTOR_SETUP.md`, `CHANGES_v38_16_spot_marching_predictor.md`. A screening estimate, not a
diagnosis.
