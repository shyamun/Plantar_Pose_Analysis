# Plantar Pose Analysis 1.2 — more pose parameters, front + side side by side, front_ / side_ files

Base: Plantar Pose Analysis 1.1 (pipeline, OpenPose, Predictor and Google Drive unchanged except as listed here).

## 1. What changed

| Request | In 1.2 |
|---|---|
| More OpenPose parameters (the "High" and "Medium" ones) | 30+ per-frame parameters and the clip's summary values, each worked out for the camera view it belongs to (§2) |
| Switches for what Pose Analysis shows, everything saved in CSV | *Settings → Cameras & Pose → Shown in Pose Analysis* and the **Parameters** button; the CSV files always have every parameter (§3) |
| Ankle: 0 = straight, inward −, outward + | front camera: **ankle turn** with exactly that sign; side camera: **ankle up / down** (0 = right angle, + toes up, − toes down). The 1.1 knee-ankle-toe angle stays in the CSV as `*_ankle_raw`. Knee angle unchanged |
| Taller angle chart | one row per parameter group, one column per camera; drag the bar under the chart to make the rows taller (kept in the settings); **Enlarge** opens the curves in their own window with zoom / pan |
| Front and side video side by side | one entry per recorded phase in Camera Clips; the front and side video next to each other on **one** time line (one play / seek bar); the values of each view under its own video |
| Save front and side even with one camera | `front_<test>.mp4` **and** `side_<test>.mp4` (identical copies) + their `_frames.csv`; pictures `front_<name>.jpg` / `side_<name>.jpg`. OpenPose runs once for the pair |
| Skeleton videos `front_skeleton_<test>`, `side_skeleton_<test>` | next to the clips in `Camera/`; written by themselves after each analysis (*Save the skeleton videos after each analysis*, **on** by default) or with *Export skeleton video* |
| Google Drive: all videos | the whole session is uploaded as in 1.1 — mat videos, both camera videos, both skeleton videos, the pose tables; the upload also runs after *Export skeleton video*, and waits for files that are being written |

## 2. Parameters (`pose/analysis.py`)

Signs are anatomical (OpenPose names the person's own right / left), so they do not depend on which way the person
faces or whether a camera is mirrored. 2-D: every angle is the angle in the picture.

### Front camera
| Column | Meaning |
|---|---|
| `right_ankle_turn_deg`, `left_ankle_turn_deg` | foot (ankle → middle of big and small toe) against the shin line; **0 = in line, + = toe outward, − = inward** |
| `right_knee_align_deg`, `left_knee_align_deg` | 180 − knee angle; + = knee outward of the hip-ankle line (bow-leg), − = inward (knock-knee) — **shown off by default** |
| `trunk_side_deg` | hip-to-neck line against the vertical, + = toward the person's right |
| `pelvic_tilt_deg`, `shoulder_tilt_deg` | hip / shoulder line against the horizontal, + = right side higher |
| `head_tilt_deg` | eye line (else ear line), + = right side higher |
| `sway_hip_cm`, `sway_neck_cm` | position against the clip's median, + = toward the person's right, smoothed over 0.4 s |

### Side camera
| Column | Meaning |
|---|---|
| `right_ankle_flex_deg`, `left_ankle_flex_deg` | shin (knee → ankle) against foot (heel → toes) − 90; 0 = right angle, + = toes up, − = toes down |
| `trunk_forward_deg` | + = forward, − = backward |
| `head_forward_deg`, `head_forward_cm` | neck → ear line against the vertical; + = ear ahead (head forward) |
| `plumb_ear_cm`, `plumb_shoulder_cm`, `plumb_hip_cm`, `plumb_knee_cm` | ahead (+) / behind (−) the vertical through the ankle |
| `right_thigh_deg`, `left_thigh_deg` | hip → knee against straight down; + = knee forward (hip flexion) |
| `sway_hip_cm`, `sway_neck_cm` | + = forward |
| `right_heel_cm` … `left_toe_cm`, `*_heel_strike`, `*_toe_off` | walking: heel / toes ahead of the mid-hip along the walking direction; 1 at each heel strike (heel furthest ahead) / toe off (toes furthest behind) — Zeni et al. 2008 |

### Both views
`right_knee_deg`, `left_knee_deg` (unchanged, 180 = straight), `right/left_knee_flexion` (180 − knee),
`right/left_ankle_raw_deg` (the 1.1 ankle angle), `trunk_lean_deg`, `trunk_lean_signed_deg` (1.1),
`right/left_knee_lift_cm`, `right/left_foot_lift_cm` (above the standing level), `right/left_foot_up` (marching
step 0/1).

### Summary values (`<clip>_summary.csv`)
* **sway** (hip, neck): range, RMS, path length, mean speed (cm, cm/s)
* **marching** (Spot Marching clip): steps right / left / total, cadence (steps/min), mean peak knee and foot lift per
  leg, knee-lift symmetry 100 × (R − L) / mean, side view: mean peak thigh angle
* **gait** (side view, walking): heel strikes and toe offs per foot, stride / stance / swing time, stance %, step time,
  cadence, walking direction
* **eyes closed / eyes open** (Postural, per view, in `pose/pose_summary.csv`): ratio of hip and neck sway path, RMS,
  range
* per curve: mean / min / max / range / frames / jitter; clip facts: view, test, phase, fps, frames, the patient's
  height and the pixel scale used, where the person's right side is, which way they face, detection %, confidence

**cm values** use the patient's height from the session details: neck (shoulder height, 0.818 H) to ankle (0.039 H)
= 0.779 × height (Drillis & Contini). Without a height the cm columns stay empty (the tiles say so).

## 3. Files

```
<session>/Camera/
  front_<test>.mp4  side_<test>.mp4               one camera: identical copies ("same_as" in camera_meta.json)
  front_<test>_frames.csv  side_<test>_frames.csv
  front_<name>.jpg  side_<name>.jpg               still pictures (Static, Spot Marching baseline, Dynamic stance)
  front_skeleton_<test>.mp4  side_skeleton_<test>.mp4
  pose/
    front_<test>_angles.csv   side_<test>_angles.csv     every parameter of its view, every frame, raw + smoothed
    front_<test>_summary.csv  side_<test>_summary.csv    every summary value (section, parameter, statistic, value, unit, meaning)
    front_<test>_gait.xlsx    …                          the same + quality and keypoint sheets
    front_<test>_keypoints.npz / _pose.json              as in 1.1 (side_: "keypoints_from": front_<test>.mp4)
    pose_summary.csv                                     all clips of the folder + eyes closed / open ratios
```
* Sessions saved before 1.2 keep `front_side_<test>.mp4` (view "both", every parameter, one video panel); its skeleton
  video is `front_side_skeleton_<test>.mp4`. Their tables are written again from the saved keypoints the first time
  they are opened (no new OpenPose run) and uploaded again.
* Disk: one camera for both views now takes twice the space for its clips (two copies), as asked.

## 4. Pose Analysis page

* Camera Clips: one entry per phase (Marching, Eyes open, …); its dot is green when both files are analysed.
* Two video panels (*Front camera* | *Side camera*), one play / seek bar, one *Skeleton* switch; with two different
  cameras of different frame rates the side video follows the front one by time.
* Values under each video (3 per row): the frame's value with its sign word (`+8.2° out`, `−3.1° in`, `+2.1° R up`,
  `+6.0° fwd`), the clip's range below; sway tiles show path and RMS (and the eyes closed / open ratio on the *Eyes
  closed* clip); marching steps / cadence / knee lift under the first video of a Spot Marching clip; walking cadence
  and stance / swing under the side video of a Dynamic clip.
* Curves: one row per shown group and view; heel strikes marked on the walking row; click = jump there; the bar under
  the chart sets the row height; **Enlarge** = own window with the matplotlib zoom / pan tools.
* **Parameters** button: switch groups on / off (saved, same as Settings).
* Skeleton videos: picture with skeleton | skeleton alone with the shown values of that view (ASCII text on a dark
  backing, on the side of the picture away from the skeleton).

## 5. Settings (Cameras & Pose)

* *Save the skeleton videos after each analysis* (`pose_auto_skeleton`, on).
* *Shown in Pose Analysis*: knee, ankle, trunk, sway, tilt, head, plumb line, thigh, Spot Marching, walking — on;
  knee alignment — off (you said the knees stay as they are).
* The chart row height (`pose_chart_row_height`, set by dragging).

## 6. Validation

* **Automated tests: 209 passed, 0 failed** (Linux, Python 3.13, Qt offscreen; the 61 pose and Drive tests run again on the final code: 61 passed). New in `tests/test_pose_v12.py` (20):
  every sign on synthetic skeletons with a known posture, front view facing toward and away from the camera, side view
  facing left and right (`tests/pose_synth.py`); marching 10 + 10 steps at 120 / min found at 30 and 10 fps, 0 steps
  standing; walking: stride 1.0 s, stance / swing 0.5 s, step 0.5 s, cadence 120 at 30 and 10 fps, both directions,
  nothing when standing; sway RMS / path against the formula and an eyes closed / open ratio of 2.0; cm columns empty
  without a height; every parameter of a view in its CSV; one camera split into identical front_ / side_ files;
  the side file takes the front file's keypoints (OpenPose not run again; another speed is analysed itself);
  skeleton video names, location, written whole, deleted with the analysis, 1.1 names; older tables written again;
  takes; the queue runs front before side and writes the skeleton videos only when the setting is on. The 1.0 / 1.1
  window test now records a Static and a Postural test with one camera and checks the front_ / side_ files, the
  shared keypoints, the skeleton videos, the CSV columns per view, the eyes closed / open rows, the two panels, the
  tiles of each view and the Parameters switches.
* **End to end, real BODY_25** (one app run, the camera replaying a real street video): Spot Marching + its Postural
  test → 3 front_ / side_ video pairs + 1 picture pair (baseline) → OpenPose ran on the 4 front files, the 4 side
  files took their keypoints → 6 skeleton videos written by themselves → 80 local files, 80 on the Drive stand-in,
  none missing, none extra (15 videos: 3 mat videos, 6 camera videos, 6 skeleton videos) → Pose Analysis screenshots
  checked (equal panels, tiles, curves, Enlarge window, skeleton-video frames).

## 7. Limitations

* **Not checked on a real person yet.** The math is checked on synthetic skeletons; the end-to-end run used a street
  video of a walking pedestrian, so its marching / sway numbers mean nothing. Check a few clips of real tests.
* With one camera, front_ and side_ are the same picture: the side-view values of a webcam that faces the person are
  meaningless (and vice versa) until the second camera is there.
* 2-D only: projection angles; the front-view ankle turn depends on the camera height and the foot is only a few dozen
  pixels — use it to compare left / right or eyes open / closed with the same set-up; the mat's foot progression angle
  measures toe-in / toe-out from below and is more accurate.
* Not measurable with BODY_25: true ankle rolling in / out (inversion / eversion), joint rotation, spine curve, pelvis
  tilt forward / back, arch height.
* Side view: OpenPose sometimes swaps the left and right leg for a few frames; left / right side-view values can jump
  there (no swap correction yet).
* Gait and marching timing are limited by the frame rate (100 ms steps at 10 fps).
* The sway ratio here is from the camera; the mat's COP sway ratio is separate (report).

## 8. Files

**New:** `CHANGES_PlantarPoseAnalysis_v1.2.md`, `tests/test_pose_v12.py`, `tests/pose_synth.py`.

**Changed:** `pose/analysis.py` (parameters, summaries, CSV / Excel, folder table), `pose/clips.py` (twins, takes,
file names, summary tables, upgrade of older tables, skeleton export), `pose/media.py` (video text), `pose/engine.py`
(eye, ear, small-toe joints named), `pose/__init__.py`, `core/camera.py` (one camera saved as front_ + side_),
`ui/pose_page.py` (side-by-side page), `ui/pose_manager.py` (front before side, skeleton video after the analysis),
`ui/cloud_manager.py` (waits for pose files being written), `ui/settings_dialog.py`, `ui/main_window.py`,
`app_settings.py`, `app_info.py` (1.2), `tests/test_pose_merge.py`, `README.md`, `GOOGLE_DRIVE_SETUP.md`,
`PlantarPoseAnalysis.spec`.

Not changed: the plantar pipeline, the Predictor, the Google Drive sign-in and upload code, the OpenPose network and
tracker, the launch and shortcut scripts. No new package is needed (`scipy`, already required, finds the heel
strikes).
