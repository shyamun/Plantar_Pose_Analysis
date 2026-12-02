# v38.10 – Delete 1st 5 seconds (eyes-open Postural video)

Settings → **Data Processing** → Storage has a new button next to *Delete processed data*:
**Delete 1st 5 seconds…**

## What it does
It removes the first 5 s of the **eyes-open video of every Postural test**:

| Session | Video that is cut |
|---|---|
| Postural | `<patient>\Postural_Analysis\<session>\video_EyesOpen_*.mp4` |
| Spot Marching | `<patient>\Spot_Marching_Analysis\<session>\Postural\video_EyesOpen_*.mp4` (its Postural test) |

Only that video changes. The raw recording (`continuous_*.csv`), `recording_meta.json`, the eyes-closed video, the
Spot Marching recording's own video and the session details are not touched. Processing a session later never brings
the 5 s back into the video (Process draws its frames from the raw CSV and never writes a video that is there).

## Which sessions
* **Only sessions whose processed data is deleted.** A session with processed data is skipped
  ("Has processed data – delete it first").
* **Only the first time.** Every cut video gets a mark next to it:
  `video_EyesOpen_first_5s_removed.csv` – Video, Removed_Seconds, Removed_Frames, Frames_Before, Frames_After, FPS,
  Seconds_Before / After, Size_Before / After_Bytes, Quality, Cut_On, Cut_By.
  A folder with a mark is always skipped, so a video is never cut twice. The notes of the stand-alone scripts
  (`video_EyesOpen_first_5s_removed.json` of *cut_eyes_open_video.py*, `trim_first_5s.json` with a video part) count
  as a mark too – videos already cut with the script are skipped. *Delete processed data* never removes the mark.
* Sessions being recorded, processed or deleted right now are skipped (named in the stats); press the button again
  later for them.

## Pressing the button
1. A bar while it looks through the data folder (*session 12 of 40*).
2. A confirmation with the stats before anything changes: how many videos are cut (Postural / Spot Marching Postural
   tests, total length) and what is skipped and why (already cut · with processed data · without an eyes-open video ·
   can't be cut). *Show Details…* lists every session. Nothing to cut → an information box says why.
3. It runs in the background (you can close Settings): **Cutting the first 5 s – video 3 of 12** with ONE bar for all
   videos (the one being cut fills its share while ffmpeg encodes and the check runs), *Now: <patient · test · date> ·
   41 % · about 0:20 left*, and **Stop**. The status-bar chip shows it too; its menu can stop it.
4. At the end the row and a toast show the stats, e.g.
   *2 videos cut · 10 s removed · 773 KB → 309 KB · took 0:02* / *Not cut (left as they are): 3 already cut · 1 with
   processed data* / failures with the reason.

## How the video is cut
The same cut as *cut_eyes_open_video.py*: ffmpeg writes the video without its first round(5 s × fps) frames into
`_cutting_tmp.mp4` next to it (H.264 CRF 19 – about the old size minus the 5 s, looks the same; a lossless video stays
lossless). The new file is checked (frame count, frame rate, every frame against the old one from the cut on) before it
replaces the video. The mark is written first and taken back if the video can't be replaced. When anything fails, is
stopped, or the video is open in another program, the video stays exactly as it was and no mark is written.

**Needs `imageio-ffmpeg`** (added to `requirements.txt`; `create_desktop_shortcut.py` installs it, or
`python -m pip install imageio-ffmpeg`). Without it the button says so. The .exe build bundles its ffmpeg.

## Files
| File | Change |
|---|---|
| `core/eyes_open_cut.py` | new – survey, mark, cut + check, batch with progress / cancel, stats |
| `ui/processing_manager.py` | `cut_first_seconds()`, `cut_status()`, `cancel_cut()`, `cut_changed`; a session being cut is not processed / deleted meanwhile and vice versa; status-bar text; stopped on close |
| `ui/settings_dialog.py` | the button, the confirmation with the stats, the progress row with Stop, the stats afterwards |
| `ui/processing_page.py`, `ui/main_window.py` | "Cutting the first 5 s…" on the action bar; *Stop cutting* in the status-bar menu |
| `requirements.txt`, `create_desktop_shortcut.py`, `PlantarAnalysis.spec` | imageio-ffmpeg |
| `tests/test_v38_10_cut.py` | new |

## Verified
`tests/test_v38_10_cut.py` (9 pass in the build sandbox; the real-window test needs PySide6 – run
`python -m pytest tests` on the PC): only the two eyes-open Postural videos and their marks change (every other file
byte-identical), 160 → 60 frames at 20 fps, the cut frames are the old frames from 5 s on; a second run cuts nothing;
processed sessions are skipped until their data is deleted (also when it appears after the survey); the script notes
count as marks; cancel / a failed check / a locked video leave the video and the folder unchanged; processing after the
cut keeps the cut video. The manager and the Settings row were also run end-to-end with a stand-in for Qt (confirmation
text, progress line, Stop, stats, a session being recorded skipped). The rest of the suite: unchanged results.
