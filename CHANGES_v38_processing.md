# v38 – Data Processing (collect now, process on request)

**v38.1** adds batches: Settings → Data Processing → **Process all sessions… / Process multiple…** next to
**Delete processed data of all sessions… / Delete multiple…** (see *Batches* below).

## Why

Up to v37 every test was fully processed while collecting: every recorded matrix became four 480 × 480 PNGs
(Frames / COP / MAX / COP 4Q) plus, for Spot Marching, an annotated angle frame. A Spot Marching session with its
Postural test took 200–400 MB, about 99 % of it pictures that can be drawn again from the raw recording at any time.

Measured on the demo mat (20 Hz; Spot Marching 15 s + Postural 2 × 20 s):

| | v37 | v38 (saved while collecting) |
|---|---|---|
| Spot Marching + Postural session | 369 MB | 4.0 MB (raw CSVs 1.8 MB, videos 2.0 MB, baseline image, session files) |
| Postural session (2 × 20 s) | 277 MB | 2.8 MB |
| Static session | 0.5 MB | 0.1 MB |
| Dynamic session | unchanged (never stored per-frame pictures) | unchanged |

## What changes for you

### Data Collection – saves, doesn't process
* **Static**: the snapshot heatmap image + its raw ADC / voltage matrix.
* **Postural**: the raw recording of every matrix (`continuous_*.csv`), the two videos and `recording_meta.json`.
* **Spot Marching**: the baseline capture (image, ADC / voltage CSV, `baseline_Heatmap_Static.png`), the raw recording,
  the video(s), `recording_meta.json`, and the same for the Postural follow-up in `<session>/Postural`.
* After a test a **Saved** panel lists what was saved (matrices per phase, sizes) with **Open in Data Processing**.
  The videos are written in the background as before; a session that is still being recorded or saved can't be
  processed or deleted yet.
* Dynamic tests are unchanged.

### Data Processing – new page (`Ctrl+3`)
The same session tree as Data Retrieval. A dot per session shows its processed data:
green = processed (kept), green ring = processed but temporary, amber = unfinished, grey ring = not processed,
blue = being processed / waiting.

| Selected session | What you see |
|---|---|
| not processed | "There is no processed data" + **Process** |
| being processed | stage, progress, elapsed time, **Cancel** (stops between two frames, removes what it made) |
| processed | exactly the Data Retrieval views (tabs, hover read-outs, **Print report**) + **Delete processed data**, **Process again** (+ **Keep permanently** while temporary) |
| unfinished (failed / interrupted) | what went wrong + **Process again** / **Delete** |
| Dynamic | as in Data Retrieval – there is nothing to process |

* **Process** makes the frames, COP / MAX / COP 4Q pictures, CG CSV + plot, Static Info and (Spot Marching) the
  analysis JSON, baseline pictures and angle frames – **from the raw CSV**, with the session's own ADC threshold and
  gaussian sigma, through the unchanged v37 pipeline. The result is identical to what v37 wrote at collection
  time (checked file by file: 4 727 Spot Marching + 3 212 Postural files byte-identical, Static identical except the
  "Saved At" time in its Excel file). The video is **not** used as the source: it is compressed (mp4v), which shifts
  colours and would change the decoded pressures and contact areas.
* One session is processed at a time; more requests wait in a queue (permanent mode). You can look at other
  sessions meanwhile.
* **Delete processed data** removes only processed files. Never deleted: raw recordings, videos, static / baseline
  images, session info, `recording_meta.json`, Dynamic sessions, and any file the app doesn't know.
  Delete is refused when something would be lost for good (e.g. an old session whose frames have no raw recording
  behind them – those frames are the only copy); the page says why.
* "Remove background" is taken from Settings when you press Process (Static / Postural / Spot Marching switch of
  that test; the Postural follow-up of a Spot Marching session uses the Postural switch).

### Settings → Data Processing (new tab)
* **Save processed data permanently**
  * **Off (default)**: processed data is made to be looked at in Data Processing and deleted again when you select
    another session there or close the app. **Keep permanently** keeps one session anyway. Leaving a session that is
    still being processed cancels it.
  * **On**: processed data stays until you delete it.
  * Switching on keeps what is processed right now; switching off deletes nothing. Re-processing a session whose
    data is already kept keeps the new data too.
* **Storage**: sessions, processed data and kept files of the data folder.
* **Delete processed data of all sessions…** (with confirmation) – e.g. to slim down sessions recorded with v37.
  Skips sessions that can't be processed again and sessions being recorded / processed.

### Batches (v38.1) – Settings → Data Processing → Storage

| | |
|---|---|
| **Delete processed data of all sessions…** | every session whose processed data can be deleted (confirmation with the size) |
| **Delete multiple…** | the session picker: tick subjects / sessions → confirmation → delete |
| **Process all sessions…** | every session that is not (completely) processed – confirmation with how many of each test, the disk space they need and the free space |
| **Process multiple…** | the session picker: tick subjects / sessions → process |

* **Session picker**: the subjects (main folders of the data folder) with check boxes – tick a subject for all its
  sessions, or open it and tick single sessions (Static / Postural / Spot Matching groups). **Select all** ticks what the
  search shows (search by name or date); it shows "some" when only part is ticked. Sessions that can't be included
  are greyed out with the reason (*Already processed*, *No processed data*, *no raw recording* …). The footer shows how
  many sessions, the disk space they need (process) or free (delete), and the free space of the drive.
* A batch's processed data is **always kept**, whatever *Save processed data permanently* says – a batch is not
  looked at, so "temporary" would delete it again at once. Sessions that already have temporary processed data are
  simply kept (not processed again).
* One session after the other in the background: you can close Settings and keep working. The status bar shows
  *Processing 3 of 42 · Demo · Postural · 31 Oct 2026 · 10:30 · 45 %*; Settings shows the batch with
  **Cancel the rest**; clicking the status-bar chip offers *Show it in Data Processing*, *Cancel the rest of the
  batch*, *Cancel all processing*. One summary at the end (processed / kept / failed / cancelled) instead of a
  message per session; a failed session doesn't stop the batch.
* A session you click **Process** for on the Data Processing page goes **before** the waiting batch sessions; a
  waiting session's page has **Process this one next**.
* Disk space: before each session the batch checks the free space (the session's estimated size + 500 MB reserve)
  and stops cleanly when it would run out – the sessions done so far stay processed. The estimate is about 340 KB of
  processed data per recorded matrix (measured on v37 sessions; the Spot Marching session above: estimated 365.2 MB,
  real 364.9 MB) and 0.4 MB per Static session.
* Closing the app during a batch asks first; the finished sessions stay processed, and **Process all** later skips them.

### Data Retrieval
* A session without processed data shows **Not processed yet** + **Open in Data Processing** (instead of empty
  views); one being processed says so. It updates by itself when processing finishes or the data is deleted.
* Same status dots as Data Processing. Print report is only offered for a session whose data is shown.

## Also fixed

* **Spot Marching report – auto conclusion of the left foot.** The analysis (version 6) stores the angle with
  + = toe-out for **both** feet, but `standing_balance_report._conclusions` flipped the left foot once more, so a left
  toe-out was written as "toe-in" (the angle value itself was right). Now `+` = toe-out for both feet – the same as the
  report's own note ("outward = +, inward = −") and the Android app.
* `process_recording(video="always" / "missing")` ignored the video mode because the loop variable had the same
  name – the v38 collection would have written no video. Caught by the new tests, fixed.

### Setup fix (v38.1) – `Create Desktop Shortcut.bat` stuck at "Step 3/3"

Step 3 handed the shortcut to PowerShell (`-EncodedCommand`, hidden window) and waited for it **without a time
limit**. When PowerShell never came back – typically an antivirus holding the encoded command for a check, or a very
slow first PowerShell start – the window stayed at *Step 3/3 Creating the shortcuts…* for ever and never asked
*Start it now? [Y/n]*. Nothing in the app was involved (`main.py` ran fine).

`create_desktop_shortcut.py` now
* writes the .lnk with the Windows shell's own shortcut object (IShellLink – the one Explorer uses) from a small
  hidden helper Python process: **no PowerShell**, normally done in about a second;
* falls back to PowerShell + WScript.Shell only if that fails – a plain script (no `-EncodedCommand`), pure ASCII,
  so code pages and quoting can't garble a non-English path;
* gives each try a time limit (30 s / 45 s), says *still waiting …* after 8 s, then ends the whole process tree
  and moves on; a way that didn't answer isn't tried again for the Start-menu shortcut;
* always ends with *Start it now? [Y/n]*. If no shortcut could be made it says why and prints the exact line to
  paste into *Desktop → New → Shortcut* (with the Python that has the packages, e.g. the `.venv` one).
* Step 2 (colour tables) got a time limit too (10 min, normally seconds); Ctrl+C in step 3 skips the shortcuts.

Checked: under Wine with a Windows Python 3.12 (normal and venv, a path with spaces, a dot and non-ASCII letters) –
both shortcuts written and read back (target, arguments, start-in folder, icon, description); a failing way, a
hanging way (stopped on time, the venv's child python killed too), Ctrl+C. The PowerShell text was run with
PowerShell 7 (non-ASCII, quotes, `$`, emoji round-trip; success / error exit). The real `.bat` under Wine's cmd:
the project `.venv` picked, both shortcuts, the prompt – 6 s. `tests/test_v38_shortcut.py` (13); full suite 104 passed.

## Safety / edge cases

* `processing_state.json` in a processed session: finished / interrupted / failed, temporary / permanent, which app
  (process id, computer) made it. It is written first and deleted last.
* Temporary data left by a crash or power cut is deleted at the next start (2 s after the window opens, in the
  background) – but not while another running copy of the app (same PC) shows it, and not another PC's.
* A PDF report being made from a temporary session delays its deletion until the report is finished.
* Closing the app while a session is processed permanently asks first; the unfinished data is removed.
* A failed run keeps its partial files (permanent) or removes them (temporary); the page shows the error.
* Phone sessions (Android) and v37 sessions work as they are: processing creates a missing video /
  `recording_meta.json`; v37 sessions show as processed and can be deleted (their raw CSV is there).

## Files

| File | Change |
|---|---|
| `core/processing.py` | new – classification, status, delete, process from the raw CSVs, state file, storage summary |
| `ui/processing_manager.py` | new – one processing queue for the app, cancel, delete, keep, temporary lifecycle, startup clean-up |
| `ui/processing_page.py` | new – Data Processing page |
| `ui/retrieval_page.py` | status dots, "Not processed yet", follows the manager; base of the Data Processing page |
| `ui/collection_page.py` | saves only (no Static analysis, no Spot Marching analysis, no frames); Saved panel |
| `posturography_module.py` | `process_recording(frames=, video=, meta=)`: collection writes only the video + meta; `gaussian_sigma` in `recording_meta.json` |
| `standing_balance_report.py` | left-foot toe-out / toe-in in the auto conclusion (see *Also fixed*) |
| `legacy_tk_gui/` | the old Tk GUI still processes at collection (it has no Data Processing page) |
| `core/parallel.py` | `scope(cancel=, progress=)` for cancel + progress; helper threads get the job's render settings |
| `core/render.py` | per-thread "Remove background" / sigma overrides (a recording being saved and a session being processed don't share them) |
| `ui/main_window.py` | third page, `Ctrl+3`, page-aware `F5` / `Ctrl+P`, processing chip in the status bar, close / start-up clean-up |
| `ui/settings_dialog.py` | Data Processing tab; dialog wide enough for every tab |
| `ui/report_dialog.py` | reports in progress are known to the manager |
| `video_to_cop.py` | reports its two steps (progress text) |
| `ui/icons.py`, `ui/dynamic_collection.py` | trash / database icons, status icon colours; both session lists refresh after a test |
| `app_settings.py` | `save_processed_permanently` (default False) |
| `ui/session_picker.py` | v38.1 – the session picker (subjects / sessions, Select all, search, sizes) |
| `ui/theme.py` | v38.1 – "some selected" check box look, styled check boxes in lists |
| `create_desktop_shortcut.py` | v38.1 – step 3 can't hang any more (see *Setup fix*) |
| `tests/test_v38_processing.py`, `tests/test_v38_gui.py`, `tests/v38_demo_sessions.py`, `tests/test_v38_shortcut.py` | new tests |

## Verified

* v38.1: `tests/test_v38_processing.py::test_batch_survey_and_estimates`, `tests/test_v38_gui.py::
  test_batches_and_session_picker / test_batch_stops_before_the_disk_is_full / test_status_bar_menu_cancels_everything`
  – Process all from Settings (kept in temporary mode), Delete multiple with the picker (subject tick, Select all on /
  off), Process multiple via search + Select all, an interactive request before the batch, Cancel the rest, the
  low-disk stop, the status-bar menu. Full suite: 91 passed.
* `tests/test_v38_processing.py` (15): collection saves only raw data / video / image; Process gives exactly the files
  of the v37 path; Delete keeps every permanent file (checksums); refuses frames without a raw recording; Cancel;
  clean slate; temporary left-overs; blank Static snapshot; Dynamic; cancel / progress scopes; render settings reach
  serial, thread and process workers; a phone session without video / meta gets them; the report's toe-in / toe-out.
* `tests/test_v38_gui.py` (3, real main window, offscreen): Process → views in both pages, leave → temporary data
  deleted, permanent mode, Delete, Keep permanently, Cancel, leave during a job, close the app, start-up clean-up,
  and Static / Postural / Spot Marching recorded on the Demo Mat → saved without processing → processed in Data
  Processing.
* Cross-version: sessions made by the **v37** code (processed at collection) vs the same sessions with their processed
  data deleted and processed again by v38 – identical (see above). Three phone-style Spot Marching sessions (raw CSV,
  baseline, meta only): processed, video created, analysis identical to the one the v37 desktop made of them.
* All earlier tests pass.
