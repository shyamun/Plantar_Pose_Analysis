# v38.2 – Process after a test, one progress bar

## 1. Settings → General → After a test → "Process each test right after it is saved"

| Switch | What a test does |
|---|---|
| **Off** (default – as in v38) | saves only the session details, the raw recording, the video and the static image. Process it later in Data Processing. |
| **On** | when a Static, Postural or Spot Marching test has been saved, the session is processed straight away: the app goes to **Data Processing**, which shows the progress bar and then the results (the same views as Data Retrieval). |

* The processed data of a test processed this way is **kept**, whatever Data Processing → *Save processed data
  permanently* says (like *Process all*): the test is processed to have its results, and "temporary" would delete them
  as soon as you look at another session. A Spot Marching session with its Postural test then takes 200–400 MB again.
* The app does **not** jump to Data Processing when another test is running / counting down, or when you went to another
  page while the video was being written – the session is processed in the background and the toast offers
  *Open in Data Processing*.
* The **Saved** panel on Data Collection says the session is being processed and follows it (step, %, bar, then
  *Processed* or what went wrong).
* A test that can't be processed (e.g. a Static snapshot without sensor data) stays saved; the toast says why.
* Dynamic tests are unchanged (they are analysed when they are saved and have nothing to process).
* Pressing *Process* on the Data Processing page works exactly as before (it follows *Save processed data permanently*).

## 2. One progress bar for a session

Before, the bar filled up for every step (frames, COP / MAX / CG, COP 4Q …) and started again at 0. Now the steps of a
session are known before it starts, every step gets the same share of **one** bar, the bar moves through that share as
the step's frames are done, and it never goes back. The caption says where it is: **Step 3 of 6 · 41 %**.

| Test | Steps |
|---|---|
| Static | 2 – pressure table · COP / MAX / COP + CG |
| Postural | 3 per recorded eye (6) – frames · COP / MAX / CG · COP 4Q / Static Info |
| Spot Marching | 3 per recorded eye of the marching + 3 per recorded eye of its Postural test + 2 analysis steps (areas & angles · angle frames) – e.g. 11, or 14 when everything is recorded with both eyes |
| any session processed again | one more first: removing the previous processed data |

Shown on the Data Processing page (the panel while processing and the line above the views), on the Saved panel, and
as the % in the status bar chip.

## 3. Settings → Data Processing: "n of m"

* **Process all / Process multiple**: *Processing session 3 of 12* with **one bar for the whole batch** (every session the
  same share; the one being processed fills its share step by step), under it *Now: Demo · Postural · … · Step 2 of 6 ·
  31 %*, and *Cancel the rest*. Afterwards: *Last batch: 12 of 12 processed* (· failed / cancelled).
* **Delete processed data of all sessions / Delete multiple**: *Deleting processed data – session 3 of 12* with a bar.
  Only sessions that have processed data count now (before: *3 / 140 sessions checked* counted every session).

## Files

| File | Change |
|---|---|
| `app_settings.py` | `process_after_test` (default False) |
| `core/processing.py` | `processing_steps()`, `STEP_UNITS`, `step_position()`, `progress_caption()`; `process_session` reports the whole run as one progress (`_Report`) |
| `spot_marching_module.py` | the angle-frames step reports its start (progress only – no file changes) |
| `ui/processing_manager.py` | `process(..., permanent=True)`; `batch_line()` / `delete_line()`; a delete counts only sessions with processed data |
| `ui/processing_page.py` | one bar, *Step k of m · p %* |
| `ui/settings_dialog.py` | General → *After a test*; batch / delete rows with one bar each |
| `ui/collection_page.py` | processes after the test when the switch is on, goes to Data Processing, Saved panel follows it |
| `tests/test_v38_processing.py`, `tests/test_v38_gui.py` | new tests (below) |

## Verified

* `tests/test_v38_processing.py` – all 17 pass, among them the new `test_one_progress_bar_for_the_whole_session`
  (Static 2 / Postural 6 / Spot Marching 11 steps on the demo sessions: one total, never backwards, every step starts at
  its share, ends full) and `test_process_gives_exactly_the_v37_files` (the processed files are still byte-identical).
* The real `ProcessingManager`, the Data Collection hooks, the Data Processing panel and the Settings rows were run on
  demo sessions with a stand-in for Qt (the build sandbox has no PySide6): processed after the test and kept although
  temporary mode was on, the jump, background when another test runs, the reason when it can't be processed, *Process*
  on the page still temporary, *Delete* "session 1 of 2 → 2 of 2", *Process all* "session 1 → 2 → 3 of 3" with one bar.
* `tests/test_v38_gui.py::test_process_after_test_setting` and `test_progress_lines_for_settings` (real window, offscreen)
  are new and were **not** run in the build sandbox – run `python -m pytest tests` on the PC.
