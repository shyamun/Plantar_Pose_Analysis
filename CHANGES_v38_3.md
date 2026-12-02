# v38.3 – Postural live preview, Spot Marching baseline / stance, height in feet, outputs, report

## 1. Postural – the standalone test and the one after Spot Marching
3-2-1 → **live mat + Start Postural** (check the position on the mat; nothing is recorded, no timer) → **get-ready
buffer, 10 s** (live mat, nothing recorded) → eyes open → pause → eyes closed. The phase bar starts with
*1 Check position*. Stop during the preview or the buffer just ends the test (nothing was recorded).
* Fixed: during the buffer the live picture stood still – the display loop returned before drawing. It now shows the
  sensor data all the time; the preview and the buffer are never in the raw recording or the video.
* Settings → Static & Postural → *Open-eyes start buffer*: default 10 s. A saved 5 s (the old default) becomes 10 s
  once; a value you set afterwards is kept.

## 2. Spot Marching – start buffer
The buffer before the marching shows the live mat too; it is not recorded (not in the raw recording or the video).

## 3. Settings → Spot Matching → Baseline image
*Static capture* (default, as before) or *Postural middle frame* – the middle frame of the eyes-open recording of the
Postural test after Spot Marching. Applied when the session is saved: `baseline_Heatmap_Static.png` is drawn from that
frame (its matrix: `baseline_ADC_PosturalMid.csv`; `baseline_source.json` says which). Without a Postural test the
static capture is used. The baseline is the reference of the 85 % angle rule and the stance rule, and the first picture
of the report (its caption says which baseline it is).

## 4. Height in cm or feet + inches
Data Collection: *Height* has a cm / ft switch; ft shows two boxes, 5′ 7″. Settings → Defaults → *Subject details →
Height unit* is the unit every test starts with. Session files always store cm (5′ 7″ → 170.2 cm).

## 5. Settings → Spot Matching → Stance / swing threshold
Default **5 %** of the foot's baseline area (was a fixed 10 %): a foot is in stance when its contact area is at least
this share, in swing below it. Used wherever stance / swing is calculated (the analysis when a session is processed,
Angle Data, the report). The analysis records the value (`contact_ratio`) and the report's note shows it.

## 6. Settings → General → Outputs
*Patients' details CSV* (on): `All_Patients_Details.csv` in the data folder – one row per session with Patient, Name,
Age, Gender, Height_cm, Weight_kg, BMI, Shoe_Size, Foot_Joint_Condition, Test, Date, Time, Session_Folder. Updated
after every test; *Create it now* writes it at once. If it is open in Excel, the update is skipped (status bar).

## 7. Dynamic – a clean demo mat
The live view is drawn like the Postural / Spot Marching mat (values below the ADC threshold = 0, the same light
gaussian), and the demo walker no longer adds random single-cell spikes (they showed as stray dots). Display only –
the recording and the analysis are unchanged.

## 8. Report
* *Foot / Joint Condition* (from Data Collection) in the demographic table.
* Under BMI a merged **Doctor's Diagnosis** row with room for two handwritten lines.
* Spot Marching: the baseline picture is sized to fit the rest of page 1 (at most as large as before), never pushed
  to page 2.

## Files
| File | Change |
|---|---|
| `posturography_module.py` | `wait_for_start` (live preview, `begin()`), the buffer keeps drawing the live mat |
| `ui/collection_page.py` | Start Postural, *Check position* step, height cm / ft + in, baseline choice after Spot Marching, outputs update |
| `spot_marching_module.py` | `choose_baseline()`, `baseline_source()`, stance threshold from Settings (`contact_ratio`) |
| `core/sessions.py` | the chosen baseline's matrix; `ft_in_to_cm()`, `cm_to_ft_in()`, `parse_number()` |
| `core/outputs.py` | new – `All_Patients_Details.csv` |
| `standing_balance_report.py` | condition, Doctor's Diagnosis, baseline picture fitted on page 1, stance note |
| `dynamic_gait.py`, `dynamic_demo.py`, `ui/dynamic_collection.py` | clean Dynamic live view, no demo spikes |
| `ui/settings_dialog.py`, `app_settings.py`, `ui/main_window.py` | the new settings (+ one-time buffer migration) |
| `tests/test_v38_3.py`, `tests/test_v38_gui.py` | new tests; the Postural GUI test presses Start Postural |

## Verified (build sandbox, without PySide6)
* `tests/test_v38_3.py` – 7 passed: preview / buffer drawn live with nothing recorded (the real display loop, stepped
  by hand), baseline choice (middle frame / static / no Postural test), stance = area ≥ 5 % on every foot-frame after
  processing, the report (condition, Doctor's Diagnosis, the baseline picture drawn on page 1), the patients CSV, height
  conversion, the clean Dynamic demo, the settings migration.
* All earlier non-GUI suites pass (`test_v38_processing` – processed files still byte-identical to v37 –, Spot geometry,
  Dynamic accuracy with the spike-free demo …). Three Dynamic tests need PySide6 and fail the same way on v38.1 here.
* Not run here (no PySide6): `tests/test_v38_gui.py` (Postural with Start Postural, height in ft) – run
  `python -m pytest tests` on the PC.
