# Plantar Pose Analysis 1.3

Two changes:

1. **The colleague's arthritis model is built in and is the Predict default.** No saving, training or
   downloading is needed.
2. **Average and maximum pressures are shown in N/m².**

Everything else is 1.2, unchanged.

---

## 1. Built-in arthritis model (the Predict default)

### What it is

The model is `arthritis_predictor_cleaned.joblib`. It was made by the colleague's `training2.py` from Spot
Marching report numbers. Those numbers came from two of the colleague's scripts:

- `pipelineparameterextraction.py`, which reads report PDFs;
- `rearrangefilesandextractsessioninfo.py`, which builds the session tables.

| | |
|---|---|
| Pipeline | SimpleImputer (median) → StandardScaler → LogisticRegression (L2, C = 0.3, `class_weight="balanced"`) |
| Classes | **Healthy** vs **Arthritis**. Arthritis = knee arthritis / OA / PFOA / knee pain; ACL tear and IT band are left out. |
| Training rows | 220 reports |
| Inputs | 38: Age, Calculated_BMI and 36 numbers printed in the Spot Marching report:<br>2B 4-quadrant pressures (g/cm²); bilateral, anterior and posterior weight distribution, eyes open and closed (%); 2C total force (N), average and maximum pressure (kPa); 3C 95 % sway-ellipse area (mm²) |
| Cut-off | P(arthritis) ≥ **0.4267** → Arthritis. This is the colleague's Youden threshold on out-of-fold probabilities. |

### How it is built in

The app does not load the joblib. `core/arthritis_model.py` holds the file's numbers as plain Python:

- medians, means, scales, weights, intercept and cut-off.

For each input, a missing value xᵢ is replaced by its training median. Then:

z = b + Σ wᵢ · (xᵢ − μᵢ) / σᵢ

P(arthritis) = 1 / (1 + e^−z)

This means:

- Predicting needs neither scikit-learn nor the joblib. Nothing is trained or saved.
- A pickle file is never opened when the app runs. Opening a pickle can run code.
- The numbers equal the file exactly. `tests/test_v13.py` opens the file with a whitelist unpickler and checks:
  - every median, mean, scale, weight and the intercept is the same number;
  - on 3000 random rows with 15 % missing values, P differs by less than 1e-12 and every decision is the same.

### Where the inputs come from

`core/arthritis_features.py` computes each input from the session, the same way as the 42 Spot Marching
features:

- **Report numbers:** the report's own code computes them, rounded as the report prints them.
- **Age:** the session details.
- **BMI:** weight / height², computed as the colleague's script does it. A height under 10 is taken as feet.

The inputs are always in the model's units (g/cm², kPa), whatever pressure unit the app shows.

The colleague's own PDF extractor was checked against this. It was run on a printed report, and its 36 numbers
equal the app's numbers.

### What you see

- **Predict** (beside *Open folder*) shows:
  - `Arthritis · P(arthritis) 45.8 %`, or
  - `Healthy · P(arthritis) 31.0 %`

  The probability shown is always the probability of arthritis, because the decision is made at 42.7 %, not
  at 50 %.
- The tooltip shows:
  - both probabilities;
  - the cut-off;
  - the model;
  - the inputs that moved the score most (standardized weight × standardized value).
- **Settings → Predictor → Spot Marching session predictions** lists the built-in arthritis model first, marked
  `[DEFAULT for Predict]`. **Set as default for Predict** chooses another model, and can switch back. The choice
  is saved in `<data>/Predictor/Models/session_default.json`.
  - The built-in "Spot Marching · reference data" model and your own saved models can still be used.
  - Saved models cannot take the arthritis model's name.
- Results:
  - `<session>/predictor_result.json` (version 2, with `model_features` and `threshold`);
  - `<data>/Predictor/Predictions/session_predictions_arthritis.csv` (log, with the 38 inputs);
  - the Spot Marching model keeps its own log, `session_predictions.csv`.

### Is it good? Read before relying on it

- **The ">70 %" could not be checked.**
  - The joblib contains no validation results.
  - The training tables (`Healthy_extracted_parameters_cleaned.csv`, `Unhealthy_extracted_parameters_cleaned.csv`)
    were not supplied.
  - The Predict tooltip therefore says that its accuracy has not been checked in this app.
- **Age and BMI carry most of the decision.**
  - Standardized weights: Age +1.33, BMI +0.98. The largest plantar weight is 0.71 (left forefoot maximum
    pressure).
  - With all 36 plantar numbers at the training median:
    - at BMI 22, the model says Arthritis from **age ≈ 37**;
    - at age 25, it says Arthritis from **BMI ≈ 26.3**.
- **BMI is partly built into the labels.**
  - `rearrangefilesandextractsessioninfo.py` puts a person in the Healthy group only if their BMI is 18.5–25 and
    they have no condition.
  - So every "Healthy" training row has a normal BMI. The model learns "BMI over 25 → not healthy" from the
    definition, not from the feet.
  - A healthy person with a BMI of 27 is likely to be called Arthritis.
  - Any accuracy computed with BMI as an input is inflated by this. If the healthy volunteers are mostly young,
    the same is true for age.
- **The reported accuracy is also optimistic for another reason.** The cut-off was tuned on the same
  out-of-fold predictions that the accuracy is computed from.
- **To verify it** (needs the colleague's two CSVs):
  - Repeat the patient-grouped CV without Age and BMI, and with a BMI-matched healthy group.
  - If the AUC stays well above 0.5, the plantar numbers carry real information.
- It is a screening estimate, **not a diagnosis**.

---

## 2. Pressures in N/m²

N/m² = Pa.

- 1 kPa = 1000 N/m²
- 1 g/cm² = 98.07 N/m²

Values are shown as whole numbers.

- **Default unit:** N/m². Settings → General → Pressure unit offers N/m², kPa and g/cm².
- **Existing `settings.json` files:** moved to N/m² once (settings revision 2). If you choose kPa or g/cm²
  afterwards, your choice is kept.
- **Where N/m² is shown:**
  - Static: table, tiles and hover;
  - Static Info: table and hover;
  - Postural: Static Info, curves, per-frame summary and hover;
  - Spot Marching: tables and hover;
  - Dynamic: tables, curves and the MAX picture label;
  - PDF reports: Foot Metrics, the 4-quadrant table, the conclusions and Pressure Variation;
  - the status message after a Static capture;
  - the sidebar.
- **Stored files are not changed.** `pressure_results_*.xlsx`, the processed data and the analyses keep their
  kPa and g/cm² columns. N/m² is made from the kPa value when it is shown, so sessions saved before 1.3 are
  shown in N/m² too.
- **Reports in kPa or g/cm²:** with either unit, reports print both the kPa and the g/cm² rows, as in 1.2.
- **The arthritis model is not affected.** Its inputs are always computed in the units it was trained on.

---

## 3. The colleague's extraction script, unit-aware: `tools/report_parameter_extraction.py`

`pipelineparameterextraction.py` would read N/m² reports wrongly:

- It reads the 4-quadrant numbers as g/cm², whatever unit the table header says. An N/m² report gives values
  98 × too big, with no error.
- It finds the pressure rows by their "(kPa)" label. An N/m² report has no such rows, so those values come out
  empty.

The tool is that script with two changes:

- It reads the quadrant table's unit from its header and converts the values to g/cm². It reads the pressure
  rows in kPa, N/m² or g/cm² and converts them to kPa.
- The folders are command-line arguments, instead of a path written into the script.

The regular expressions, the matching of reports to session tables and the 64 output columns are unchanged.

Checks:

- On a g/cm² report, the output is identical to the original script.
- On an N/m² report of the same session, the output is the same within 0.01 (rounding of whole N/m²).

Usage:

```
python -m pip install pypdf pandas
python tools/report_parameter_extraction.py REPORT_FOLDER HEALTHY_SESSIONS.csv UNHEALTHY_SESSIONS.csv OUT_FOLDER
python tools/report_parameter_extraction.py --pdf one_report.pdf
```

The app itself does not need this tool or pypdf.

---

## 4. Files

**New**

- `core/arthritis_model.py`
- `core/arthritis_features.py`
- `tools/report_parameter_extraction.py`
- `tests/test_v13.py`
- `tests/data/arthritis_predictor_cleaned.joblib` (the colleague's file, used only by the test)

**Changed**

| Area | Files |
|---|---|
| Predictor | `core/predictor.py` (default model, cut-off, reserved name), `core/session_predictor.py`, `core/spot_features.py` (adds `report_features`), `ui/predict_control.py`, `ui/settings_dialog.py` |
| N/m² | `core/pressure.py` (unit helpers), `app_settings.py`, `settings.json`, `ui/static_view.py`, `ui/static_info_tab.py`, `ui/postural_view.py`, `ui/spot_marching_view.py`, `ui/dynamic_view.py`, `ui/main_window.py`, `dynamic_frames.py`, `standing_balance_report.py`, `pdf_report_generator.py`, `static_module.py` |
| Tests | `tests/test_v38_16_predictor.py`: the tests that assumed the 1.2 default (the Spot Marching model) now choose it by name, and the model list starts with the arthritis model; `tests/test_v38_gui.py` (one wait, see *Test run*); `tests/conftest.py` (settings to a temporary folder) |
| Version | `app_info.py` (1.3), `README.md`, `PREDICTOR_SETUP.md`, `requirements.txt` (comment only) |

---

## 5. Tests

`tests/test_v13.py` (15 tests):

- **The model:**
  - the hard-coded model equals the joblib (file hash, parameters, probabilities, decisions, missing inputs);
  - score parts and the cut-off;
  - what the model weighs;
  - BMI and age as computed in the colleague's session table.
- **The inputs:** the 38 inputs equal the numbers the Spot Marching report prints, read with the unit-aware
  extractor, in both a g/cm² and an N/m² report.
- **Prediction:**
  - Predict, Predict all and the logs use the built-in model;
  - nothing is saved or trained;
  - set or reset the default; the reserved name.
- **N/m²:**
  - unit helpers;
  - settings migration;
  - the Static, Postural and Spot Marching reports print N/m² only, and the 1.2 rows when the unit is g/cm²;
  - Dynamic values and the MAX picture label;
  - the Static capture message.
- **The window (offscreen Qt):**
  - the Static, Postural and Spot Marching tables, tiles and hover in N/m²;
  - Predict shows `… · P(arthritis) … %` with the built-in model, and the tooltip says its accuracy was not checked;
  - Settings → *Set as default for Predict* marks and changes the default.

## Test run

**Full suite: 224 passed** — the 209 tests of 1.2 plus the 15 new ones — in 9 min 49 s.

Environment: Linux, offscreen Qt; Python 3.13, PySide6 6.12, numpy 2.5, scikit-learn 1.9.1, reportlab 5.0,
pypdf 6.17.

Two changes to existing tests:

- **`tests/test_v38_gui.py::test_batches_and_session_picker`** checked the Settings batch label at the moment
  the batch reported "finished".
  - "Finished" is set on the worker thread. The dialog learns of it from a queued signal a moment later.
  - On 1.3 this failed 1 run in 3 here; on 1.2 it passed 4 of 4.
  - It now waits up to 10 s for "Last batch: 3 of 3". It still requires that text, and has passed 5 of 5 runs
    plus the full run.
- **`tests/conftest.py`** now points `PLANTAR_SETTINGS_DIR` at a temporary folder. Before,
  `test_ui_settings_status.py` rewrote the app folder's `settings.json` whenever the tests ran.

**Not tested:**

- on Windows;
- with real (non-demo) sessions;
- the colleague's accuracy claim (see section 1).
