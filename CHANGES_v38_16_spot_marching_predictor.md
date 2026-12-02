# v38.16 – Spot Marching Predictor (session predictions)

The Predictor tab of a Spot Marching session now predicts that session: **Predict this session** computes the
session's 42 features, runs a Spot Marching model and shows the group (Healthy / Patient) with its probability,
the model and its validation, and every input next to the reference ranges.

## Why the session features match the training table

`Predictor_Reference_Data/extracted_all_combined_metrics.csv` has one row per Spot Marching **report**: its
`File_Name` is the report's file name (`<subject>_<dd-mm-yyyy>_<hh-mm>_report.pdf`) and its 42 feature columns
are numbers printed in that report. So the mapping v38.15 was missing is: *compute what the report prints*.
`core/spot_features.py` does exactly that, with the report's own functions (`standing_balance_report`,
`spot_marching_module`), the same Settings (Area threshold, valid / stance ratios, baseline source) and the same
decimals:

| Columns | Spot Marching report |
|---|---|
| Static Hindfoot / Forefoot Left / Right – Avg / Max (g/cm²) | 2B Pressure Distribution, "Static (baseline)" |
| Fore-to-Hindfoot Pressure Ratio | forefoot avg / hind foot avg of those cells |
| Bilateral Weight Distribution Asymmetry | 2B parameter table, Eyes Open: \|left − right\| |
| Anterior / Posterior Weight Distribution – Eyes Open | 2B parameter table, Eyes Open, Both |
| Foot Length / Width, Contact / Insole Ratio, Arch Index, Total Force, pressures | 2C Foot Metrics |
| Force Asymmetry Index (both columns) | \|F left − F right\| / (F left + F right) × 100 |
| Sway Ellipse Area EO / EC, Romberg ratios, mean velocities, path length EC | 3C Sway Metrics |
| Foot Progression Angle L / R / asymmetry | 4A average angles (their size, see below) |
| Inter-Foot Distance – Forefoot / Hindfoot | 4B distance table (the printed frame) |
| Stance Phase Duration Asymmetry | 4C \|left stance % − right stance %\| |

Checks:
* every derived column of all 273 rows follows these rules (ratios, asymmetries, the duplicated kPa
  columns, Romberg = EC / EO, anterior + posterior = 100 %);
* `tests/test_v38_16_predictor.py` prints a real report of a processed session and checks that all 42 features
  are the numbers in that PDF. Done here for the supplied session as well (Ashwin Prabhu, 10-10-2026 16:41):
  42 of 42 equal.
* The table holds the **size** of the foot progression angle (no value below zero among its 504 angles), so the
  angles are used without their sign; the report and the views keep the sign.

## Models

* **Spot Marching · reference data** (built in): Random Forest trained from the reference table the first time a
  session is predicted (about 10 s), kept in `<data folder>/Predictor/Models/builtin_spot_marching.joblib`
  (outside the six named slots) and trained again when scikit-learn or the reference table changes.
  Patient-grouped 5-fold cross-validation on the 273 reports: accuracy 63 %, balanced accuracy 63 %, ROC-AUC 0.67.
* Any model saved in Settings → Predictor whose inputs are all Spot Marching columns is a Spot Marching model
  (shown as "Spot Marching ✓"). Models saved by v38.12–v38.15 from the reference table are recognised
  automatically. **Use the reference data** fills in the table, Group, Name and Random Forest.
* Algorithms compared with 5 × repeated patient-grouped 5-fold CV: Random Forest 0.648 ± 0.012 ROC-AUC,
  XGBoost 0.649, Gradient Boosting 0.645, Logistic Regression 0.646, Extra Trees 0.643, HistGradientBoosting 0.632,
  SVM 0.620 – the table separates the two groups only modestly, whatever the algorithm. The result is a screening
  estimate for the clinician, not a diagnosis.

## Where results go

* `<session>/predictor_result.json` – the prediction, the model with its validation, all 42 inputs (shown again
  when the session is opened; "Delete processed data" keeps it).
* `<data folder>/Predictor/Predictions/session_predictions.csv` – one row per prediction (a log).
* Predictor tab → **Export CSV** – one session; Settings → Predictor → **Predict all sessions** – every processed
  Spot Marching session of the data folder into one CSV.

## Command line (no window)

```
python tools/spot_marching_pipeline.py train                      # built-in model + its cross-validation
python tools/spot_marching_pipeline.py predict "D:\Data\Ashwin Prabhu\Spot_Marching_Analysis\10-10-2026_16-41"
python tools/spot_marching_pipeline.py predict SESSION --process   # a session with only its raw recording
python tools/spot_marching_pipeline.py predict-all                 # every Spot Marching session
python tools/spot_marching_pipeline.py features SESSION --out features.csv
```

## Also
* Data Retrieval no longer lists the data folder's `Predictor` folder (models / predictions) as a patient.
* The Predictor icons (brain, shield, table, download …) were missing and showed as "i".
* `PlantarAnalysis.spec` bundles `Predictor_Reference_Data` and scikit-learn for the .exe.

## Files
New: `core/spot_features.py`, `core/session_predictor.py`, `tools/spot_marching_pipeline.py`,
`tests/test_v38_16_predictor.py`. Changed: `core/predictor.py`, `core/sessions.py`, `ui/predictor_session_view.py`,
`ui/spot_marching_view.py`, `ui/settings_dialog.py`, `ui/icons.py`, `PlantarAnalysis.spec`, `PREDICTOR_SETUP.md`,
`README.md`.
