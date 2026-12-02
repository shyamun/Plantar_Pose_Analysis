# v38.15 — Session Predictor display (Spot Marching)

## What changed
- Added a **Predictor** main tab beside **Spot Marching** and **Postural** in Data Retrieval for combined Spot Marching sessions.
- The tab checks for the session's Eyes Open recording, Eyes Closed recording, static baseline ADC CSV, and recording metadata.
- It clearly reports whether source files are present and whether a prediction exists.
- It does **not** fabricate a class, probability, confidence score, or diagnosis.
- The existing CSV/Excel row prediction panel in Settings is explicitly labelled as a dataset-row prototype; it does not claim to perform session-folder mass prediction or populate the session Predictor tab.

## Current limitation (explicit)
A validated Spot Marching-specific model and matching feature extractor are not yet connected. The existing saved models use a different, mixed-feature dataset schema and must not be applied blindly to Spot Marching recordings. Therefore, session-level Predict and Mass Predict are not enabled in this build. The tab is a truthful UI/status view, not a functioning clinical predictor.

## Validation
- Python source compilation checked with `compileall`.
- ZIP integrity checked.
- GUI runtime was not launched in this build environment; verify on the target Windows/PySide6 installation.
