# Predictor setup (Plantar Pose Analysis 1.3)

**1.3: the Predict button uses the built-in arthritis model** – the colleague's logistic regression, written into
`core/arthritis_model.py` (no scikit-learn, no model file, nothing to train or save). It reads 38 inputs – Age,
BMI (weight / height² from the session details) and 36 numbers of the session's Spot Marching report
(`core/arthritis_features.py`) – and answers Healthy or Arthritis: `Arthritis · P(arthritis) 45.8 %` means the
probability of arthritis is 45.8 %, at or above the model's cut-off of 42.7 %. Hover over it for both
probabilities, the cut-off and the inputs that moved the score most. Results: `<session>/predictor_result.json`
and `<data folder>/Predictor/Predictions/session_predictions_arthritis.csv`.

Its accuracy has not been checked in this app (no validation numbers or training tables came with the model), and
age and BMI carry the most weight – with typical plantar numbers it says Arthritis from about age 37 (BMI 22) or
BMI 26 (age 25), partly because the healthy training group was defined by a normal BMI. See
`CHANGES_PlantarPoseAnalysis_v1.3.md`, section 1. To use the Spot Marching model below instead: Settings →
Predictor → Spot Marching session predictions → choose it → **Set as default for Predict**.

The Spot Marching Predictor of v38.17 (Healthy / Patient), unchanged:

1. Install dependencies: `python -m pip install -r requirements.txt` (scikit-learn and joblib; xgboost is optional).
2. **Predict a session:** Data Retrieval → a Spot Marching session → **Predict** (beside Open folder). It shows
   the stronger group and its confidence, e.g. `Patient · 80.2 % confidence`; hover over it for both
   probabilities and the model. The first time, the built-in model "Spot Marching · reference data" is trained
   from `Predictor_Reference_Data/extracted_all_combined_metrics.csv` (about 10 s); after that a prediction
   takes a second or two. The session must be processed (Data Retrieval only opens processed sessions).
3. The result is saved with the session and shown whenever the session is opened. Predict uses the model chosen
   with Settings → Predictor → Spot Marching session predictions → **Set as default for Predict** (1.3: the
   built-in arthritis model until another one is chosen).
4. **Your own models:** Settings → Predictor → **Use the reference data** (or Browse for another table with the same
   42 columns) → choose the algorithm → **Build Model** → check the cross-validation → name it → **Save Model**.
   A model whose inputs are all Spot Marching report columns is marked "Spot Marching ✓"; the default one is
   used by the Predict button. Up to six named models.
5. **Many sessions:** Settings → Predictor → Spot Marching session predictions → **Predict all sessions**
   (processed sessions; process the others first in Data Processing).
6. Results: `<session>/predictor_result.json` (shown when the session is opened again),
   `<data folder>/Predictor/Predictions/session_predictions.csv` (log), and the CSV of each batch.
7. Without the window: `python tools/spot_marching_pipeline.py --help` (train / features / predict / predict-all).

## How a session becomes the 42 features
The training table holds the numbers printed in Spot Marching reports (one row per report). For a session the
app computes the same numbers with the report's own code and Settings – see `core/spot_features.py` and
`CHANGES_v38_16_spot_marching_predictor.md` for the column-by-column mapping. `tests/test_v38_16_predictor.py`
prints a report and checks that every feature equals the number in the PDF.

A feature that can't be measured (for example a session without its Postural test) is filled in with the
training median by the model's imputer and listed in the result.

## Scope and limitations
The labels are Healthy / Patient from the training table, which mixes many conditions (knee, back, flat feet,
…). In patient-grouped cross-validation the built-in model is right for about 63 % of reports (ROC-AUC ≈ 0.67).
Show the probability as a screening estimate next to the clinical assessment; it is not a diagnosis of arthritis
or of any other condition. Reports printed with an older app version may compute some values (e.g. contact area)
slightly differently from the current version.
