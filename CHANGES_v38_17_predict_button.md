# v38.17 – Predict button beside Open folder

* The Predictor **tab** of a Spot Marching session is gone. Instead, the session header has a **Predict** button
  beside **Open folder** (Data Retrieval and Data Processing).
* Predict shows only the result: the group the model finds stronger – **Healthy** or **Patient** – and its
  confidence (the model's probability for that group), e.g. `Patient · 80.2 % confidence` (orange for Patient,
  green for Healthy). Hover over it to see both probabilities and the model that was used.
* It uses the default Spot Marching model (Settings → Predictor: Set as Default; the built-in model, trained from
  `Predictor_Reference_Data` the first time, when none of the saved models is a Spot Marching model).
* The result is saved with the session (`predictor_result.json`) and shown again whenever the session is
  opened; pressing Predict again predicts it again (for example after choosing another default model).
* The button is shown for Spot Marching sessions only and works once the session's processed data is shown
  (like Print report).
* Unchanged: how a session is predicted (`core/spot_features.py`, `core/session_predictor.py`), Settings →
  Predictor (train / save models, Predict all sessions) and `tools/spot_marching_pipeline.py`.

Files: new `ui/predict_control.py`; removed `ui/predictor_session_view.py`; changed `ui/retrieval_page.py`,
`ui/spot_marching_view.py`, `ui/settings_dialog.py` (texts), `tests/test_v38_16_predictor.py`, docs.
