# v38.12 – Integrated Predictor foundation

- Added an integrated Predictor settings tab for labelled CSV/XLSX training datasets.
- Added selectable Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, Logistic Regression and SVM algorithms.
- Added stratified out-of-fold evaluation with ROC-AUC (when supported), accuracy, balanced accuracy, macro precision/recall/F1 and confusion matrix.
- Added preprocessing pipeline with median/mode imputation, scaling for numeric features and one-hot encoding for categorical features.
- Added a maximum-three named model registry under `<General data directory>/Predictor/Models`; first saved model becomes default.
- Saved model payload includes preprocessing, estimator, feature schema and validation metadata.
- Added scikit-learn and joblib dependencies.

## Dataset notes

The supplied `extracted_all_combined_metrics.csv` contains 273 records, 46 columns, 42 numeric biomechanical features, and two `Group` classes: `Healthy` (131) and `Patient` (142). `Name` and `File_Name` are excluded from model features. `Foot_Condition` is not used as the target by default.

## Important scope boundary

This version implements dataset import, model training/evaluation, and model persistence. It does not yet connect model inference to individual session feature extraction, the Data Processing Predictor result tab, or bulk prediction/deletion. Those require a verified mapping from each stored session's analysis outputs to the training CSV's 42 feature columns; no such exact mapping is established by the supplied files alone. Do not interpret validation metrics as clinical diagnostic performance.
