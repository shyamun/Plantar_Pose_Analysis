# v38.13 – Predictor model selection update

- Replaced the six model choices with a revised set: Extra Trees, Random Forest, HistGradientBoosting, Gradient Boosting, RBF-SVM, and XGBoost.
- Increased the saved-model registry limit from 3 to 6. The first saved model remains the default unless changed by the user.
- Added an XGBoost label adapter so string labels such as `Healthy` and `Patient` work with XGBoost.
- Kept patient-grouped cross-validation when a patient ID column is supplied.

## Validation on supplied dataset

Dataset: `extracted_all_combined_metrics.csv`; target `Group`; patient grouping `Name`; positive class `Patient`.

| Model | ROC-AUC | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Extra Trees | 0.661 | 0.615 | 0.614 |
| Random Forest | 0.673 | 0.637 | 0.636 |
| HistGradientBoosting | 0.647 | 0.608 | 0.607 |
| Gradient Boosting | 0.682 | 0.637 | 0.636 |
| RBF-SVM | 0.636 | 0.619 | 0.618 |
| XGBoost | 0.662 | 0.604 | 0.603 |

These results are not clinically validated and do not justify describing output as arthritis probability. They indicate the supplied dataset currently has limited separation under patient-grouped validation.

## Still not implemented in this build

Individual prediction UI, mass prediction UI, prediction deletion, and automatic extraction of the 42 training features from processed session folders are not yet implemented. The current application report payloads have not been mapped and validated against all 42 CSV feature definitions. This build must not be represented as the complete Predictor integration.
