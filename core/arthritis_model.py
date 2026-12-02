"""
core/arthritis_model.py  -  Plantar Pose Analysis 1.3: the arthritis predictor, built in

The default model of the Predict button. It is the colleague's trained model
(arthritis_predictor_cleaned.joblib, made by training2.py), written out here as plain numbers, so the app needs
no model file and no training to use it, and nobody has to build or save a model first.

    model         scikit-learn Pipeline: SimpleImputer(median) -> StandardScaler -> LogisticRegression
                  (L2, C = 0.3, class_weight = "balanced", lbfgs), fitted on 220 people
    classes       0 = Healthy, 1 = Arthritis
    healthy       BMI 18.5-25 and no foot / joint condition (rearrangefilesandextractsessioninfo.py)
    arthritis     knee arthritis / OA / PFOA / knee pain, without ACL tear or IT band (training2.py)
    inputs        38: Age, Calculated_BMI and 36 numbers printed in the Spot Marching report
                  (read off the PDF by pipelineparameterextraction.py; core/arthritis_features.py computes the
                  same numbers for a session)
    decision      Arthritis when P(arthritis) >= THRESHOLD (Youden's J on the out-of-fold probabilities)

    P(arthritis) = 1 / (1 + exp(-(INTERCEPT + sum_i COEF_i * (x_i - MEAN_i) / SCALE_i)))
    with a missing x_i replaced by MEDIAN_i first.

tests/test_v13_arthritis.py checks predict() against the colleague's joblib when that file is next to the tests
(max difference 4e-16 over 2000 random rows with 15 % missing values).

What the weights say (standardised, so comparable): Age +1.33 and BMI +0.98 are the two largest; the next is
the static left forefoot maximum pressure, -0.71. With every plantar input at the training median the model
calls "Arthritis" from age 38 (BMI 22), or from BMI 27 (age 25). Read a result with that in mind.
"""

import math

NAME = "Arthritis · colleague model (built in)"
KIND = "arthritis_report"
POSITIVE_CLASS = "Arthritis"
NEGATIVE_CLASS = "Healthy"
CLASSES = (NEGATIVE_CLASS, POSITIVE_CLASS)
SOURCE_FILE = "arthritis_predictor_cleaned.joblib"
SOURCE_SHA256 = "6ce0c521ae5e2641dd5f39336f21ea5631abe08a08154f3aa411561f215e696c"
TRAINING_ROWS = 220
ALGORITHM = "Logistic Regression (L2, C 0.3, balanced classes)"

INTERCEPT = -0.3918894282887229
THRESHOLD = 0.4267286549832506

# (input, training median used for a missing value, mean, scale (SD), coefficient) - in the model's order
PARAMETERS = (
    ('Calculated_BMI', 23.03, 23.365136363636363, 3.3918106561038313, 0.9817549144105102),
    ('Age', 28.0, 33.127272727272725, 12.950331052917731, 1.3307153882384577),
    ('Static_Hindfoot_Left_Avg_Pr_gcm2', 148.695, 150.98686363636364, 33.691899521176325, 0.1999955734541042),
    ('Static_Hindfoot_Left_Max_Pr_gcm2', 376.555, 381.4050909090909, 92.63031866457563, 0.1634133170262284),
    ('Static_Hindfoot_Right_Avg_Pr_gcm2', 165.18, 167.43622727272728, 38.23712496137731, 0.006178621641888631),
    ('Static_Hindfoot_Right_Max_Pr_gcm2', 392.875, 398.2087727272728, 94.50000611276162, 0.12965525248729637),
    ('Static_Forefoot_Left_Avg_Pr_gcm2', 127.205, 129.04090909090908, 24.140887347005833, 0.31228819303126965),
    ('Static_Forefoot_Left_Max_Pr_gcm2', 287.07500000000005, 292.0532727272727, 60.74989002023851, -0.7085998948595168),
    ('Static_Forefoot_Right_Avg_Pr_gcm2', 149.37, 151.9845909090909, 28.935460728315995, 0.3233120853542908),
    ('Static_Forefoot_Right_Max_Pr_gcm2', 342.55, 348.1000454545455, 64.29114246568798, -0.12694138746238037),
    ('Bilateral_Weight_Dist_EO_Left_%', 47.905, 47.928772727272715, 3.4060834403890583, -0.1130230887606341),
    ('Bilateral_Weight_Dist_EO_Right_%', 52.095, 52.071227272727285, 3.4060834403890583, 0.11302308876063417),
    ('Bilateral_Weight_Dist_EC_Left_%', 48.025, 48.088, 3.233660689457918, -0.010926816721058278),
    ('Bilateral_Weight_Dist_EC_Right_%', 51.975, 51.912, 3.2336606894579174, 0.010926816721058014),
    ('Bilateral_Weight_Asymmetry_EO_%', 5.26, 6.2935454545454546, 4.894571777418074, -0.21091237428787935),
    ('Anterior_Weight_Dist_EO_Left_%', 42.195, 42.57927272727273, 4.991101665435272, -0.10505779719966407),
    ('Anterior_Weight_Dist_EO_Right_%', 43.2, 43.57681818181818, 4.971611396321425, 0.08600933581657103),
    ('Anterior_Weight_Dist_EO_Both_%', 42.585, 43.11063636363637, 4.782272430031702, 0.022278824133034458),
    ('Anterior_Weight_Dist_EC_Left_%', 42.25, 43.14622727272727, 4.967955756937915, -0.09667454702731419),
    ('Anterior_Weight_Dist_EC_Right_%', 43.445, 44.00045454545454, 5.019251462910967, 0.2085291501023221),
    ('Anterior_Weight_Dist_EC_Both_%', 42.855000000000004, 43.60127272727272, 4.8418320366442265, 0.09016731330985399),
    ('Posterior_Weight_Dist_EO_Left_%', 57.805, 57.42072727272727, 4.991101665435272, 0.10505779719966395),
    ('Posterior_Weight_Dist_EO_Right_%', 56.8, 56.42318181818181, 4.971611396321425, -0.08600933581657139),
    ('Posterior_Weight_Dist_EO_Both_%', 57.415, 56.88936363636363, 4.782272430031703, -0.022278824133034884),
    ('Posterior_Weight_Dist_EC_Left_%', 57.75, 56.853772727272734, 4.967955756937914, 0.09667454702731454),
    ('Posterior_Weight_Dist_EC_Right_%', 56.555, 55.99954545454546, 5.019251462910967, -0.20852915010232187),
    ('Posterior_Weight_Dist_EC_Both_%', 57.144999999999996, 56.39872727272728, 4.8418320366442265, -0.09016731330985382),
    ('Total_Force_Left_N', 282.74, 286.30686363636363, 58.2414262802966, -0.21951658372336771),
    ('Total_Force_Right_N', 323.365, 328.26313636363636, 58.463104042243025, -0.0453707704260438),
    ('Total_Force_Both_N', 607.24, 614.5699999999999, 89.22763452388097, -0.17293142457463226),
    ('Avg_Pressure_Left_kPa', 13.785, 13.835227272727273, 2.6674068856853568, 0.31270642054703235),
    ('Avg_Pressure_Right_kPa', 15.695, 15.72031818181818, 2.9921570797117956, 0.26040964328203914),
    ('Static_Avg_Pressure_Both_kPa', 14.75, 14.833, 2.624963220521558, 0.22784901293265664),
    ('Max_Pressure_Left_kPa', 36.98, 37.612863636363635, 8.741732066750817, 0.08811964127623247),
    ('Max_Pressure_Right_kPa', 38.59, 39.25327272727273, 9.199799069850377, 0.042493972089725815),
    ('Static_Max_Pressure_Both_kPa', 39.31, 39.777863636363634, 9.22580306825006, -0.4009821703825741),
    ('Sway_Ellipse_Area_EO_mm2', 27.9, 134.49818181818182, 359.823580884203, -0.21741555414400898),
    ('Sway_Ellipse_Area_EC_mm2', 11.3, 45.22909090909091, 181.61116522817971, 0.03000736721216465),
)

FEATURES = tuple(p[0] for p in PARAMETERS)


def _missing(v):
    if v is None:
        return True
    try:
        return not math.isfinite(float(v))
    except (TypeError, ValueError):
        return True


def logit(values):
    """The linear score for a dict {input: value}; a missing input counts as its training median."""
    z = INTERCEPT
    for name, median, mean, scale, coef in PARAMETERS:
        v = values.get(name)
        x = median if _missing(v) else float(v)
        z += coef * (x - mean) / scale
    return z


def probability(values):
    """P(arthritis) for a dict {input: value}."""
    z = logit(values)
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def predicted_class(values):
    return POSITIVE_CLASS if probability(values) >= THRESHOLD else NEGATIVE_CLASS


def contributions(values):
    """[(input, coefficient x standardised value)] - what pushed the score up (+) or down (-), biggest first."""
    out = []
    for name, median, mean, scale, coef in PARAMETERS:
        v = values.get(name)
        x = median if _missing(v) else float(v)
        out.append((name, coef * (x - mean) / scale))
    return sorted(out, key=lambda p: -abs(p[1]))


class Model:
    """Stands in for the fitted scikit-learn pipeline: predict_proba() / classes_ as the joblib had them, with the
    classes named Healthy / Arthritis (the joblib's 0 / 1)."""

    classes_ = list(CLASSES)

    def predict_proba(self, X):
        import numpy as np
        rows = X.to_dict("records") if hasattr(X, "to_dict") else list(X)
        return np.asarray([[1.0 - p, p] for p in (probability(row) for row in rows)], float)


def payload():
    """The model in the form core/predictor uses for saved models (kind, inputs, classes, cut-off, validation)."""
    return {
        "kind": KIND, "builtin": True, "name": NAME, "model": Model(), "feature_columns": list(FEATURES),
        "positive_class": POSITIVE_CLASS, "threshold": THRESHOLD, "sklearn_version": None,
        "metrics": {
            "algorithm": ALGORITHM, "rows": TRAINING_ROWS, "classes": list(CLASSES), "class_counts": None,
            "roc_auc": None, "accuracy": None, "balanced_accuracy": None, "trained_at": None,
            "dataset": "Healthy_ / Unhealthy_extracted_parameters_cleaned.csv (colleague's PDF extraction)",
            "validation": ("colleague's 5-fold patient-grouped cross-validation (training2.py); its numbers were "
                           "not supplied with the model, so none are shown here"),
            "source_file": SOURCE_FILE, "source_sha256": SOURCE_SHA256, "threshold": THRESHOLD,
        },
    }
