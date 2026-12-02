"""
Predictor subsystem for Plantar Analysis Framework.

Training is based on a patient-level labelled CSV/XLSX table. The fitted
preprocessing + estimator are stored together so inference uses identical
imputation/scaling/feature ordering.

v38.16 - Spot Marching models
-----------------------------
A model whose inputs are all among the 42 Spot Marching report features (core/spot_features.FEATURES - the
columns of Predictor_Reference_Data/extracted_all_combined_metrics.csv) can predict a Spot Marching SESSION:
core/spot_features computes those features from the session exactly as its report prints them. Such a model is
a "spot_marching" model (registry "kind"); models saved by v38.12-v38.15 from that table are recognised the
first time the registry is read.

The built-in model ("Spot Marching · reference data") is trained from the reference table the first time it
is needed and kept in <data folder>/Predictor/Models/builtin_spot_marching.joblib - outside the six named
slots - and trained again when scikit-learn or the reference table changes.

1.3 - built-in arthritis model (the default)
--------------------------------------------
core/arthritis_model.py holds the colleague's logistic regression as plain numbers ("Arthritis · colleague
model (built in)"). It needs no file and no training, is listed first and is the model the Predict button uses
unless another one is chosen with set_session_default() (Settings -> Predictor -> Set as default for Predict,
stored in <data folder>/Predictor/Models/session_default.json). Its inputs are 38 numbers of the Spot Marching
report plus age and BMI (core/arthritis_features.py); its decision uses its own cut-off (payload "threshold"),
not 50 %.
"""
from __future__ import annotations
import json, os, re, sys, uuid, datetime, hashlib
import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone, BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_predict
try:
    from sklearn.model_selection import StratifiedGroupKFold
except ImportError:
    StratifiedGroupKFold = None
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, roc_auc_score,
    precision_recall_fscore_support, confusion_matrix, classification_report, f1_score)
from sklearn.preprocessing import label_binarize

APP_VERSION = "38.17"

ALGORITHMS = {
    "Extra Trees": lambda: ExtraTreesClassifier(n_estimators=600, class_weight="balanced", min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=-1),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=600, class_weight="balanced", min_samples_leaf=2, max_features="sqrt", random_state=42, n_jobs=-1),
    "HistGradientBoosting": lambda: HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, l2_regularization=1.0, random_state=42),
    "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=250, learning_rate=0.04, max_depth=2, subsample=0.85, random_state=42),
    "SVM (RBF)": lambda: SVC(C=1.0, kernel="rbf", gamma="scale", probability=True, class_weight="balanced", random_state=42),
    "XGBoost": lambda: _make_xgboost(),
}

class _XGBoostLabelAdapter(BaseEstimator, ClassifierMixin):
    """Encode string class labels for XGBoost; expose original labels to sklearn."""
    def __init__(self):
        self.random_state = 42
    def fit(self, X, y):
        from sklearn.preprocessing import LabelEncoder
        from xgboost import XGBClassifier
        self.label_encoder_ = LabelEncoder().fit(y)
        encoded = self.label_encoder_.transform(y)
        self.classes_ = self.label_encoder_.classes_
        self.estimator_ = XGBClassifier(n_estimators=350, max_depth=3, learning_rate=0.035,
            subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
            eval_metric="logloss", random_state=42, n_jobs=-1)
        self.estimator_.fit(X, encoded)
        return self
    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)
    def predict(self, X):
        return self.label_encoder_.inverse_transform(self.estimator_.predict(X).astype(int))

def _make_xgboost():
    try:
        import xgboost  # noqa: F401
    except ImportError as exc:
        raise ImportError("XGBoost is optional. Install it with: pip install xgboost") from exc
    return _XGBoostLabelAdapter()


# ============================================================
# v38.16  SPOT MARCHING FEATURE SCHEMA
# ============================================================

SPOT_KIND = "spot_marching"
CUSTOM_KIND = "custom"
BUILTIN_NAME = "Spot Marching · reference data"
BUILTIN_FILE = "builtin_spot_marching.joblib"
BUILTIN_META = "builtin_spot_marching.json"     # small summary next to it: the model list reads this, not the model
DEFAULT_SPOT_ALGORITHM = "Random Forest"
SESSION_DEFAULT_FILE = "session_default.json"  # 1.3: the model the Predict button uses (by name)
REFERENCE_DIR_NAME = "Predictor_Reference_Data"
REFERENCE_DATASET = "extracted_all_combined_metrics.csv"
REFERENCE_RANGES = "combined_reference_ranges_only.csv"


def spot_features():
    from core import spot_features as SF
    return list(SF.FEATURES)


def is_spot_compatible(feature_columns):
    """True when every model input is one of the 42 Spot Marching features (a session can supply all of them)."""
    cols = [str(c) for c in (feature_columns or [])]
    return bool(cols) and set(cols) <= set(spot_features())


def kind_of(feature_columns):
    return SPOT_KIND if is_spot_compatible(feature_columns) else CUSTOM_KIND


def reference_dir():
    """Predictor_Reference_Data next to the app (or inside the .exe bundle)."""
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    bases = [getattr(sys, "_MEIPASS", None), here]
    try:
        import app_settings
        bases.insert(1, app_settings.APP_DIR)
    except Exception:
        pass
    for base in bases:
        if base and os.path.isdir(os.path.join(base, REFERENCE_DIR_NAME)):
            return os.path.join(base, REFERENCE_DIR_NAME)
    return os.path.join(here, REFERENCE_DIR_NAME)


def reference_dataset():
    path = os.path.join(reference_dir(), REFERENCE_DATASET)
    return path if os.path.isfile(path) else None


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


_RANGES = {}


def reference_ranges():
    """{feature: {"Healthy": (lo, hi), "Patient": (lo, hi)}} from combined_reference_ranges_only.csv (95 % ranges)."""
    path = os.path.join(reference_dir(), REFERENCE_RANGES)
    if path in _RANGES:
        return _RANGES[path]
    out = {}
    try:
        df = pd.read_csv(path)
        for _, row in df.iterrows():
            item = {}
            for col in df.columns[1:]:
                m = re.findall(r"-?\d+(?:\.\d+)?", str(row[col]))
                if len(m) >= 2:
                    item[str(col).split(" Range")[0].strip()] = (float(m[0]), float(m[1]))
            out[str(row[df.columns[0]]).strip()] = item
    except Exception:
        out = {}
    _RANGES[path] = out
    return out


def read_dataset(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(path)
    raise ValueError("Choose a CSV, XLSX or XLS file.")

def inspect_dataset(path):
    df = read_dataset(path)
    label_col = next((name for name in ("Group", "Diagnosis", "Label", "Class") if name in df.columns), None)
    counts = df[label_col].value_counts(dropna=False) if label_col else pd.Series(dtype=int)
    feats = spot_features()
    return {"rows": int(len(df)), "columns": list(df.columns),
            "numeric_columns": list(df.select_dtypes(include=[np.number]).columns),
            "missing_cells": int(df.isna().sum().sum()), "label_column": label_col,
            "class_counts": {str(k): int(v) for k,v in counts.items()},
            "spot_features_present": sum(1 for c in feats if c in df.columns), "spot_features_total": len(feats)}

def _make_pipeline(X, algorithm):
    numeric = list(X.select_dtypes(include=[np.number]).columns)
    categorical = [c for c in X.columns if c not in numeric]
    transformers = []
    if numeric:
        transformers.append(("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler())
        ]), numeric))
    if categorical:
        transformers.append(("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    prep = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("preprocess", prep), ("classifier", ALGORITHMS[algorithm]())])

def train_model(dataset_path, target_column, algorithm, patient_id_column=None,
                positive_class=None, progress=None, cancel=None, feature_columns=None):
    """feature_columns (v38.16): use exactly these columns as inputs (the Spot Marching model passes the 42
    features); None = every column except the label, the patient ID and the identifiers (as before)."""
    df = read_dataset(dataset_path)
    if target_column not in df.columns:
        raise ValueError(f"Label column '{target_column}' was not found.")
    df = df[df[target_column].notna()].copy()
    if len(df) < 20:
        raise ValueError("At least 20 labelled records are required for a meaningful initial model.")
    y = df[target_column].astype(str)
    counts = y.value_counts()
    if len(counts) < 2:
        raise ValueError("The label column must contain at least two classes.")
    if counts.min() < 5:
        raise ValueError("Each class needs at least 5 records for stratified validation.")
    drop_cols = [target_column]
    groups = None
    if patient_id_column and patient_id_column in df.columns:
        groups = df[patient_id_column].astype(str).fillna("__missing_patient__")
        drop_cols.append(patient_id_column)
    if feature_columns is not None:
        wanted = [str(c) for c in feature_columns]
        absent = [c for c in wanted if c not in df.columns]
        if absent:
            raise ValueError(f"The dataset lacks {len(absent)} of the {len(wanted)} feature columns, e.g. "
                             + "; ".join(absent[:4]))
        X = df[wanted].apply(pd.to_numeric, errors="coerce")
    else:
        # Exclude identifiers and diagnosis/free-text condition descriptors to avoid target leakage.
        for c in ("File_Name", "Name", "Foot_Condition"):
            if c in df.columns and c not in drop_cols:
                drop_cols.append(c)
        X = df.drop(columns=drop_cols)
    X = X.dropna(axis=1, how="all")
    # Exclude non-numeric columns with near-unique values (e.g. report filenames).
    for c in list(X.select_dtypes(exclude=[np.number]).columns):
        if X[c].nunique(dropna=True) > max(30, int(0.5 * len(X))):
            X = X.drop(columns=[c])
    if X.shape[1] < 2:
        raise ValueError("Fewer than two usable feature columns remain after excluding identifiers.")
    if X.select_dtypes(include=[np.number]).shape[1] == 0:
        raise ValueError("At least one numeric biomechanical feature is required.")
    algorithm = algorithm if algorithm in ALGORITHMS else "Random Forest"
    min_class = int(counts.min())
    folds = min(5, min_class)
    if progress: progress(0, 100, "Cross-validating model")
    if groups is not None and groups.nunique() >= 2 and StratifiedGroupKFold is not None:
        # Keep all records belonging to one patient in the same validation fold.
        folds = min(folds, int(groups.nunique()))
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
        oof = cross_val_predict(model := _make_pipeline(X, algorithm), X, y, groups=groups,
                                cv=cv, method="predict_proba", n_jobs=1)
        validation_name = f"{folds}-fold stratified patient-group cross-validation"
    else:
        cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
        model = _make_pipeline(X, algorithm)
        oof = cross_val_predict(model, X, y, cv=cv, method="predict_proba", n_jobs=1)
        validation_name = f"{folds}-fold stratified cross-validation"
    # Out-of-fold probabilities estimate generalisation; no training-row predictions.
    classes = np.unique(y)
    pred = classes[np.argmax(oof, axis=1)]
    auc = None
    try:
        if len(classes) == 2:
            positive = str(positive_class) if positive_class in list(classes) else str(classes[-1])
            pos_idx = list(classes).index(positive)
            auc = float(roc_auc_score((y == positive).astype(int), oof[:, pos_idx]))
        else:
            auc = float(roc_auc_score(y, oof, multi_class="ovr", average="macro", labels=classes))
    except Exception:
        auc = None
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    try:
        import sklearn
        sk_version = sklearn.__version__
    except Exception:
        sk_version = ""
    try:
        sha = file_sha256(dataset_path)
    except OSError:
        sha = ""
    kind = kind_of(list(X.columns))
    metrics = {
        "rows": int(len(df)), "features": list(X.columns), "feature_count": int(X.shape[1]),
        "classes": [str(x) for x in classes], "class_counts": {str(k): int(v) for k,v in counts.items()},
        "algorithm": algorithm, "cv_folds": folds,
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_macro": float(precision), "recall_macro": float(recall),
        "f1_macro": float(f1), "roc_auc": auc,
        "confusion_matrix": confusion_matrix(y, pred, labels=classes).tolist(),
        "classification_report": classification_report(y, pred, labels=classes, zero_division=0, output_dict=True),
        "positive_class": str(positive_class) if positive_class in list(classes) else str(classes[-1]),
        "validation": validation_name + " (out-of-fold predictions)",
        "trained_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "dataset": os.path.basename(str(dataset_path)), "dataset_sha256": sha,
        "target_column": target_column, "patient_id_column": patient_id_column or "",
        "feature_schema": kind, "sklearn_version": sk_version, "app_version": APP_VERSION,
    }
    if progress: progress(80, 100, "Fitting final model on all labelled records")
    model.fit(X, y)
    if progress: progress(100, 100, "Model training complete")
    return {"model": model, "metrics": metrics, "feature_columns": list(X.columns),
            "target_column": target_column, "positive_class": metrics["positive_class"], "kind": kind,
            "sklearn_version": sk_version}


def train_spot_model(dataset_path=None, algorithm=DEFAULT_SPOT_ALGORITHM, progress=None, cancel=None):
    """The Spot Marching model: label "Group" (Healthy / Patient, positive = Patient), patients grouped by
    "Name" in the cross-validation, inputs = exactly the 42 report features. dataset_path None = the
    reference table that ships with the app."""
    dataset_path = dataset_path or reference_dataset()
    if not dataset_path or not os.path.isfile(dataset_path):
        raise FileNotFoundError(f"The reference table {REFERENCE_DIR_NAME}/{REFERENCE_DATASET} was not found "
                                "next to the app.")
    df_cols = list(read_dataset(dataset_path).columns)
    patient = "Name" if "Name" in df_cols else None
    return train_model(dataset_path, "Group", algorithm, patient_id_column=patient, positive_class="Patient",
                       progress=progress, cancel=cancel, feature_columns=spot_features())


# ============================================================
# REGISTRY (six named models) + the built-in Spot Marching model
# ============================================================

def model_dir(base_directory):
    return os.path.join(base_directory, "Predictor", "Models")

def _payload_kind(payload):
    return payload.get("kind") or kind_of(payload.get("feature_columns"))

def list_models(base_directory):
    folder = model_dir(base_directory)
    if not base_directory or not os.path.isdir(folder):
        # v38.16: reading never creates folders (a data folder that isn't there - an unplugged drive, the
        # relative default - must not appear as <folder>/Predictor/Models); save_model makes it
        return {"models": [], "default": ""}
    registry_path = os.path.join(folder, "registry.json")
    try:
        with open(registry_path, encoding="utf-8") as f: reg = json.load(f)
    except Exception: reg = {"models": [], "default": ""}
    valid = []
    changed = False
    for item in reg.get("models", []):
        if os.path.isfile(os.path.join(folder, item.get("file", ""))):
            if "kind" not in item:           # v38.16: models saved before kinds existed - look once, remember
                try:
                    payload = joblib.load(os.path.join(folder, item["file"]))
                    item["kind"] = _payload_kind(payload)
                    item["features"] = len(payload.get("feature_columns") or [])
                    changed = True
                except Exception:
                    item["kind"] = CUSTOM_KIND
            valid.append(item)
    if changed:
        try:
            with open(registry_path, "w", encoding="utf-8") as f:
                json.dump({"models": valid, "default": reg.get("default", "")}, f, indent=2)
        except OSError:
            pass
    return {"models": valid, "default": reg.get("default", "")}

def _clean_name(name):
    return re.sub(r"\s+", " ", re.sub(r"[^A-Za-z0-9 _.-]", "", str(name))).strip()

def save_model(base_directory, trained, name):
    name = _clean_name(name)
    if not name: raise ValueError("Enter a model name.")
    if name.casefold() == _clean_name(BUILTIN_NAME).casefold():
        raise ValueError("That name is reserved for the built-in Spot Marching model.")
    from core import arthritis_model as AM
    if name.casefold() == _clean_name(AM.NAME).casefold():
        raise ValueError("That name is reserved for the built-in arthritis model.")
    folder = model_dir(base_directory)
    os.makedirs(folder, exist_ok=True)
    reg = list_models(base_directory)
    models = reg["models"]
    if len(models) >= 6: raise ValueError("The maximum of six saved models has been reached. Delete one first.")
    if any(m["name"].casefold() == name.casefold() for m in models):
        raise ValueError("A model with that name already exists.")
    filename = f"{uuid.uuid4().hex[:10]}.joblib"
    path = os.path.join(folder, filename)
    payload = {k:v for k,v in trained.items()}
    payload["kind"] = _payload_kind(payload)
    joblib.dump(payload, path, compress=3)
    item = {"name": name, "file": filename, "algorithm": trained["metrics"]["algorithm"],
            "roc_auc": trained["metrics"]["roc_auc"], "trained_at": trained["metrics"]["trained_at"],
            "kind": payload["kind"], "features": len(payload.get("feature_columns") or [])}
    models.append(item)
    default = reg["default"] or name
    with open(os.path.join(folder, "registry.json"), "w", encoding="utf-8") as f:
        json.dump({"models": models, "default": default}, f, indent=2)
    return item

def load_model(base_directory, name=None):
    reg = list_models(base_directory)
    name = name or reg["default"]
    item = next((m for m in reg["models"] if m["name"] == name), None)
    if not item: raise ValueError("The requested saved model was not found.")
    return joblib.load(os.path.join(model_dir(base_directory), item["file"]))

def set_default(base_directory, name):
    reg = list_models(base_directory)
    if not any(m["name"] == name for m in reg["models"]):
        raise ValueError("Model not found.")
    with open(os.path.join(model_dir(base_directory), "registry.json"), "w", encoding="utf-8") as f:
        json.dump({"models": reg["models"], "default": name}, f, indent=2)

def delete_model(base_directory, name):
    folder = model_dir(base_directory); reg = list_models(base_directory)
    item = next((m for m in reg["models"] if m["name"] == name), None)
    if not item: return
    try: os.remove(os.path.join(folder, item["file"]))
    except OSError: pass
    models = [m for m in reg["models"] if m["name"] != name]
    default = reg["default"] if reg["default"] != name else (models[0]["name"] if models else "")
    with open(os.path.join(folder, "registry.json"), "w", encoding="utf-8") as f:
        json.dump({"models": models, "default": default}, f, indent=2)


def builtin_path(base_directory):
    return os.path.join(model_dir(base_directory), BUILTIN_FILE)


def _sklearn_version():
    try:
        import sklearn
        return sklearn.__version__
    except Exception:
        return ""


def builtin_status(base_directory):
    """{"ready": bool, "algorithm", "roc_auc", "accuracy", "trained_at", ...} of the built-in model without
    loading it: ready = trained with this scikit-learn from the reference table that ships with the app."""
    path = os.path.join(model_dir(base_directory), BUILTIN_META)
    try:
        with open(path, encoding="utf-8") as f:
            meta = json.load(f)
    except Exception:
        return {"ready": False}
    try:
        ref = reference_dataset()
        ready = (os.path.isfile(builtin_path(base_directory)) and meta.get("sklearn_version") == _sklearn_version()
                 and ref is not None and meta.get("dataset_sha256") == file_sha256(ref))
    except Exception:
        ready = False
    return dict(meta, ready=bool(ready))


def _builtin_current(payload):
    """The saved built-in model still matches this scikit-learn and the shipped reference table."""
    try:
        ref = reference_dataset()
        return (payload.get("builtin") and payload.get("sklearn_version") == _sklearn_version()
                and ref is not None and payload["metrics"].get("dataset_sha256") == file_sha256(ref)
                and _payload_kind(payload) == SPOT_KIND)
    except Exception:
        return False


def builtin_model(base_directory):
    """The saved built-in model if it is up to date, else None (no training here)."""
    path = builtin_path(base_directory)
    if not os.path.isfile(path):
        return None
    try:
        payload = joblib.load(path)
    except Exception:
        return None
    return payload if _builtin_current(payload) else None


def ensure_builtin_model(base_directory, progress=None, cancel=None, retrain=False):
    """The built-in Spot Marching model - trained from the reference table when missing / out of date."""
    if not retrain:
        payload = builtin_model(base_directory)
        if payload is not None:
            if not builtin_status(base_directory).get("ready"):
                _write_builtin_meta(base_directory, payload)
            return payload
    trained = train_spot_model(progress=progress, cancel=cancel)
    trained.update(name=BUILTIN_NAME, builtin=True)
    folder = model_dir(base_directory)
    os.makedirs(folder, exist_ok=True)
    path = builtin_path(base_directory)
    tmp = path + ".tmp"
    joblib.dump(trained, tmp, compress=3)
    os.replace(tmp, path)
    _write_builtin_meta(base_directory, trained)
    return trained


def _write_builtin_meta(base_directory, trained):
    m = trained["metrics"]
    meta = {"name": BUILTIN_NAME, "algorithm": m.get("algorithm"), "roc_auc": m.get("roc_auc"),
            "accuracy": m.get("accuracy"), "balanced_accuracy": m.get("balanced_accuracy"),
            "rows": m.get("rows"), "class_counts": m.get("class_counts"), "trained_at": m.get("trained_at"),
            "validation": m.get("validation"), "dataset": m.get("dataset"),
            "dataset_sha256": m.get("dataset_sha256"), "sklearn_version": trained.get("sklearn_version")}
    try:
        with open(os.path.join(model_dir(base_directory), BUILTIN_META), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    except OSError:
        pass


def session_default(base_directory):
    """The model name chosen with set_session_default(), or "" (then the built-in arthritis model is used)."""
    if not base_directory:
        return ""
    try:
        with open(os.path.join(model_dir(base_directory), SESSION_DEFAULT_FILE), encoding="utf-8") as f:
            return str(json.load(f).get("name") or "")
    except Exception:
        return ""


def set_session_default(base_directory, name):
    """Make `name` (a model of spot_models()) the one the Predict button and 'Predict all sessions' use."""
    names = [item["name"] for item in spot_models(base_directory)["models"]]
    if name not in names:
        raise ValueError("That model can't predict a Spot Marching session.")
    folder = model_dir(base_directory)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, SESSION_DEFAULT_FILE), "w", encoding="utf-8") as f:
        json.dump({"name": name}, f, indent=2, ensure_ascii=False)


def spot_models(base_directory):
    """Models that can predict a Spot Marching session: [{"name", "builtin", "algorithm", "roc_auc", "ready"}] -
    1.3: the built-in arthritis model first, then the built-in Spot Marching model, then saved Spot Marching
    models - and the one used by default: the choice made with set_session_default(), else the arthritis model."""
    from core import arthritis_model as AM
    items = [{"name": AM.NAME, "builtin": True, "ready": True, "algorithm": AM.ALGORITHM, "roc_auc": None,
              "accuracy": None, "trained_at": None, "kind": AM.KIND, "threshold": AM.THRESHOLD,
              "inputs": len(AM.FEATURES), "rows": AM.TRAINING_ROWS}]
    status = builtin_status(base_directory) if base_directory else {"ready": False}
    items.append({"name": BUILTIN_NAME, "builtin": True, "ready": status["ready"],
                  "algorithm": status.get("algorithm") or DEFAULT_SPOT_ALGORITHM,
                  "roc_auc": status.get("roc_auc") if status["ready"] else None,
                  "accuracy": status.get("accuracy") if status["ready"] else None,
                  "trained_at": status.get("trained_at") if status["ready"] else None, "kind": SPOT_KIND})
    if base_directory:
        try:
            reg = list_models(base_directory)
        except Exception:
            reg = {"models": [], "default": ""}
        for item in reg["models"]:
            if item.get("kind") == SPOT_KIND:
                items.append(dict(item, builtin=False, ready=True))
    chosen = session_default(base_directory)
    default = chosen if chosen in [i["name"] for i in items] else AM.NAME
    return {"models": items, "default": default}


def load_spot_model(base_directory, name=None, progress=None, cancel=None):
    """(payload, name) of a model that can predict a session: `name`, else the default of spot_models()."""
    name = name or spot_models(base_directory)["default"]
    from core import arthritis_model as AM
    if name == AM.NAME:
        return AM.payload(), name
    if name == BUILTIN_NAME:
        return ensure_builtin_model(base_directory, progress=progress, cancel=cancel), name
    payload = load_model(base_directory, name)
    if _payload_kind(payload) != SPOT_KIND:
        extra = [c for c in payload.get("feature_columns") or [] if c not in set(spot_features())]
        raise ValueError(f"The model '{name}' uses inputs a session doesn't have (e.g. {', '.join(extra[:3])}), "
                         "so it can't predict a Spot Marching session.")
    return payload, name


def feature_importances(payload, top=None):
    """[(feature, importance)] of a tree model (biggest first); [] when the model has none."""
    try:
        est = payload["model"]
        clf = est.named_steps["classifier"] if hasattr(est, "named_steps") else est
        imp = getattr(clf, "feature_importances_", None)
        if imp is None and hasattr(clf, "estimator_"):
            imp = getattr(clf.estimator_, "feature_importances_", None)
        if imp is None:
            return []
        cols = list(payload["feature_columns"])
        if len(imp) != len(cols):
            return []
        pairs = sorted(zip(cols, (float(v) for v in imp)), key=lambda p: -p[1])
        return pairs[:top] if top else pairs
    except Exception:
        return []


def _is_missing(v):
    if v is None:
        return True
    try:
        return not np.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def predict_feature_row(saved_payload, feature_values):
    """Predict one session from a dict of extracted feature values.

    Exact feature compatibility is enforced; absent features are treated as NaN
    and handled only by the fitted imputer. Extra session fields are ignored.
    """
    expected = list(saved_payload["feature_columns"])
    row = {col: (np.nan if _is_missing(feature_values.get(col)) else feature_values.get(col)) for col in expected}
    X = pd.DataFrame([row], columns=expected)
    estimator = saved_payload["model"]
    probabilities = estimator.predict_proba(X)[0]
    classes = [str(x) for x in estimator.classes_]
    scores = {cls: float(prob) for cls, prob in zip(classes, probabilities)}
    positive = saved_payload.get("positive_class")
    predicted = classes[int(np.argmax(probabilities))]
    threshold = saved_payload.get("threshold")
    if threshold is not None and len(classes) == 2 and str(positive) in scores:
        # 1.3: a model trained with its own cut-off (the arthritis model: Youden's J) decides with it, not 50 %
        other = next(c for c in classes if c != str(positive))
        predicted = str(positive) if scores[str(positive)] >= float(threshold) else other
    return {
        "predicted_class": predicted,
        "probabilities": scores,
        "positive_class": positive,
        "positive_class_probability": scores.get(str(positive)),
        "threshold": None if threshold is None else float(threshold),
        "model_metrics": saved_payload.get("metrics", {}),
        "missing_features": [c for c in expected if _is_missing(feature_values.get(c))],
    }
