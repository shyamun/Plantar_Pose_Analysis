"""
core/session_predictor.py  -  v38.16 Spot Marching session prediction

    predict_session(path, base)   the 42 features of the session (core/spot_features: the numbers its Spot
                                  Marching report prints) -> a Spot Marching model (core/predictor) -> the result,
                                  saved as <session>/predictor_result.json and added as one row to
                                  <data folder>/Predictor/Predictions/session_predictions.csv
    load_result(path)             the saved result of a session (None without one)
    delete_result(path)           remove it (the row in session_predictions.csv stays - it is a log)
    spot_sessions(base)           every Spot Marching session folder of the data folder
    predict_sessions(base, ...)   many sessions at once -> one CSV (Settings -> Predictor, the pipeline script)

predictor_result.json is not processed data: "Delete processed data" keeps it (core/processing only removes
the files it knows), so a prediction stays with its session like a printed report. It names the model, its
validation and every input, so it can always be checked or made again.

The classes are the training table's Group labels (Healthy / Patient). A probability is the model's estimate
from 273 reports of mixed conditions; it is a screening signal for the clinician, not a diagnosis.

1.3: the default model is the built-in arthritis model (core/arthritis_model.py, Healthy / Arthritis). Its 38
inputs come from the same report numbers (core/arthritis_features.py) and are saved as "model_features"; its
decision uses its cut-off ("threshold" in the prediction). Its predictions are logged in
session_predictions_arthritis.csv, the Spot Marching models' in session_predictions.csv.
"""

import csv
import datetime
import json
import math
import os

from core import predictor as PRD
from core import sessions as S
from core import spot_features as SF

RESULT_FILE = "predictor_result.json"
LOG_FILE = "session_predictions.csv"
ARTHRITIS_LOG_FILE = "session_predictions_arthritis.csv"     # 1.3: rows of the built-in arthritis model
RESULT_VERSION = 2                                           # 1.3: + model_features, threshold, model kind


def _now():
    return datetime.datetime.now().isoformat(timespec="seconds")


def _clean(obj):
    """JSON-safe copy (numpy numbers -> float, NaN -> None)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return obj
    try:
        f = float(obj)
    except (TypeError, ValueError):
        return str(obj)
    return f if math.isfinite(f) else None


def result_path(session_path):
    return os.path.join(str(session_path), RESULT_FILE)


def load_result(session_path):
    try:
        with open(result_path(session_path), "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) and data.get("prediction") else None
    except (OSError, ValueError):
        return None


def delete_result(session_path):
    try:
        os.remove(result_path(session_path))
        return True
    except OSError:
        return False


def _write_result(session_path, result):
    path = result_path(session_path)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return path


def predictions_dir(base_directory):
    return os.path.join(base_directory, "Predictor", "Predictions")


LOG_HEAD = ["Predicted_At", "Subject", "Session", "Session_Path", "Model", "Algorithm", "Predicted_Class",
            "Positive_Class", "Positive_Class_Probability", "Probabilities", "Missing_Features"]


def _is_arthritis(result_or_payload):
    from core import arthritis_model as AM
    model = result_or_payload.get("model") if isinstance(result_or_payload.get("model"), dict) else result_or_payload
    return (model or {}).get("kind") == AM.KIND


def log_head(arthritis=False):
    """The columns of a prediction CSV: identification, prediction, then the model's inputs."""
    from core import arthritis_model as AM
    return LOG_HEAD + (list(AM.FEATURES) if arthritis else list(SF.FEATURES))


def result_row(result):
    """One CSV row (dict) of a result: identification, prediction, then the 42 features (and, 1.3, the inputs of
    the model that was used)."""
    s, m, p = result["session"], result["model"], result["prediction"]
    row = {"Predicted_At": result.get("created"), "Subject": s.get("subject"), "Session": s.get("folder"),
           "Session_Path": s.get("path"), "Model": m.get("name"), "Algorithm": m.get("algorithm"),
           "Predicted_Class": p.get("predicted_class"), "Positive_Class": p.get("positive_class"),
           "Positive_Class_Probability": p.get("positive_class_probability"),
           "Probabilities": json.dumps(p.get("probabilities") or {}),
           "Missing_Features": len(result.get("missing_features") or [])}
    for name in SF.FEATURES:
        row[name] = (result.get("features") or {}).get(name)
    for name, value in (result.get("model_features") or {}).items():
        row.setdefault(name, value)
    return row


def write_rows_csv(path, rows, head=None):
    """Write result rows (result_row) to a new CSV (UTF-8 with BOM so Excel shows ² and · correctly)."""
    head = head or log_head()
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=head, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    return path


def _append_log(base_directory, result):
    folder = predictions_dir(base_directory)
    os.makedirs(folder, exist_ok=True)
    arthritis = _is_arthritis(result)
    path = os.path.join(folder, ARTHRITIS_LOG_FILE if arthritis else LOG_FILE)
    head = log_head(arthritis)
    new = not os.path.isfile(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as f:
        w = csv.DictWriter(f, fieldnames=head, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(result_row(result))
    return path


def model_summary(payload, name):
    m = payload.get("metrics") or {}
    return {"name": name, "builtin": bool(payload.get("builtin")), "kind": payload.get("kind"),
            "threshold": payload.get("threshold"), "algorithm": m.get("algorithm"),
            "trained_at": m.get("trained_at"), "dataset": m.get("dataset"), "rows": m.get("rows"),
            "class_counts": m.get("class_counts"), "classes": m.get("classes"),
            "positive_class": payload.get("positive_class"), "roc_auc": m.get("roc_auc"),
            "accuracy": m.get("accuracy"), "balanced_accuracy": m.get("balanced_accuracy"),
            "validation": m.get("validation"), "inputs": len(payload.get("feature_columns") or []),
            "sklearn_version": payload.get("sklearn_version") or m.get("sklearn_version")}


def predict_session(session_path, base_directory, model_name=None, spot=None, process_if_needed=False,
                    progress=None, cancel=None, save=True, model=None):
    """Predict one Spot Marching session. Returns the result dict (also saved when save=True).

    spot              the session's analysis when the caller has it (Data Retrieval has loaded it already)
    process_if_needed process a session that has only its raw recording first (the pipeline script);
                      the Predict button never needs it - it works on sessions whose processed data is shown
    progress          progress(done, total, text), total = 1000
    model             (payload, name) already loaded (predict_sessions loads the model once for the batch)
    """
    def step(fraction, text):
        if progress:
            try:
                progress(int(max(0.0, min(1.0, fraction)) * 1000), 1000, text)
            except Exception:
                pass

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise RuntimeError("Prediction cancelled.")

    session_path = os.path.abspath(str(session_path))
    step(0.02, "Reading the session…")

    def processing_progress(done, total, text=""):
        step(0.02 + 0.75 * (float(done) / float(total) if total else 0.0), f"Processing · {text}" if text else
             "Processing the session…")

    ext = SF.extract(session_path, spot=spot, process_if_needed=process_if_needed,
                     progress=processing_progress, cancel=cancel)
    check_cancel()
    step(0.8, "Loading the model…")

    def training_progress(done, total, text=""):
        step(0.8 + 0.15 * (float(done) / float(total) if total else 0.0),
             "Training the Spot Marching model from the reference data (first time only)…")

    payload, name = model or PRD.load_spot_model(base_directory, model_name, progress=training_progress,
                                                 cancel=cancel)
    check_cancel()
    step(0.96, "Predicting…")
    values = dict(ext["features"])
    values.update(ext.get("report_features") or {})          # 1.3: the arthritis model's 38 inputs
    pred = PRD.predict_feature_row(payload, values)
    inputs = list(payload["feature_columns"])
    if _is_arthritis(payload):
        from core import arthritis_model as AM
        top = [[n, v] for n, v in AM.contributions(values)[:8]]
    else:
        top = [[n, v] for n, v in PRD.feature_importances(payload, top=8)]
    info = S.read_session_info(session_path)
    result = _clean({
        "version": RESULT_VERSION,
        "created": _now(),
        "app_version": PRD.APP_VERSION,
        "session": {"path": session_path, "folder": os.path.basename(session_path),
                    "subject": ext.get("subject") or info.get("name"),
                    "patient_folder": os.path.basename(os.path.dirname(os.path.dirname(session_path))),
                    "weight_kg": ext.get("weight_kg"), "height_cm": info.get("height_cm"),
                    "shoe_size": ext.get("shoe_size"), "insole_cm2": ext.get("insole_cm2")},
        "model": model_summary(payload, name),
        "prediction": {"predicted_class": pred["predicted_class"], "probabilities": pred["probabilities"],
                       "positive_class": pred["positive_class"],
                       "positive_class_probability": pred["positive_class_probability"],
                       "threshold": pred.get("threshold")},
        "features": ext["features"],
        "model_features": {name: values.get(name) for name in inputs},
        "model_inputs": inputs,
        "missing_features": pred["missing_features"],
        "notes": ext.get("notes") or [],
        "extraction": {"area_threshold_adc": ext.get("area_threshold"), "contact_from": ext.get("contact_from"),
                       "distance_frame": ext.get("distance_frame"), "valid_angle_frames": ext.get("angle_n"),
                       "baseline_source": ext.get("baseline_source"),
                       "analysis_version": ext.get("analysis_version"), "processed_now": ext.get("processed_now")},
        "top_features": top,
    })
    if save:
        _write_result(session_path, result)
        if base_directory:
            try:
                _append_log(base_directory, result)
            except OSError:
                pass
    step(1.0, "Done")
    return result


def spot_sessions(base_directory):
    """[SessionRef] of every Spot Marching session in the data folder (patients A-Z, newest first)."""
    out = []
    for patient in S.scan_data_folder(base_directory) or []:
        for refs in patient.analyses.values():
            out += [r for r in refs if r.kind == "spot_marching"]
    return out


def predict_sessions(base_directory, model_name=None, paths=None, process_if_needed=False, progress=None,
                     cancel=None, csv_path=None):
    """Predict many sessions (all Spot Marching sessions of the data folder by default).

    A session without processed data is skipped (or processed first with process_if_needed). Every result
    is saved with its session; one CSV with a row per predicted session is written (csv_path, default
    <data>/Predictor/Predictions/session_predictions_<time>.csv). Returns {"rows", "csv", "done", "skipped",
    "failed": [(path, reason)]}.
    """
    if paths is None:
        paths = [r.path for r in spot_sessions(base_directory)]
    model = PRD.load_spot_model(base_directory, model_name)
    done, skipped, failed, rows = 0, [], [], []
    total = max(1, len(paths))
    for i, path in enumerate(paths):
        if cancel is not None and cancel.is_set():
            break
        if progress:
            try:
                progress(i, total, f"Session {i + 1} of {len(paths)}: {os.path.basename(path)}")
            except Exception:
                pass
        try:
            if not process_if_needed and SF.needs_processing(path):
                skipped.append((path, SF.processed_state(path)[1]))
                continue
            result = predict_session(path, base_directory, process_if_needed=process_if_needed, cancel=cancel,
                                     model=model)
            rows.append(result_row(result))
            done += 1
        except Exception as exc:          # one bad session must not stop the batch
            failed.append((path, str(exc)))
    out = None
    if rows:
        if csv_path is None:
            folder = predictions_dir(base_directory)
            os.makedirs(folder, exist_ok=True)
            csv_path = os.path.join(folder, f"session_predictions_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv")
        out = write_rows_csv(csv_path, rows, head=log_head(_is_arthritis(model[0])))
    if progress:
        try:
            progress(total, total, "Done")
        except Exception:
            pass
    return {"rows": rows, "csv": out, "done": done, "skipped": skipped, "failed": failed, "model": model[1],
            "cancelled": bool(cancel is not None and cancel.is_set()), "sessions": len(paths)}
