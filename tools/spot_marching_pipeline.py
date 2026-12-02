"""
tools/spot_marching_pipeline.py  -  v38.16 Spot Marching Predictor pipeline, without the window

The same steps as a session's Predict button and Settings -> Predictor, from a command prompt:

    python tools/spot_marching_pipeline.py train
        train the built-in Spot Marching model from Predictor_Reference_Data/extracted_all_combined_metrics.csv
        and print its cross-validation (add --csv TABLE to use another table, --name NAME to save it as a named
        model in the registry instead, --algorithm "Gradient Boosting" for another algorithm)

    python tools/spot_marching_pipeline.py features SESSION [--process] [--out FEATURES.csv]
        the 42 report numbers of one Spot Marching session folder

    python tools/spot_marching_pipeline.py predict SESSION [SESSION ...] [--model NAME] [--process]
        predict sessions; each result is saved with its session (predictor_result.json) and added to
        <data folder>/Predictor/Predictions/session_predictions.csv - exactly like the Predict button

    python tools/spot_marching_pipeline.py predict-all [--model NAME] [--process] [--out RESULTS.csv]
        every Spot Marching session of the data folder

    python tools/spot_marching_pipeline.py models
        the models that can predict a session

SESSION = a session folder, e.g. "D:\\Data\\Ashwin Prabhu\\Spot_Marching_Analysis\\10-10-2026_16-41"
--data DATA_FOLDER overrides Settings -> General -> data folder (where the models are kept).
--process processes a session that has only its raw recording first (as Data Processing -> Process); the
processed data is removed again afterwards unless you add --keep-processed.

Run it with the app's Python (the one the desktop shortcut uses), from the app folder.
"""
import argparse
import contextlib
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


def _settings():
    import app_settings
    app_settings.load()
    return app_settings


def _data_folder(args):
    app_settings = _settings()
    folder = args.data or app_settings.resolve_directory(app_settings.get("base_directory", ""))
    if not folder or not os.path.isdir(folder):
        sys.exit(f"The data folder was not found: {folder!r} - pass --data DATA_FOLDER.")
    return os.path.abspath(folder)


_OUT = [None]          # where the progress bar writes (the real console while processing is quieted)


def _bar(done, total, text=""):
    out = _OUT[0] or sys.stdout
    width = 30
    frac = (done / total) if total else 0.0
    out.write(f"\r  [{'#' * int(width * frac):<{width}}] {100 * frac:5.1f} %  {text[:60]:<60}")
    if total and done >= total:
        out.write("\n")
    out.flush()


@contextlib.contextmanager
def _quiet(enabled=True):
    """Hide the processing step's own per-frame messages (its worker processes' too); the bar still shows."""
    if not enabled:
        yield
        return
    sys.stdout.flush()
    try:
        saved = os.dup(1)
        null = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        yield
        return
    os.dup2(null, 1)
    os.close(null)
    real = os.fdopen(os.dup(saved), "w", encoding=sys.stdout.encoding or "utf-8", errors="replace")
    _OUT[0] = real
    try:
        yield
    finally:
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os.dup2(saved, 1)
        os.close(saved)
        _OUT[0] = None
        real.close()


def _metrics_lines(m):
    auc = "–" if m.get("roc_auc") is None else f"{m['roc_auc']:.3f}"
    return [f"  algorithm         {m.get('algorithm')}",
            f"  training rows     {m.get('rows')}  {m.get('class_counts')}",
            f"  inputs            {m.get('feature_count')} ({m.get('feature_schema')})",
            f"  validation        {m.get('validation')}",
            f"  ROC-AUC           {auc}",
            f"  accuracy          {m.get('accuracy', 0):.3f}   balanced {m.get('balanced_accuracy', 0):.3f}",
            f"  confusion matrix  {m.get('confusion_matrix')} (rows/cols: {m.get('classes')})"]


def cmd_train(args):
    from core import predictor as PRD
    data = _data_folder(args)
    t0 = time.time()
    if args.name:
        trained = PRD.train_spot_model(args.csv, algorithm=args.algorithm, progress=_bar)
        item = PRD.save_model(data, trained, args.name)
        print(f"Saved '{item['name']}' in {PRD.model_dir(data)} (kind: {item['kind']}).")
    else:
        if args.csv:
            sys.exit("--csv needs --name: the built-in model always uses the reference table that ships with the app.")
        trained = PRD.ensure_builtin_model(data, progress=_bar, retrain=True)
        if args.algorithm != PRD.DEFAULT_SPOT_ALGORITHM:
            print("(the built-in model always uses Random Forest - use --name to save another algorithm)")
        print(f"Built-in model '{PRD.BUILTIN_NAME}' saved in {PRD.builtin_path(data)}")
    print("\n".join(_metrics_lines(trained["metrics"])))
    print(f"  ({time.time() - t0:.1f} s)")


def _maybe_cleanup(path, was_processed, args):
    if was_processed or args.keep_processed:
        return
    from core import processing as PR
    try:
        PR.delete_processed(path, "spot_marching")
        print("  processed data removed again (--keep-processed keeps it)")
    except Exception as exc:
        print(f"  (processed data kept: {exc})")


def cmd_features(args):
    from core import spot_features as SF
    _settings()
    path = os.path.abspath(args.session)
    was = not SF.needs_processing(path)
    with _quiet(args.process and not was):
        res = SF.extract(path, process_if_needed=args.process, progress=_bar)
    print(f"{res['subject']} · {res['session']}  (weight {res['weight_kg']} kg, shoe size {res['shoe_size']})")
    for name in SF.FEATURES:
        v = res["features"][name]
        print(f"  {name:48s} {'–' if v is None else v}")
    if res["missing"]:
        print(f"Missing: {', '.join(res['missing'])}")
    for note in res["notes"]:
        print(f"Note: {note}")
    if args.out:
        import csv
        with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["Session_Path", "Name"] + list(SF.FEATURES))
            w.writerow([path, res["subject"]] + [res["features"][n] for n in SF.FEATURES])
        print(f"Saved {args.out}")
    if args.process:
        _maybe_cleanup(path, was, args)


def _print_result(r):
    p, m = r["prediction"], r["model"]
    probs = ", ".join(f"{k} {100 * v:.1f} %" for k, v in sorted(p["probabilities"].items(), key=lambda kv: -kv[1]))
    print(f"  {r['session']['subject']} · {r['session']['folder']}: {p['predicted_class']}  ({probs})")
    if r.get("missing_features"):
        print(f"    filled in with the training median: {', '.join(r['missing_features'])}")
    print(f"    model: {m['name']} ({m['algorithm']}; cross-validated accuracy {100 * (m.get('accuracy') or 0):.0f} %, "
          f"ROC-AUC {m.get('roc_auc') or 0:.2f}) - a screening estimate, not a diagnosis")


def cmd_predict(args):
    from core import predictor as PRD
    from core import session_predictor as SP
    from core import spot_features as SF
    data = _data_folder(args)
    model = PRD.load_spot_model(data, args.model, progress=_bar)
    print(f"Model: {model[1]}")
    failed = 0
    for session in args.sessions:
        path = os.path.abspath(session)
        try:
            was = not SF.needs_processing(path)
            with _quiet(args.process and not was):
                r = SP.predict_session(path, data, process_if_needed=args.process,
                                       progress=_bar if args.process and not was else None, model=model)
            _print_result(r)
            if args.process:
                _maybe_cleanup(path, was, args)
        except Exception as exc:
            failed += 1
            print(f"  {path}: could not be predicted - {exc}")
    print(f"Results saved with each session and in {SP.predictions_dir(data)}")
    return 1 if failed else 0


def cmd_predict_all(args):
    from core import session_predictor as SP
    from core import spot_features as SF
    data = _data_folder(args)
    refs = SP.spot_sessions(data)
    print(f"{len(refs)} Spot Marching session(s) in {data}")
    before = {r.path: not SF.needs_processing(r.path) for r in refs}
    with _quiet(args.process):
        res = SP.predict_sessions(data, model_name=args.model, paths=[r.path for r in refs],
                                  process_if_needed=args.process, progress=_bar, csv_path=args.out)
    for row in res["rows"]:
        print(f"  {row['Subject']} · {row['Session']}: {row['Predicted_Class']} "
              f"(P({row['Positive_Class']}) = {100 * float(row['Positive_Class_Probability'] or 0):.1f} %)")
    for path, reason in res["skipped"]:
        print(f"  skipped {os.path.relpath(path, data)}: {reason} (add --process)")
    for path, reason in res["failed"]:
        print(f"  FAILED {os.path.relpath(path, data)}: {reason}")
    if args.process and not args.keep_processed:
        for path, was in before.items():
            if not was:
                _maybe_cleanup(path, was, args)
    print(f"Model {res['model']}: {res['done']} predicted, {len(res['skipped'])} skipped, {len(res['failed'])} failed.")
    if res["csv"]:
        print(f"Results: {res['csv']}")
    return 1 if res["failed"] else 0


def cmd_models(args):
    from core import predictor as PRD
    data = _data_folder(args)
    info = PRD.spot_models(data)
    for item in info["models"]:
        state = "ready" if item.get("ready") else "trained on first use"
        auc = item.get("roc_auc")
        print(f"  {'*' if item['name'] == info['default'] else ' '} {item['name']} - {item.get('algorithm')}, "
              f"{state}" + (f", ROC-AUC {auc:.3f}" if auc is not None else ""))
    print("  (* = used when no --model is given)")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Spot Marching Predictor pipeline (Plantar Analysis v38.16)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", help="data folder (default: Settings -> General -> data folder)")
    sub = ap.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", parents=[common], help="train the Spot Marching model and show its cross-validation")
    t.add_argument("--csv", help="training table (default: the reference data that ships with the app)")
    t.add_argument("--name", help="save as a named model in the registry instead of the built-in model")
    t.add_argument("--algorithm", default="Random Forest",
                   help="Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, SVM (RBF), XGBoost")
    f = sub.add_parser("features", parents=[common], help="the 42 report numbers of one session")
    f.add_argument("session")
    f.add_argument("--process", action="store_true", help="process the session first when it has only raw data")
    f.add_argument("--keep-processed", action="store_true")
    f.add_argument("--out", help="also write them to this CSV")
    p = sub.add_parser("predict", parents=[common], help="predict one or more sessions")
    p.add_argument("sessions", nargs="+")
    p.add_argument("--model", help="model name (default: the default Spot Marching model)")
    p.add_argument("--process", action="store_true", help="process sessions that have only raw data first")
    p.add_argument("--keep-processed", action="store_true")
    a = sub.add_parser("predict-all", parents=[common], help="predict every Spot Marching session of the data folder")
    a.add_argument("--model")
    a.add_argument("--process", action="store_true")
    a.add_argument("--keep-processed", action="store_true")
    a.add_argument("--out", help="results CSV (default: <data>/Predictor/Predictions/session_predictions_<time>.csv)")
    sub.add_parser("models", parents=[common], help="the models that can predict a session")
    args = ap.parse_args(argv)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    handler = {"train": cmd_train, "features": cmd_features, "predict": cmd_predict, "predict-all": cmd_predict_all,
               "models": cmd_models}[args.command]
    return handler(args) or 0


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()                      # processing uses worker processes (core/parallel.py)
    sys.exit(main())
