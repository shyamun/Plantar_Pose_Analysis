"""
ui/predict_control.py  -  v38.17 session header: Predict

Beside "Open folder" of a Spot Marching session:

    [ Patient · 80.2 % confidence ]  [ Predict ]

Predict gives two things only - the group (Healthy or Patient, whichever the model finds stronger) and its
confidence (the model's probability for that group). It uses the default Spot Marching model (Settings ->
Predictor; the built-in one, trained from Predictor_Reference_Data on first use, when no saved model is a Spot
Marching model). The result is saved with the session (predictor_result.json), so it is shown again whenever
the session is opened; Predict runs it again (e.g. after choosing another default model).

How the prediction is made: core/session_predictor.py (the 42 numbers of the session's Spot Marching report ->
the model). Only Spot Marching sessions have the button; it works once the session's processed data is shown.

1.3: the default model is the built-in arthritis model (Healthy / Arthritis). It decides with its own cut-off,
so its badge shows the probability of arthritis and not a "confidence":

    [ Arthritis · P(arthritis) 61.2 % ]      [ Healthy · P(arthritis) 18.4 % ]

The tooltip gives the cut-off, the inputs that moved the score most and any input filled in with the training
median (for example a session without its Postural test, or without age / height / weight).
"""
import datetime
import os

from PySide6.QtWidgets import QHBoxLayout, QMessageBox, QWidget

from core import session_predictor as SP
from ui import workers
from ui.widgets import badge, button, set_badge

IDLE_TEXT = "  Predict"


def _when(iso):
    try:
        return datetime.datetime.fromisoformat(str(iso)).strftime("%d/%m/%Y %H:%M")
    except (TypeError, ValueError):
        return str(iso or "")


def _plain(message):
    """"ValueError: text" / "core.spot_features.NotProcessed: text" -> "text"."""
    head, sep, rest = str(message).partition(": ")
    if sep and " " not in head and (head.endswith(("Error", "Exception", "NotProcessed")) or "." in head):
        return rest
    return str(message)


def summary(result):
    """(group, confidence 0..1, badge kind) of a saved / new prediction."""
    p = result.get("prediction") or {}
    group = p.get("predicted_class") or "–"
    conf = (p.get("probabilities") or {}).get(group)
    kind = "warning" if group == p.get("positive_class") else "success"
    return group, conf, kind


def badge_text(result):
    """The text of the result badge. A model with its own cut-off (1.3: the arthritis model) shows the
    probability of its positive class; the others the probability of the group they chose ("confidence")."""
    p = result.get("prediction") or {}
    group, conf, _kind = summary(result)
    positive, pp = p.get("positive_class"), p.get("positive_class_probability")
    if p.get("threshold") is not None and positive and pp is not None:
        return f"{group} · P({str(positive).lower()}) {pp * 100:.1f} %"
    return f"{group} · {conf * 100:.1f} % confidence" if conf is not None else group


class PredictControl(QWidget):
    def __init__(self, page):
        super().__init__()
        self.page = page
        self.path = None              # the Spot Marching session shown (None: another kind / no session)
        self._available = False       # its processed data is shown (as for Print report)
        self._running = None          # the session being predicted
        self._task = None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(10)
        self.result = badge("", "neutral")
        self.result.setVisible(False)
        lay.addWidget(self.result)
        self.button = button(IDLE_TEXT, icon="brain-circuit", icon_size=15)
        self.button.clicked.connect(self.predict)
        lay.addWidget(self.button)
        self.setVisible(False)

    # ------------------------------------------------------------ state
    def set_session(self, ref):
        path = ref.path if ref is not None and getattr(ref, "kind", None) == "spot_marching" else None
        self.path = path
        self.setVisible(path is not None)
        if path is not None and path == self._running:
            self.result.setVisible(False)                    # its prediction is still running
            self.button.setText("  Predicting…")
        else:
            self.show_result(SP.load_result(path) if path else None)
        self._update_button()

    def set_available(self, available):
        self._available = bool(available)
        self._update_button()

    def _update_button(self):
        running_here = self._running is not None and self._running == self.path
        if not running_here:
            self.button.setText(IDLE_TEXT)
        self.button.setEnabled(bool(self.path) and self._available and self._running is None)
        if running_here:
            tip = "Predicting this session…"
        elif self._running is not None:
            tip = "Another session is being predicted – one at a time."
        elif not self._available:
            tip = "Process this session first (Data Processing), then predict it."
        else:
            tip = "Predict this session with the default model (Settings → Predictor)"
        self.button.setToolTip(tip)

    def show_result(self, result):
        if not result:
            self.result.setVisible(False)
            return
        group, conf, kind = summary(result)
        set_badge(self.result, badge_text(result), kind)
        pred = result.get("prediction") or {}
        probs = pred.get("probabilities") or {}
        m = result.get("model") or {}
        lines = [" · ".join(f"{k} {v * 100:.1f} %" for k, v in sorted(probs.items(), key=lambda kv: -kv[1]))]
        if pred.get("threshold") is not None:
            lines.append(f"{pred.get('positive_class')} from {pred['threshold'] * 100:.1f} % (the model's cut-off)")
        lines.append(f"Model: {m.get('name')} ({m.get('algorithm')}) · predicted {_when(result.get('created'))}")
        if m.get("kind") == "arthritis_report":
            if result.get("top_features"):
                pushed = ", ".join(f"{name} {value:+.2f}" for name, value in result["top_features"][:4])
                lines.append(f"Biggest effects on the score: {pushed}")
            lines.append("A screening estimate, not a diagnosis. Its accuracy has not been checked in this app "
                         "(no validation results came with the model); age and BMI weigh most.")
        missing = result.get("missing_features") or []
        if missing:
            lines.append(f"Filled in with the training median: {', '.join(missing)}")
        self.result.setToolTip("\n".join(lines))
        self.result.setVisible(True)

    # ------------------------------------------------------------ predict
    def _base(self):
        base = getattr(self.page, "base_directory", "") or ""
        if not base:
            try:
                import app_settings
                base = app_settings.resolve_directory(app_settings.get("base_directory", "")) or ""
            except Exception:
                base = ""
        return base

    def _spot_data(self, path):
        view = getattr(self.page, "spot_view", None)
        if view is not None and getattr(view, "path", None) == path:
            return getattr(view, "data", None)
        return None

    def predict(self):
        path = self.path
        if not path or self._running is not None:
            return
        base = self._base()
        if not base or not os.path.isdir(base):
            QMessageBox.warning(self, "Predict", "The data folder (Settings → General) was not found, so the model "
                                                 "can't be stored there. Check the data folder first.")
            return
        self._running = path
        self.result.setVisible(False)
        self.button.setText("  Predicting…")
        self._update_button()

        def progress(done, total, text):
            if self._running == self.path and text and "Training" in text:
                self.button.setText("  Training the model…")

        def done(result):
            self._running = None
            self._update_button()
            if self.path == path:
                self.show_result(result)
            app = getattr(self.page, "app", None)                 # 1.1: predictor_result.json goes to Drive too
            if app is not None and hasattr(app, "sync_cloud_session"):
                app.sync_cloud_session(path, "prediction")
            who = (result.get("session") or {}).get("subject") or "Session"
            self._toast(f"{who}: {badge_text(result).replace(' · ', ' – ', 1)}", "success")

        def failed(message):
            self._running = None
            self._update_button()
            if self.path == path:
                self.show_result(SP.load_result(path))
            message = str(message)
            QMessageBox.warning(self, "Prediction failed",
                                f"This session could not be predicted.\n\n{_plain(message)}"
                                + ("\n\nProcess it in Data Processing first." if "NotProcessed" in message else ""))

        self._task = workers.run_task(SP.predict_session, path, base, spot=self._spot_data(path),
                                      on_done=done, on_error=failed, on_progress=progress, owner=self)

    def _toast(self, text, kind="success"):
        app = getattr(self.page, "app", None)
        toast = getattr(app, "toast", None)
        if callable(toast):
            try:
                toast(text, kind, duration=3500)
            except Exception:
                pass
