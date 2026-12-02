"""Settings / status bar / wheel guard (offscreen Qt)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import pytest

pytest.importorskip("PySide6")
import app_settings


def test_removed_settings_are_gone():
    for key in ("pixels_per_cm", "dynamic_duration", "dynamic_mat_height_cm"):
        assert key not in app_settings.DEFAULTS
    assert not [k for k in app_settings.DEFAULTS if k.endswith("_max_lines")]
    assert app_settings.DEFAULTS["dynamic_mat_width_cm"] == 45
    assert app_settings.DEFAULTS["dynamic_mat_length_cm"] == 135


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_wheel_does_not_change_inputs(qapp):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QComboBox, QDoubleSpinBox, QSlider, QWidget, QVBoxLayout
    from ui.widgets import WheelGuard
    root = QWidget()
    lay = QVBoxLayout(root)
    spin, combo, slider = QDoubleSpinBox(), QComboBox(), QSlider()
    spin.setRange(0, 100)
    spin.setValue(10)
    combo.addItems(["a", "b", "c"])
    slider.setRange(0, 10)
    for w in (spin, combo, slider):
        lay.addWidget(w)
    guard = WheelGuard(root).attach(root)
    for w in (spin, combo, slider):
        ev = QWheelEvent(QPointF(3, 3), QPointF(3, 3), QPoint(0, 0), QPoint(0, 120), Qt.MouseButton.NoButton,
                         Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        qapp.sendEvent(w, ev)
    assert spin.value() == 10 and combo.currentIndex() == 0 and slider.value() == 0
    assert guard is not None


def test_settings_dialog_has_no_max_lines_or_pixels_fields(qapp):
    from PySide6.QtWidgets import QLabel, QWidget
    from ui.settings_dialog import SettingsDialog

    class _Collection:
        @staticmethod
        def is_running():
            return False

    class FakeApp(QWidget):
        settings = dict(app_settings.load())
        collection = _Collection()

    dlg = SettingsDialog(FakeApp())
    texts = " ".join(w.text() for w in dlg.findChildren(QLabel)).lower()
    assert "maximum plotted lines" not in texts and "pixels per cm" not in texts and "pixels/cm" not in texts
    assert "mat length" in texts
    dlg.close()


def test_status_bar_live_chip(qapp):
    from ui.main_window import StatusBar
    bar = StatusBar()
    bar.set_live("Postural started · Eyes open · 24 s remaining", "accent")
    assert bar.live.text().startswith("Postural started") and not bar.live.isHidden()
    bar.set_live("")
    assert bar.live.isHidden()
