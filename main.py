"""
main.py - Plantar Pose Analysis (entry point)

    python main.py            (or double-click the desktop shortcut /
                               PlantarPoseAnalysis.pyw / the built .exe)

Plantar Analysis Framework v38.11 (pressure mat) merged with Gait Pose Studio (OpenPose BODY_25):
one app that records the mat and the front / side cameras together and analyses both. It is a
separate app - its own shortcut, taskbar identity, settings and log folder (see app_info.py) - and
never replaces an installed Plantar Analysis.

A splash screen appears immediately while the scientific libraries load,
then the main window opens (maximised the first time, afterwards where you
left it).

    Ctrl+1 / 2 / 3 / 4   Data Collection / Data Retrieval / Data Processing / Pose Analysis
    F5                   refresh the session list of the page you are on
    Ctrl+,               Settings
    Ctrl+P               print report for the selected session
"""

import importlib.util
import os
import sys
import threading
import traceback



def _base_dir():
    if getattr(sys, "frozen", False):
        return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(sys.executable)))
    return os.path.dirname(os.path.abspath(__file__))


BASE_DIR = _base_dir()
ASSETS = os.path.join(BASE_DIR, "assets")
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from app_info import APP_ID, APP_NAME, APP_SUBTITLE, DATA_DIR_NAME  # noqa: E402  (needs BASE_DIR on the path)

# Plantar Pose Analysis: Windows webcams through Media Foundation open seconds faster without its hardware
# transforms (must be set before OpenCV is imported). DirectShow is tried first anyway (core/camera.py).
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")


def _user_data_dir():
    root = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".local", "share")
    path = os.path.join(root, DATA_DIR_NAME)
    os.makedirs(path, exist_ok=True)
    return path


def _setup_logging():
    """No console when started from the desktop: send print()/errors to a log file."""
    log_dir = os.path.join(_user_data_dir(), "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, "app.log")
    try:
        if os.path.isfile(log_path) and os.path.getsize(log_path) > 5 * 1024 * 1024:
            os.replace(log_path, log_path + ".1")
    except OSError:
        pass
    if sys.stdout is None or sys.stderr is None or not sys.stdout.isatty():
        try:
            stream = open(log_path, "a", encoding="utf-8", buffering=1)
            if sys.stdout is None or not getattr(sys.stdout, "isatty", lambda: False)():
                sys.stdout = stream
            if sys.stderr is None or not getattr(sys.stderr, "isatty", lambda: False)():
                sys.stderr = stream
        except OSError:
            pass
    return log_path


def _windows_identity():
    # From source (pythonw.exe) Windows would group the window under Python and show
    # Python's icon in the taskbar; an own AppUserModelID gives it the app's icon.
    # The built .exe already has its own identity + icon, and leaving it alone keeps
    # "Pin to taskbar" working on it.
    if sys.platform == "win32" and not getattr(sys, "frozen", False):
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except Exception:
            pass


# ============================================================
# SPLASH
# ============================================================

def _make_splash():
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath
    from PySide6.QtWidgets import QWidget

    from ui import icons, theme

    class Splash(QWidget):
        def __init__(self):
            super().__init__(None, Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint |
                             Qt.WindowType.WindowStaysOnTopHint)
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
            self.setFixedSize(460, 250)
            self.message = "Starting…"
            self.fraction = 0.0
            self.logo = icons.logo_pixmap(64)

        def set(self, message, fraction):
            self.message, self.fraction = message, fraction
            self.repaint()

        def paintEvent(self, e):
            m = theme.manager()
            t = m.t
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            r = QRectF(8, 8, self.width() - 16, self.height() - 16)
            path = QPainterPath()
            path.addRoundedRect(r, 18, 18)
            p.fillPath(path, QColor(t.card))
            p.setPen(QColor(t.border2))
            p.drawPath(path)
            p.drawPixmap(int(r.left() + 30), int(r.top() + 34), self.logo)
            f = QFont(theme.UI_FONT_FAMILY or self.font().family())
            f.setPointSizeF(17)
            f.setWeight(QFont.Weight.Bold)
            p.setFont(f)
            p.setPen(QColor(t.text))
            p.drawText(QRectF(r.left() + 110, r.top() + 34, 320, 32), Qt.AlignmentFlag.AlignVCenter, APP_NAME)
            f.setPointSizeF(9.5)
            f.setWeight(QFont.Weight.Normal)
            p.setFont(f)
            p.setPen(QColor(t.text2))
            p.drawText(QRectF(r.left() + 110, r.top() + 64, 320, 24), Qt.AlignmentFlag.AlignVCenter,
                       APP_SUBTITLE)
            bar = QRectF(r.left() + 30, r.bottom() - 58, r.width() - 60, 6)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(t.track))
            p.drawRoundedRect(bar, 3, 3)
            p.setBrush(QColor(m.accent))
            p.drawRoundedRect(QRectF(bar.left(), bar.top(), max(6.0, bar.width() * self.fraction), bar.height()), 3, 3)
            f.setPointSizeF(8.75)
            p.setFont(f)
            p.setPen(QColor(t.muted))
            p.drawText(QRectF(r.left() + 30, r.bottom() - 44, r.width() - 60, 24), Qt.AlignmentFlag.AlignVCenter,
                       self.message)
            p.end()

    return Splash()


# ============================================================
# ERRORS
# ============================================================

def _install_excepthook(log_path):
    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            sys.stderr.write(text)
            sys.stderr.flush()
        except Exception:
            pass
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            if QApplication.instance() is not None and threading.current_thread() is threading.main_thread():
                box = QMessageBox()
                box.setIcon(QMessageBox.Icon.Warning)
                box.setWindowTitle(APP_NAME)
                box.setText("Something unexpected went wrong, but the app is still running.")
                box.setInformativeText(f"{exc_type.__name__}: {exc}\n\nDetails were written to:\n{log_path}")
                box.setDetailedText(text)
                box.exec()
        except Exception:
            pass

    sys.excepthook = hook

    def thread_hook(args):
        hook(args.exc_type, args.exc_value, args.exc_traceback)

    threading.excepthook = thread_hook


# ============================================================
# MAIN
# ============================================================

def _check_dependencies():
    missing = []
    for module, package in (("PySide6", "PySide6"), ("numpy", "numpy"), ("cv2", "opencv-python"),
                            ("matplotlib", "matplotlib"), ("scipy", "scipy"), ("pandas", "pandas"),
                            ("openpyxl", "openpyxl"), ("PIL", "pillow"), ("serial", "pyserial"),
                            ("reportlab", "reportlab"), ("sklearn", "scikit-learn"), ("joblib", "joblib")):
        try:
            found = importlib.util.find_spec(module) is not None    # no import -> splash stays instant
        except (ImportError, ValueError):
            found = False
        if not found:
            missing.append(package)
    if not missing:
        return True
    text = ("Some Python packages are missing:\n\n    " + ", ".join(missing) +
            "\n\nInstall them once with:\n\n    python -m pip install -r requirements.txt\n\n"
            "(or run create_desktop_shortcut.py, which does this for you)")
    try:
        sys.__stderr__.write(text + "\n")
    except Exception:
        pass
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, text, APP_NAME, 0x30)
        except Exception:
            pass
    return False


def main(on_ready=None):
    log_path = _setup_logging()
    _windows_identity()
    if not _check_dependencies():
        return 1

    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtWidgets import QApplication

    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName(DATA_DIR_NAME)

    try:
        window = _start(app)
    except Exception:
        _startup_failed(log_path)
        return 1

    _install_excepthook(log_path)
    if on_ready is not None:          # used by the automated tests
        on_ready(app, window)
    return app.exec()


_SPLASH = None


def _start(app):
    """Settings, theme, splash, library loading and the main window."""
    global _SPLASH
    import app_settings
    settings = app_settings.load()
    settings["report_window_enabled"] = app_settings.load_report_window_setting()

    from ui import icons, theme, workers
    theme.load_fonts(ASSETS)
    theme.manager().apply(settings.get("theme"), settings.get("accent"), settings.get("plots_white"), notify=False)
    app.setWindowIcon(icons.app_icon())
    workers.init()

    splash = _SPLASH = _make_splash()       # global, so a failure below can close it
    screen = app.primaryScreen().availableGeometry()
    splash.move(screen.center() - splash.rect().center())
    splash.show()
    app.processEvents()

    steps = (
        ("Loading numerical libraries…", lambda: __import__("numpy")),
        ("Loading OpenCV…", lambda: __import__("cv2")),
        ("Loading plotting…", _load_matplotlib),
        ("Loading SciPy and pandas…", lambda: (__import__("scipy.ndimage"), __import__("scipy.spatial"),
                                                    __import__("pandas"))),
        ("Preparing pressure decoding…", _prepare_core),
        ("Loading capture modules…", lambda: (__import__("static_module"), __import__("posturography_module"),
                                                   __import__("static_result_module"))),
        ("Loading reports…", lambda: __import__("pdf_report_generator")),
    )
    for i, (text, action) in enumerate(steps):
        splash.set(text, i / (len(steps) + 1))
        app.processEvents()
        action()

    import matplotlib
    matplotlib.use("Agg", force=True)     # figures are embedded explicitly; pyplot never opens windows

    splash.set("Building the window…", len(steps) / (len(steps) + 1))
    app.processEvents()
    from ui.main_window import MainWindow
    try:                                  # camera recordings left in the temp folder by a crash / power cut
        from core import camera as CAM
        CAM.cleanup_stale()
    except Exception:
        pass
    window = MainWindow(settings)
    if settings.get("window_geometry"):
        window.show()
    else:
        window.showMaximized()
    splash.set("Ready", 1.0)
    app.processEvents()
    splash.close()
    _SPLASH = None
    return window


def _startup_failed(log_path):
    """No console when started from the desktop: say what went wrong instead of silently exiting."""
    text = traceback.format_exc()
    try:
        sys.stderr.write(text)
        sys.stderr.flush()
    except Exception:
        pass
    if _SPLASH is not None:
        try:
            _SPLASH.close()
        except Exception:
            pass
    try:
        from PySide6.QtWidgets import QMessageBox
        exc = sys.exc_info()[1]
        box = QMessageBox()
        box.setIcon(QMessageBox.Icon.Critical)
        box.setWindowTitle(APP_NAME)
        box.setText("The app could not start.")
        box.setInformativeText(f"{type(exc).__name__}: {exc}\n\nDetails were written to:\n{log_path}")
        box.setDetailedText(text)
        box.exec()
    except Exception:
        pass


def _load_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot  # noqa: F401  (capture modules use pyplot on the Agg backend)
    from matplotlib.backends import backend_qtagg  # noqa: F401
    from core import charts
    charts.register_fonts(os.path.join(ASSETS, "fonts"))
    # draw one tiny chart now, so font lookup / caches don't delay the first real plot
    try:
        import numpy as np
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(3, 2))
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        x = np.arange(6)
        charts.draw_pressure_curve(ax, x, x * 1.0, x[::-1] * 1.0, charts.PRINT_PALETTE, True, True, "Warm-up", "kPa")
        fig.tight_layout()
        fig.canvas.draw()
    except Exception:
        pass


def _prepare_core():
    import app_settings
    from core import pressure, render
    pressure.set_cache_dir(os.path.join(_user_data_dir(), "cache"))
    render.set_white_background(bool(app_settings.get("remove_background")), app_settings.get("remove_background_threshold", 50))
    render.set_adc_threshold(app_settings.get("adc_threshold"))
    # colour lookup tables: loaded from the disk cache, or built once (~5 s) in the background
    threading.Thread(target=pressure.warm_up, daemon=True, name="jet-warmup").start()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()      # frozen (.exe) builds: worker processes of core/parallel.py
    sys.exit(main())
