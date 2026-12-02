# -*- mode: python ; coding: utf-8 -*-
#
# PlantarPoseAnalysis.spec - PyInstaller recipe for a stand-alone Windows app (Plantar Pose Analysis)
#
#     python build_exe.py          (or double-click "Build EXE.bat")
#
# Produces  dist\PlantarPoseAnalysis\PlantarPoseAnalysis.exe  plus its _internal
# folder ("one-folder" build: starts in a couple of seconds, unlike a
# one-file build that unpacks ~300 MB to a temp folder on every start).
# build_exe.py puts the OpenPose model folder (models\body_25) next to the .exe.
# The whole dist\PlantarPoseAnalysis folder can be copied to a lab PC that has
# no Python installed.

import glob
import os

HERE = os.path.abspath(SPECPATH)
SKIP = {"build_exe", "build_installer", "create_desktop_shortcut"}


def _modules(folder, package=""):
    names = []
    for path in sorted(glob.glob(os.path.join(HERE, folder, "*.py"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem == "__init__" or stem in SKIP:
            continue
        names.append(package + stem)
    return names


# The app's own modules. Most are found automatically, but some are only
# imported inside functions or by name (splash screen), so list them all.
hidden = (
    _modules(".")
    + _modules("core", "core.")
    + _modules("ui", "ui.")
    + _modules("pose", "pose.")
    + [
        "core", "ui", "pose",
        "matplotlib.backends.backend_agg",
        "matplotlib.backends.backend_qtagg",
        "openpyxl",                      # pandas loads it by name for .xlsx files
        "serial.tools.list_ports",       # "Scan" button in Settings
        "scipy.ndimage", "scipy.spatial", "scipy.signal",     # 1.2: heel strikes / toe offs (pose/analysis.py)
        # 1.1 Google Drive: OAuth sign-in and the Drive REST API (core/cloud_storage.py imports them inside functions)
        "google.auth", "google.auth.transport.requests", "google.oauth2.credentials", "google_auth_oauthlib.flow",
        "requests_oauthlib", "oauthlib", "requests",
        "imageio_ffmpeg",                # v38.10: imported inside a function (Delete 1st 5 seconds)
        # v38.16 Predictor (scikit-learn models saved with joblib; xgboost only when it is installed)
        "sklearn", "sklearn.ensemble", "sklearn.linear_model", "sklearn.svm", "sklearn.impute",
        "sklearn.compose", "sklearn.pipeline", "sklearn.preprocessing", "sklearn.model_selection", "joblib",
    ]
)

# v38.10: the ffmpeg program that imageio-ffmpeg ships (Settings -> Data Processing -> Delete 1st 5 seconds)
try:
    from PyInstaller.utils.hooks import collect_data_files
    ffmpeg_datas = collect_data_files("imageio_ffmpeg", subdir="binaries")
except Exception:
    ffmpeg_datas = []

a = Analysis(
    [os.path.join(HERE, "main.py")],
    pathex=[HERE],
    binaries=[],
    # v38.16: the Predictor's reference table (the built-in Spot Marching model is trained from it)
    datas=[(os.path.join(HERE, "assets"), "assets"),
           (os.path.join(HERE, "Predictor_Reference_Data"), "Predictor_Reference_Data")] + ffmpeg_datas,
    # (config\ with the developer's Google OAuth client and models\body_25 are copied next to the .exe by
    #  build_exe.py, where they can be replaced without building again)
    hiddenimports=hidden,
    hookspath=[],
    hooksconfig={"matplotlib": {"backends": ["Agg", "QtAgg"]}},
    runtime_hooks=[],
    excludes=[
        # the old Tk GUI is not part of the .exe (it still runs from source)
        "legacy_tk_gui", "theme_manager", "ttkbootstrap", "tkinter", "_tkinter",
        "matplotlib.backends.backend_tkagg", "matplotlib.backends._backend_tk",
        "matplotlib.backends.backend_tkcairo",
        # other Qt bindings matplotlib would otherwise probe for
        "PyQt5", "PyQt6", "PySide2",
        # development tools that are sometimes installed alongside
        "IPython", "jupyter", "notebook", "pytest", "sphinx",
        # big machine-learning / GPU libraries the app never imports; installed in the same Python
        # (other projects) they get pulled in through optional imports and add gigabytes
        "torch", "torchvision", "torchaudio", "tensorflow", "tensorboard", "keras", "jax", "jaxlib", "cupy",
    ],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="PlantarPoseAnalysis",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,                  # UPX-packed files are often flagged by antivirus software
    console=False,              # windowed app - no black console window
    disable_windowed_traceback=False,
    icon=os.path.join(HERE, "assets", "app.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="PlantarPoseAnalysis",
)
