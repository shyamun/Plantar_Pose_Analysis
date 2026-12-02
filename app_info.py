"""
app_info.py - the name and identity of THIS app, in one place.

Plantar Pose Analysis is a separate app built from:

    Plantar Analysis Framework v38.11   pressure-mat capture, processing, retrieval, reports
    Gait Pose Studio (BODY_25)          OpenPose skeleton, knee / ankle angles, trunk lean      (1.0)
    Plantar Analysis Framework v38.17   the Spot Marching Predictor                            (1.1)
    + Google Drive cloud storage with each user's own Google account                        (1.1)
    + the colleague's arthritis model built in (Predict default); pressures in N/m²          (1.3)

It never shares anything with an installed Plantar Analysis: its own Desktop / Start-menu shortcut,
its own taskbar identity, its own settings.json (in this folder) and its own log / cache folders.
Both apps can read the same data folder: this app adds a Camera/ folder to the sessions it records,
which Plantar Analysis leaves alone.
"""

APP_NAME = "Plantar Pose Analysis"                 # window title, shortcut name, message boxes
APP_SUBTITLE = "Pressure mat · camera pose · predictor · cloud"
APP_VERSION = "1.3"
BASED_ON = "Plantar Analysis Framework v38.11/v38.17 (Predictor) + Gait Pose Studio (BODY_25) + Google Drive"
APP_ID = "NITK.PlantarPoseAnalysis.1"              # Windows taskbar identity (AppUserModelID)
DATA_DIR_NAME = "PlantarPoseAnalysis"              # %LOCALAPPDATA% (logs, cache) / %APPDATA% (settings fallback)
LAUNCHER = "PlantarPoseAnalysis.pyw"               # what the Desktop shortcut starts
