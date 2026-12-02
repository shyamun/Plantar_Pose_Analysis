"""
app_settings.py

Persists user preferences between runs in settings.json (next to main.py,
or next to the .exe when packaged), and holds the live values.

    theme                 colour theme ("midnight", "graphite", "aurora",
                          "daylight", "paper"; old ttkbootstrap names such as
                          "darkly"/"flatly" are mapped automatically)
    accent                accent colour name (lines, highlights, buttons)
    plots_white           True -> white graphs, False -> graphs follow theme
    pressure_unit         "N/m2" (1.3 default; N/m² = Pa), "kPa" or "g/cm2" - how average / maximum pressures
                          are shown (views, reports); stored files keep kPa and g/cm²
    serial_port           physical pressure-mat serial port, e.g. "COM6"
    demo_mat_enabled      True -> use the built-in virtual demo mat instead of the physical port
    base_directory        folder where all subject data is saved/read
    reports_directory     where PDF reports go ("" = <data folder>/../PDF_Reports,
                          i.e. the same place the old REPORT_DIR pointed to)
    open_pdf_after_create open the PDF in the default viewer when it's ready
    spot_valid_ratio      Spot Marching angle rule: a foot's angle is used only when
                          its contact area >= this fraction of its baseline area
    remove_background     True -> heatmap images saved from now on get a white
                          background instead of dark blue (no-contact pixels only)
    adc_threshold         raw sensor values below this (0-1023) are set to 0 right
                          after collection, before anything is drawn or calculated
                          (0 = off; default 50)
    save_processed_permanently
                          v38 Data Processing: True -> processed data (frames, COP / MAX
                          pictures, analysis) stays until it is deleted; False (default)
                          -> it is deleted when another session is selected in Data
                          Processing or the app closes. Raw recordings, videos and
                          static images are always kept.
    spot_stance_ratio     v38.3 Spot Marching stance / swing: a foot is in stance when its contact area >= this
                          fraction of its baseline area (default 0.05 = 5 %)
    spot_baseline_source  v38.3 Spot Marching baseline (analysis + first picture of the report): "static" = the
                          static capture at the start, "postural_mid" = the middle frame of the Postural test's
                          eyes-open recording (no Postural test -> the static capture)
    height_unit           v38.3 how the height is typed in Data Collection: "cm" or "ft" (feet + inches);
                          session files always store cm
    output_patients_csv   v38.3 Settings -> General -> Outputs: keep <data folder>/All_Patients_Details.csv
                          (every patient's details) up to date after every test
    settings_revision     v38.3: which migrations settings.json has had (see _migrate)
    process_after_test    v38.2: True -> every Static / Postural / Spot Marching test is processed right after it
                          is saved and opens in Data Processing; its processed data is kept (whatever
                          save_processed_permanently says). False (default) -> a test saves only the session
                          details, raw recording, video and static image (Data Processing makes the rest).

    Plantar Pose Analysis (pressure mat + cameras)
    live_mat_idle         True (default) -> the Live View shows the pressure mat from the moment the app opens,
                          "not connected" when the mat is missing. False -> only while a test runs (as in
                          Plantar Analysis). The COM port stays open while it is on.
    live_camera_idle      the same for the front and side camera panels
    camera_enabled        False -> no cameras at all: no panels, nothing recorded (the plain plantar app)
    camera_front_source   what feeds the front view: "webcam:0" (PC camera 0), "url:http://..." (a network
    camera_side_source    stream - the Raspberry Pi cameras), "demo:front" (test pattern) or "none". Both may
                          name the same camera: it is then opened, recorded and analysed once.
    camera_resolution     "640x480", "1280x720" (default) or "1920x1080" asked from a webcam
    camera_fps            pictures a second asked from a webcam (default 30)
    pose_after_test       True (default) -> the camera clips of a test are analysed with OpenPose in the
                          background as soon as the test is saved (it waits while another test runs)
    pose_speed            "fast", "balanced" (default) or "accurate" - see pose/clips.py SPEEDS
    pose_auto_skeleton    1.2: True (default) -> the skeleton videos are written right after each analysis
                          (front_skeleton_<test>.mp4 / side_skeleton_<test>.mp4); False -> Export skeleton video
    pose_chart_row_height 1.2: px of one row of curves in Pose Analysis (drag the bottom edge of the chart)
    pose_show_<group>     1.2: which parameter groups Pose Analysis shows (pose/analysis.py GROUPS); the CSV
                          files always contain every parameter

The "Print report opens a specification window" switch stays in
report_settings.json, as before.

Relative data folders: the old default is a path relative to the folder
VS Code was started in. A desktop shortcut starts in another folder, so a
relative path is looked up from the current folder, the app folder and
the app folder's parents; the first existing match is used (and saved as
an absolute path so it works from anywhere).

A missing or corrupt settings.json just falls back to DEFAULTS.
"""

import json
import os
import sys

try:
    from app_info import DATA_DIR_NAME
except ImportError:                                  # a script that only has this file on its path
    DATA_DIR_NAME = "PlantarPoseAnalysis"

if getattr(sys, "frozen", False):
    APP_DIR = os.path.dirname(os.path.abspath(sys.executable))
else:
    APP_DIR = os.path.dirname(os.path.abspath(__file__))

LAUNCH_CWD = os.getcwd()


def _writable(folder):
    try:
        test = os.path.join(folder, ".write_test")
        with open(test, "w") as f:
            f.write("")
        os.remove(test)
        return True
    except OSError:
        return False


def _user_dir():
    base = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), ".config")
    path = os.path.join(base, DATA_DIR_NAME)             # Plantar Pose Analysis keeps its own settings
    os.makedirs(path, exist_ok=True)
    return path


CONFIG_DIR = os.environ.get("PLANTAR_SETTINGS_DIR") or (APP_DIR if _writable(APP_DIR) else _user_dir())
os.makedirs(CONFIG_DIR, exist_ok=True)
SETTINGS_PATH = os.path.join(CONFIG_DIR, "settings.json")
REPORT_SETTINGS_PATH = os.path.join(CONFIG_DIR, "report_settings.json")

PRESSURE_UNITS = ("N/m2", "kPa", "g/cm2")

DEFAULTS = {
    "theme": "midnight",
    "accent": "Blue",
    "plots_white": True,
    "pressure_unit": "N/m2",
    "serial_port": "COM6",
    "demo_mat_enabled": False,
    "base_directory": (
        r"research internship\Dept_Data_Analysis\Dept Data\Our_Pipeline_outputs"
    ),
    "reports_directory": "",
    "open_pdf_after_create": True,
    "window_geometry": "",
    "spot_valid_ratio": 0.85,      # Spot Marching: foot area >= this x baseline area -> angle
    "remove_background": False,    # saved heatmap images: white instead of dark-blue no-contact pixels
    "adc_threshold": 50,           # raw ADC values below this -> 0 before drawing / calculating (0 = off)
    "length_unit": "cm",
    "remove_background_threshold": 50,
    "static_remove_background": False, "static_remove_background_threshold": 50,
    "postural_remove_background": False, "postural_remove_background_threshold": 50,
    "spot_remove_background": False, "spot_remove_background_threshold": 50,
    "dynamic_remove_background": False, "dynamic_remove_background_threshold": 50,
    "postural_phase_open": 10, "postural_phase_pause": 2, "postural_phase_closed": 10,
    "spot_duration": 15, "spot_postural_duration": 20,
    "postural_start_buffer": 10, "spot_start_buffer": 5,      # v38.3: Postural buffer 10 s (live mat, not recorded)
    "cop_point_color": "#ff4b4b", "cop_line_color": "#00d4ff",
    "spot_point_color": "#ff4b4b", "spot_line_color": "#00d4ff",
    "dynamic_point_color": "#ff4b4b", "dynamic_line_color": "#00d4ff",
    "dynamic_mat_width_cm": 45, "dynamic_mat_length_cm": 135,     # Dynamic walking mat: 45 cm wide x 135 cm long
    # v37: Demo Mat walker - every Dynamic demo test picks one value of each list at random (dynamic_demo.py)
    "dynamic_demo_foot_angles": [-15, -10, -5, 0, 5, 10, 15],     # foot progression angle, deg (+ = toe-out)
    "dynamic_demo_strides": [50, 55, 60, 65],                     # left -> left and right -> right, cm
    "dynamic_demo_step_widths": [6, 8, 10, 12, 14],               # left <-> right heel distance across, cm
    "dynamic_demo_speeds": [0.4, 0.5, 0.6, 0.7],                  # walking speed, m/s
    "dynamic_demo_foot_lengths": [23, 24, 25, 26],                # footprint length, cm
    "dynamic_demo_arches": ["Flat foot", "Mid arch", "High arch"],  # foot index
    "gaussian_sigma": 0.6,
    "save_processed_permanently": False,   # v38: Data Processing keeps processed data (True) or deletes it on leave
    "process_after_test": False,           # v38.2: process (and keep) every test right after it is saved
    "spot_stance_ratio": 0.05,             # v38.3: stance = foot area >= 5 % of its baseline area
    "spot_baseline_source": "static",      # v38.3: "static" capture or "postural_mid" (Postural eyes-open middle frame)
    "height_unit": "cm",                   # v38.3: height typed in "cm" or "ft" (+ inches)
    "output_patients_csv": True,           # v38.3: All_Patients_Details.csv in the data folder, updated after tests
    # Google Drive: kept per Windows user by core/cloud_storage.py (cloud_config.json), not here
    "settings_revision": 2,                # v38.3 / 1.3: see _migrate()
    "report_contact_threshold": 100,       # v38.5 Settings -> Report: Foot Metrics contact area = sensors >= this ADC
    "report_remove_background": True,      # v38.5: report pictures printed with a white background ...
    "report_background_threshold": 100,    # ... outside the sensors >= this ADC
    "disorders": ["None", "Arthritis", "Ligament tear", "Knee pain", "Meniscus injury", "Plantar fasciitis", "Flat feet", "High arches", "Other"],
    # ---- Plantar Pose Analysis: live view, cameras, pose analysis
    "live_mat_idle": True,                 # live pressure mat in the Live View even when no test runs
    "live_camera_idle": True,              # live camera panels in the Live View even when no test runs
    "camera_enabled": True,                # use cameras at all (preview + a clip / picture with every test)
    "camera_front_source": "webcam:0",     # "webcam:N" | "url:http://.." (Raspberry Pi) | "demo:front" | "none"
    "camera_side_source": "webcam:0",      # the same PC webcam for now: opened, recorded and analysed once
    "camera_resolution": "1280x720",
    "camera_fps": 30,
    "pose_after_test": True,               # analyse the camera clips right after a test is saved
    "pose_speed": "balanced",              # "fast" | "balanced" | "accurate"
    "pose_auto_skeleton": True,            # 1.2: write front_ / side_skeleton_<test>.mp4 right after the analysis
    "pose_chart_row_height": 130,          # 1.2: height of one row of curves in Pose Analysis (px)
    # 1.2: parameter groups shown in Pose Analysis and in the skeleton videos (the CSV files always have all)
    "pose_show_knee": True,
    "pose_show_ankle": True,
    "pose_show_trunk": True,
    "pose_show_sway": True,
    "pose_show_tilt": True,
    "pose_show_head": True,
    "pose_show_plumb": True,
    "pose_show_thigh": True,
    "pose_show_marching": True,
    "pose_show_gait": True,
    "pose_show_knee_align": False,
}
CAMERA_RESOLUTIONS = ("640x480", "1280x720", "1920x1080")
POSE_SPEEDS = ("fast", "balanced", "accurate")

_current = dict(DEFAULTS)
SETTINGS_REVISION = DEFAULTS["settings_revision"]


def _migrate(settings, stored_revision):
    """Bring values saved by an older version up to date. Returns True when something was changed."""
    if stored_revision >= SETTINGS_REVISION:
        return False
    if stored_revision < 1:
        # v38.3: the Postural start buffer shows the live mat for 10 s (nothing recorded); 5 s was the old default
        try:
            if float(settings.get("postural_start_buffer")) == 5.0:
                settings["postural_start_buffer"] = 10
        except (TypeError, ValueError):
            settings["postural_start_buffer"] = 10
    if stored_revision < 2:
        # 1.3: average and maximum pressures are shown in N/m² (Settings -> General can switch back)
        settings["pressure_unit"] = "N/m2"
    settings["settings_revision"] = SETTINGS_REVISION
    return True


# ============================================================
# PATHS
# ============================================================

def _candidate_bases():
    seen = []
    for base in (LAUNCH_CWD, APP_DIR):
        if base not in seen:
            seen.append(base)
    parent = APP_DIR
    for _ in range(6):
        parent = os.path.dirname(parent)
        if parent and parent not in seen:
            seen.append(parent)
    return seen


def resolve_directory(path):
    """Absolute folder for `path` (see module docstring for relative paths)."""

    if not path:
        return path
    path = os.path.expandvars(os.path.expanduser(str(path)))
    if os.path.isabs(path):
        return os.path.normpath(path)
    norm = path.replace("\\", os.sep).replace("/", os.sep)
    for base in _candidate_bases():
        candidate = os.path.normpath(os.path.join(base, norm))
        if os.path.isdir(candidate):
            return candidate
    return os.path.normpath(os.path.join(LAUNCH_CWD, norm))


def reports_directory(settings=None):
    s = settings or _current
    custom = (s.get("reports_directory") or "").strip()
    if custom:
        return resolve_directory(custom)
    data = resolve_directory(s.get("base_directory") or "")
    parent = os.path.dirname(os.path.normpath(data)) if data else APP_DIR
    return os.path.join(parent or APP_DIR, "PDF_Reports")


# ============================================================
# LOAD / SAVE
# ============================================================

def load():
    """Read settings.json into the live settings and return them."""

    settings = dict(DEFAULTS)
    stored_revision = SETTINGS_REVISION              # no settings.json yet: the defaults are current
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            stored = json.load(f)
        if isinstance(stored, dict):
            try:
                stored_revision = int(stored.get("settings_revision") or 0)
            except (TypeError, ValueError):
                stored_revision = 0
            for key, value in stored.items():
                if key not in DEFAULTS or value is None or value == "":
                    continue
                if isinstance(DEFAULTS[key], bool) != isinstance(value, bool):
                    continue
                settings[key] = value
    except (OSError, ValueError):
        pass

    if settings["pressure_unit"] not in PRESSURE_UNITS:
        settings["pressure_unit"] = DEFAULTS["pressure_unit"]
    if settings.get("height_unit") not in ("cm", "ft"):
        settings["height_unit"] = "cm"
    if settings.get("spot_baseline_source") not in ("static", "postural_mid"):
        settings["spot_baseline_source"] = "static"
    if settings.get("camera_resolution") not in CAMERA_RESOLUTIONS:
        settings["camera_resolution"] = DEFAULTS["camera_resolution"]
    if settings.get("pose_speed") not in POSE_SPEEDS:
        settings["pose_speed"] = DEFAULTS["pose_speed"]
    try:
        settings["camera_fps"] = int(min(60, max(5, float(settings.get("camera_fps") or 30))))
    except (TypeError, ValueError):
        settings["camera_fps"] = DEFAULTS["camera_fps"]
    try:
        settings["pose_chart_row_height"] = int(min(600, max(60, float(settings.get("pose_chart_row_height") or 130))))
    except (TypeError, ValueError):
        settings["pose_chart_row_height"] = DEFAULTS["pose_chart_row_height"]
    for key in ("camera_front_source", "camera_side_source"):
        if not isinstance(settings.get(key), str) or not settings[key].strip():
            settings[key] = DEFAULTS[key]
    migrated = _migrate(settings, stored_revision)

    # Migrate v15's old Demo Mat representation. Demo Mat is now an explicit
    # virtual-source toggle and must never occupy the physical COM-port field.
    if str(settings.get("serial_port", "")).strip().upper() == "DEMO":
        settings["serial_port"] = "COM6"
        settings["demo_mat_enabled"] = True
        try:
            with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump({k: settings.get(k, DEFAULTS[k]) for k in DEFAULTS}, f, indent=2)
        except OSError:
            pass

    # make a relative data folder absolute once it has been found
    raw = settings["base_directory"]
    resolved = resolve_directory(raw)
    if resolved and resolved != raw and os.path.isdir(resolved):
        settings["base_directory"] = resolved
        _current.clear()
        _current.update(settings)
        save(_current)
    else:
        settings["base_directory"] = resolved or raw

    _current.clear()
    _current.update(settings)
    if migrated:
        save(_current)
    return _current


def get(key, default=None):
    """Return a setting, allowing callers to supply a fallback value."""
    return _current.get(key, DEFAULTS.get(key, default))


def update(**changes):
    """Change live settings and write them to settings.json."""
    _current.update({k: v for k, v in changes.items() if k in DEFAULTS})
    return save(_current)


def save(settings=None):
    settings = _current if settings is None else settings
    data = {k: settings.get(k, DEFAULTS[k]) for k in DEFAULTS}
    try:
        tmp = SETTINGS_PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, SETTINGS_PATH)
        return True
    except OSError:
        return False


def load_report_window_setting():
    for path in (REPORT_SETTINGS_PATH, os.path.join(APP_DIR, "report_settings.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return bool(json.load(f).get("report_window_enabled", True))
        except Exception:
            continue
    return True


def save_report_window_setting(enabled):
    try:
        with open(REPORT_SETTINGS_PATH, "w", encoding="utf-8") as f:
            json.dump({"report_window_enabled": bool(enabled)}, f, indent=2)
    except Exception:
        pass


# ============================================================
# UNITS / PORTS
# ============================================================

def pressure_unit():
    return get("pressure_unit")


def pressure_unit_label(unit=None):
    unit = unit or pressure_unit()
    return {"g/cm2": "g/cm²", "N/m2": "N/m²"}.get(unit, "kPa")


def list_serial_ports():
    """[(device, description)] for connected serial ports, [] if pyserial can't tell."""
    try:
        from serial.tools import list_ports
        return [(p.device, p.description or p.device) for p in list_ports.comports()]
    except Exception:
        return []
