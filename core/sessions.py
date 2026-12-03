"""
core/sessions.py

Finding saved sessions and their files - shared by the GUI and the report.

Folder layout written by the capture modules:

    <data folder>/
        <Patient>/
            Static_Analysis/<dd-mm-YYYY_HH-MM>/
                snapshot_Heatmap_Static_<tag>_<ts>.png        raw heatmap
                snapshot_Heatmap_Static_<tag>_<ts>_COP.png
                snapshot_Heatmap_Static_<tag>_<ts>_MAX.png
                snapshot_Heatmap_Static_<tag>_<ts>_COP_CG.png
                snapshot_AreaMarked_Static_<tag>_<ts>.png
                snapshot_ADC_... .csv / snapshot_Voltage_... .csv
                session_info_Static_<tag>_<ts>.csv
                pressure_results_Static.xlsx
            Postural_Analysis/<dd-mm-YYYY_HH-MM>/
                Eyes_open_CG_variation_csv.csv / _plot.png
                Eyes_close_CG_variation_csv.csv / _plot.png
                video_EyesOpen_<tag>_<ts>.mp4 / video_EyesClosed_...
                session_info_<tag>_<ts>.csv
                Frames_EyesOpen/  Frames_EyesClosed/
                COP_EyesOpen_<tag>/  COP_EyesClosed_<tag>/
                MAX_EyesOpen_<tag>/  MAX_EyesClosed_<tag>/

File matching: exact name patterns first (so a subject called "Max" or
"Cooper" can't be mistaken for a MAX / COP file), then the original loose
keyword rules as a fallback for older sessions.
"""

import csv
import os
import re
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


ANALYSIS_DIR_NAMES = ("static", "static_analysis", "postural", "postural_analysis", "spot_marching", "spot_marching_analysis", "dynamic", "dynamic_analysis")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")
APP_FOLDERS = ("predictor",)      # folders the app keeps in the data folder (<data>/Predictor/Models, /Predictions)

TIMESTAMP_FORMATS = (
    "%d-%m-%Y_%H-%M",
    "%d-%m-%Y_%H-%M-%S",
    "%Y%m%d_%H%M%S",
    "%Y-%m-%d_%H-%M",
    "%Y-%m-%d_%H-%M-%S",
    "%d-%m-%Y",
)

#jkhduchkvdkfb
def kind_of(analysis_dir_name):
    lower = str(analysis_dir_name).lower()
    if "dynamic" in lower:
        return "dynamic"
    if "spot" in lower or "march" in lower:
        return "spot_marching"
    return "postural" if "postural" in lower else "static"


def parse_timestamp(name):
    for fmt in TIMESTAMP_FORMATS:
        try:
            return datetime.strptime(name, fmt)
        except (TypeError, ValueError):
            continue
    return None


def format_timestamp(name, with_time=True):
    when = parse_timestamp(name)
    if when is None:
        return str(name)
    if with_time and (when.hour or when.minute):
        return when.strftime("%d %b %Y  ·  %H:%M")
    return when.strftime("%d %b %Y")


# ============================================================
# DATA FOLDER TREE
# ============================================================

@dataclass
class SessionRef:
    patient: str
    analysis_dir: str
    kind: str
    timestamp: str
    path: str
    when: object = None

    @property
    def label(self):
        return format_timestamp(self.timestamp)


@dataclass
class PatientEntry:
    name: str
    path: str
    analyses: dict = field(default_factory=dict)   # analysis_dir -> [SessionRef] newest first

    @property
    def session_count(self):
        return sum(len(v) for v in self.analyses.values())


def _subdirs(path):
    try:
        with os.scandir(path) as it:
            return [e.name for e in it if e.is_dir()]
    except OSError:
        return []


def scan_data_folder(base_directory):
    """
    [PatientEntry] for the data folder (patients A-Z, sessions newest first).
    Returns None if the folder doesn't exist. Pure file-system work - run it
    on a worker thread.
    """

    if not base_directory or not os.path.isdir(base_directory):
        return None

    patients = []

    for patient in sorted(_subdirs(base_directory), key=str.lower):
        patient_path = os.path.join(base_directory, patient)
        if patient.lower() in APP_FOLDERS and not any(a.lower() in ANALYSIS_DIR_NAMES for a in _subdirs(patient_path)):
            continue                      # v38.16: the Predictor's own folder (models, predictions), not a patient
        entry = PatientEntry(patient, patient_path)

        for analysis in sorted(_subdirs(patient_path), key=str.lower):
            if analysis.lower() not in ANALYSIS_DIR_NAMES:
                continue
            analysis_path = os.path.join(patient_path, analysis)
            refs = []
            for ts in _subdirs(analysis_path):
                refs.append(SessionRef(
                    patient=patient,
                    analysis_dir=analysis,
                    kind=kind_of(analysis),
                    timestamp=ts,
                    path=os.path.join(analysis_path, ts),
                    when=parse_timestamp(ts),
                ))
            # newest first; unparseable names after the dated ones, by name
            refs.sort(key=lambda r: (r.when is not None, r.when or datetime.min, r.timestamp), reverse=True)
            entry.analyses[analysis] = refs

        patients.append(entry)

    return patients


# ============================================================
# SESSION INFO (name / weight / height / timestamp)
# ============================================================

def read_session_info(folder):
    """First data row of session_info_*.csv as a dict, or {}."""

    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return {}

    for name in names:
        lower = name.lower()
        if lower.startswith("session_info") and lower.endswith(".csv"):
            try:
                with open(os.path.join(folder, name), newline="", encoding="utf-8-sig") as f:
                    rows = list(csv.reader(f))
                if len(rows) >= 2:
                    info = dict(zip([h.strip() for h in rows[0]], [v.strip() for v in rows[1]]))
                    out = {"name": info.get("Name") or None}
                    for key, src in (("weight_kg", "Weight_kg"), ("height_cm", "Height_cm")):
                        try:
                            out[key] = float(info.get(src))
                        except (TypeError, ValueError):
                            out[key] = None
                    out["session_timestamp"] = info.get("Session_Timestamp") or None
                    # optional demographics (sessions recorded before v26 have none)
                    out["age"] = info.get("Age") or None
                    out["gender"] = info.get("Gender") or None
                    out["shoe_size"] = info.get("Shoe_Size") or None
                    out["foot_joint_condition"] = info.get("Foot_Joint_Condition") or None
                    out["test_type"] = info.get("Test_Type") or None
                    try:                     # v29: ADC threshold the session was drawn with
                        out["adc_threshold"] = float(info.get("ADC_Threshold"))
                    except (TypeError, ValueError):
                        out["adc_threshold"] = None
                    out["file"] = os.path.join(folder, name)
                    return out
            except Exception:
                return {}
    return {}


SESSION_INFO_HEADER = ["Name", "Weight_kg", "Height_cm", "Session_Timestamp", "Age", "Gender", "Shoe_Size",
                       "Test_Type", "ADC_Threshold", "Foot_Joint_Condition"]


def write_session_info(path, name, weight_kg, height_cm, session_timestamp, age=None, gender=None,
                       shoe_size=None, test_type=None, adc_threshold=None, foot_joint_condition=None):
    """session_info_*.csv (the first four columns are unchanged, demographics + ADC threshold appended)."""
    def clean(v):
        return "" if v is None else str(v).strip()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(SESSION_INFO_HEADER)
        w.writerow([name, weight_kg, height_cm, session_timestamp, clean(age), clean(gender), clean(shoe_size),
                    clean(test_type), clean(adc_threshold), clean(foot_joint_condition)])
    return path


def update_session_info(folder, **fields):
    """Rewrite selected fields (age, gender, shoe_size ...) of the folder's session_info CSV."""
    info = read_session_info(folder)
    path = info.get("file")
    if not path:
        return False
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        header = [h.strip() for h in rows[0]]
        values = [v.strip() for v in rows[1]] + [""] * max(0, len(header) - len(rows[1]))
        mapping = {"age": "Age", "gender": "Gender", "shoe_size": "Shoe_Size", "foot_joint_condition": "Foot_Joint_Condition"}
        for key, value in fields.items():
            col = mapping.get(key)
            if not col:
                continue
            if col not in header:
                header.append(col)
                values.append("")
            values[header.index(col)] = "" if value is None else str(value).strip()
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerow(values)
        return True
    except Exception:
        return False


# ============================================================
# STATIC SESSION FILES
# ============================================================

def find_static_files(static_path):
    """
    {"frame", "max", "cop_cg", "cop", "details", "adc_csv", "area_marked"} ->
    path or None.  "frame" is the raw heatmap the pressure is decoded from.
    """

    out = dict.fromkeys(("frame", "max", "cop_cg", "cop", "details", "adc_csv", "area_marked", "static_info"))

    try:
        files = sorted(f for f in os.listdir(static_path) if os.path.isfile(os.path.join(static_path, f)))
    except OSError:
        return out

    # ---- strict pass (names written by static_module / static_result_module)
    for f in files:
        lower = f.lower()
        full = os.path.join(static_path, f)
        if lower == "pressure_results_static.xlsx":
            out["details"] = full
        elif not lower.endswith(".png") and not lower.endswith(".csv"):
            continue
        elif lower.startswith("snapshot_adc") and lower.endswith(".csv"):
            out["adc_csv"] = full
        elif lower.startswith("snapshot_areamarked"):
            out["area_marked"] = full
        elif lower.startswith("snapshot_heatmap") and lower.endswith(".png"):
            if lower.endswith("_cop_cg.png"):
                out["cop_cg"] = full
            elif lower.endswith("_max.png"):
                out["max"] = full
            elif lower.endswith("_cop.png"):
                out["cop"] = full
            else:
                out["frame"] = full

    # ---- original loose rules, for anything the strict pass missed
    if not all(out[k] for k in ("frame", "max", "cop_cg")):
        loose = {}
        for f in files:
            lower = f.lower()
            full = os.path.join(static_path, f)
            if "cop" in lower and "cg" not in lower and lower.endswith(".png"):
                continue
            elif "max" in lower and lower.endswith(".png"):
                loose.setdefault("max", full)
            elif "cop" in lower and "cg" in lower and lower.endswith(".png"):
                loose.setdefault("cop_cg", full)
            elif (lower.endswith(".png") and "snap" in lower and "cop" not in lower
                  and "areamarked" not in lower):
                loose.setdefault("frame", full)
        for key, value in loose.items():
            out[key] = out[key] or value

    return out


def static_weight_kg(details_file, image_path, info=None):
    """weight_kg column of pressure_results_Static.xlsx, else session_info, else the file name."""

    if details_file and os.path.isfile(details_file):
        try:
            import pandas as pd
            df = pd.read_excel(details_file)
            for column in df.columns:
                if str(column).strip().lower() == "weight_kg":
                    value = float(df[column].dropna().iloc[-1])
                    if value > 0:
                        return value
        except Exception:
            pass

    if info and info.get("weight_kg"):
        return info["weight_kg"]

    match = re.search(r"_(\d+)[_.](\d+)kg", os.path.basename(image_path or ""), re.IGNORECASE)
    if match:
        return float(f"{match.group(1)}.{match.group(2)}")
    return None


def static_subject(details_file, image_path, info=None, fallback=None):
    """Subject name from pressure_results_Static.xlsx, else session_info / the file name."""

    if details_file and os.path.isfile(details_file):
        try:
            import pandas as pd
            df = pd.read_excel(details_file)
            for column in df.columns:
                if str(column).strip().lower() == "subject":
                    value = df[column].dropna()
                    if len(value):
                        return str(value.iloc[-1])
        except Exception:
            pass

    if info and info.get("name"):
        return info["name"]

    match = re.search(r"Static_([A-Za-z][A-Za-z0-9]*)_\d+[_.]\d+kg", os.path.basename(image_path or ""))
    if match:
        return match.group(1)
    return fallback or "-"


def read_static_details(details_file):
    """Last row of pressure_results_Static.xlsx as a dict (saved values), or None."""

    if not details_file or not os.path.isfile(details_file):
        return None
    try:
        import pandas as pd
        df = pd.read_excel(details_file)
        if df.empty:
            return None
        row = df.iloc[-1]
        return {str(k).strip(): row[k] for k in df.columns}
    except Exception:
        return None


def lookup_field(row_dict, column_key):
    """row_dict[column_key], tolerant to case/whitespace differences in headers."""

    if not row_dict:
        return None
    if column_key in row_dict:
        return row_dict[column_key]
    for key in row_dict:
        if str(key).strip().lower() == column_key.lower():
            return row_dict[key]
    return None


# ============================================================
# POSTURAL SESSION FILES
# ============================================================

EYES = ("open", "closed")
ROW_KINDS = (("Frame", "frames"), ("COP", "cop"), ("MAX", "max"), ("COP 4Q", "cop4q"))
REQUIRED_ROW_KINDS = (("Frame", "frames"), ("COP", "cop"), ("MAX", "max"))


def list_images(folder_path):
    """Sorted image file names directly inside folder_path ([] if missing)."""

    if not folder_path or not os.path.isdir(folder_path):
        return []
    try:
        return sorted(
            name for name in os.listdir(folder_path)
            if name.lower().endswith(IMAGE_EXTENSIONS)
            and os.path.isfile(os.path.join(folder_path, name))
        )
    except OSError:
        return []


def find_postural_subfolder(postural_path, type_keyword, eye_keyword):
    """Frames_EyesOpen / COP_EyesOpen_<tag> / MAX_EyesClosed_<tag> ... or None."""

    try:
        entries = sorted(os.listdir(postural_path))
    except OSError:
        return None

    dirs = [e for e in entries if os.path.isdir(os.path.join(postural_path, e))]
    prefix = f"{type_keyword}_eyes{eye_keyword}".lower()

    for name in dirs:                                   # strict: name prefix
        if name.lower().startswith(prefix):
            return os.path.join(postural_path, name)

    for name in dirs:                                   # original loose rule
        lower = name.lower()
        if type_keyword in lower and eye_keyword in lower:
            return os.path.join(postural_path, name)

    return None


def find_postural_videos(postural_path):
    """(eyes open video, eyes closed video) paths or None."""

    open_video = close_video = None
    try:
        files = sorted(os.listdir(postural_path))
    except OSError:
        return None, None

    mp4s = [f for f in files if f.lower().endswith(".mp4") and os.path.isfile(os.path.join(postural_path, f))]
    for f in mp4s:
        lower = f.lower()
        if lower.startswith("video_eyesopen"):
            open_video = os.path.join(postural_path, f)
        elif lower.startswith("video_eyesclosed"):
            close_video = os.path.join(postural_path, f)
    for f in mp4s:
        lower = f.lower()
        if open_video is None and "open" in lower:
            open_video = os.path.join(postural_path, f)
        elif close_video is None and "closed" in lower:
            close_video = os.path.join(postural_path, f)
    return open_video, close_video


def extract_subject_weight(postural_path, info=None):
    """
    (subject_name, weight_kg) for a postural session: session_info CSV first,
    then "<Subject>_<weight>kg" in the video file names (original rule).
    """

    if info is None:
        info = read_session_info(postural_path)
    if info.get("weight_kg"):
        return info.get("name"), info["weight_kg"]

    try:
        entries = os.listdir(postural_path)
    except OSError:
        entries = []

    pattern = re.compile(r"([A-Za-z][A-Za-z0-9]*)_(\d+(?:\.\d+)?)kg", re.IGNORECASE)
    for name in sorted(entries):
        if not name.lower().endswith(".mp4"):
            continue
        match = pattern.search(name)
        if match:
            return match.group(1), float(match.group(2))
    return info.get("name"), None


def video_fps(video_path):
    """Frames per second stored in an .mp4 (None if unknown)."""

    if not video_path or not os.path.isfile(video_path):
        return None
    try:
        import cv2
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else None
        cap.release()
        return float(fps) if fps and fps > 0 else None
    except Exception:
        return None


@dataclass
class PosturalFiles:
    path: str
    open_csv: str
    close_csv: str
    open_video: object
    close_video: object
    folders: dict          # (row_label, eye) -> folder or None
    files: dict            # (row_label, eye) -> [file names]
    static_info: dict      # eye -> precomputed Static Info JSON
    info: dict
    subject: object
    weight_kg: object

    def _is_spot_marching(self):
        # Spot Marching now records only the normal/open-eyes phase. Its folder
        # lives under Spot_Marching_Analysis, unlike a full Postural session.
        path = str(self.path or "").replace("\\\\", "/").lower()
        return "spot_marching" in path or "spot marching" in path

    def frame_count(self):
        """Frames available across Frame/COP/MAX; Spot Marching is open-eyes only."""
        eyes = ("open",) if self._is_spot_marching() else EYES
        counts = [len(self.files[(label, eye)]) for label, _ in REQUIRED_ROW_KINDS for eye in eyes]
        return min(counts) if counts else 0

    def raw_frame_count(self):
        """Raw frames present for pressure curves; Spot Marching records open eyes only."""
        if self._is_spot_marching():
            return len(self.files[("Frame", "open")])
        return min(len(self.files[("Frame", "open")]), len(self.files[("Frame", "closed")]))

    def image_path(self, row_label, eye, index):
        names = self.files[(row_label, eye)]
        if not names:
            return None
        return os.path.join(self.folders[(row_label, eye)], names[min(max(index, 0), len(names) - 1)])

    def raw_frame_paths(self, eye):
        folder = self.folders[("Frame", eye)]
        return [os.path.join(folder, n) for n in self.files[("Frame", eye)]]


# ============================================================
# SPOT MARCHING SESSION
# ============================================================
#
#   Spot_Marching_Analysis/<timestamp>/
#       session_info_<tag>_<ts>.csv
#       snapshot_Heatmap_Static_... .png / snapshot_ADC_Static_... .csv   baseline capture
#       baseline_Heatmap_Static.png         baseline drawn like a recorded frame
#       baseline_COP.png / _COP4Q.png / _MAX.png
#       continuous_EyesOpen_... .csv / continuous_EyesClosed_... .csv
#       video_EyesOpen_... .mp4 / video_EyesClosed_... .mp4
#       Frames_EyesOpen/ COP_EyesOpen_<tag>/ MAX_.../ COP4Q_.../  (+ Closed)
#       StaticInfo_EyesOpen.json / StaticInfo_EyesClosed.json
#       spot_marching_analysis.json        areas, angles, distances (per frame)
#       Angle_Frames/Open|Closed/frame_NNNNN.png
#       Postural/                          the follow-up Postural test (optional)
#
# The marching recording is stored in exactly the same layout as a Postural
# session, so Mid-Frame Overview reads it with load_postural_files().

SPOT_BASELINE_IMAGE = "baseline_Heatmap_Static.png"
SPOT_ANALYSIS_JSON = "spot_marching_analysis.json"
SPOT_POSTURAL_DIR = "Postural"


def spot_postural_path(spot_path):
    """<spot session>/Postural if a follow-up Postural test was recorded, else None."""
    path = os.path.join(spot_path, SPOT_POSTURAL_DIR)
    return path if os.path.isdir(path) else None


def find_spot_baseline(spot_path):
    """{"render": baseline drawn like a frame, "snapshot": static capture PNG, "adc": raw matrix CSV}."""
    out = {"render": None, "snapshot": None, "adc": None, "cop": None, "cop4q": None, "max": None}
    try:
        names = sorted(os.listdir(spot_path))
    except OSError:
        return out
    for n in names:
        lower = n.lower()
        full = os.path.join(spot_path, n)
        if not os.path.isfile(full):
            continue
        if lower == SPOT_BASELINE_IMAGE.lower():
            out["render"] = full
        elif lower == "baseline_cop.png":
            out["cop"] = full
        elif lower == "baseline_cop4q.png":
            out["cop4q"] = full
        elif lower == "baseline_max.png":
            out["max"] = full
        elif lower == "baseline_adc_posturalmid.csv":
            out["adc"] = full                    # v38.3: the chosen baseline is the Postural eyes-open middle frame
        elif lower.startswith("snapshot_adc_static") and lower.endswith(".csv"):
            out["adc"] = out["adc"] or full
        elif (lower.startswith("snapshot_heatmap_static") and lower.endswith(".png")
              and not lower.endswith(("_cop.png", "_max.png", "_cop_cg.png"))):
            out["snapshot"] = out["snapshot"] or full
    return out


# ============================================================
# RAW ADC MATRICES (v30: hover read-out)
# ============================================================

def find_continuous_csv(session_path, eye):
    """Raw recording of one eye (continuous_EyesOpen_*.csv / continuous_EyesClosed_*.csv), or None."""
    key = "continuous_eyesopen" if eye == "open" else "continuous_eyesclosed"
    try:
        names = sorted(os.listdir(session_path))
    except OSError:
        return None
    for name in names:
        lower = name.lower()
        if lower.startswith(key) and lower.endswith(".csv"):
            return os.path.join(session_path, name)
    return None


def read_continuous_matrices(csv_path):
    """Raw 16 x 16 ADC matrices of a continuous_*.csv in recording order (frame i = matrix i).

    The capture writes 16 rows per matrix (Row_Index 0..15, then Col_0..Col_15). A matrix starts at
    Row_Index 0; an incomplete or out-of-order block is skipped. [] if the file can't be read.
    """
    if not csv_path or not os.path.isfile(csv_path):
        return []
    try:
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=range(2, 19), ndmin=2)
    except Exception:
        return []
    out, block = [], []
    for row in data:
        idx = int(round(row[0]))
        if idx == 0:
            block = []
        if idx != len(block):
            block = []
            continue
        block.append(row[1:])
        if len(block) == 16:
            out.append(np.asarray(block, dtype=float))
            block = []
    return out


def load_spot_overview_files(spot_path):
    """The marching recording in the interface Mid-Frame Overview expects (same as Postural)."""
    files = load_postural_files(spot_path)
    if files.weight_kg is None:
        info = read_session_info(spot_path)
        files.weight_kg = info.get("weight_kg")
    return files


def load_postural_files(postural_path):
    open_video, close_video = find_postural_videos(postural_path)
    folders, files = {}, {}
    for label, keyword in ROW_KINDS:
        for eye in EYES:
            folder = find_postural_subfolder(postural_path, keyword, eye)
            folders[(label, eye)] = folder
            files[(label, eye)] = list_images(folder)
    static_info = {}
    for eye, key in (("open", "StaticInfo_EyesOpen.json"), ("closed", "StaticInfo_EyesClosed.json")):
        candidate = os.path.join(postural_path, key)
        static_info[eye] = candidate if os.path.isfile(candidate) else None
    info = read_session_info(postural_path)
    subject, weight = extract_subject_weight(postural_path, info)
    return PosturalFiles(
        path=postural_path,
        open_csv=os.path.join(postural_path, "Eyes_open_CG_variation_csv.csv"),
        close_csv=os.path.join(postural_path, "Eyes_close_CG_variation_csv.csv"),
        open_video=open_video,
        close_video=close_video,
        folders=folders,
        files=files,
        static_info=static_info,
        info=info,
        subject=subject,
        weight_kg=weight,
    )


# ============================================================
# CG DEVIATION CSV
# ============================================================

def read_deviation_csv(csv_path):
    """{"x": array, "y": array} from Deviation_x_mm / Deviation_y_mm, or None."""

    if not csv_path or not os.path.isfile(csv_path):
        return None

    xs, ys = [], []
    feet = {"left_x": [], "left_y": [], "right_x": [], "right_y": []}
    columns = {"left_x": "Left_COP_x_mm", "left_y": "Left_COP_y_mm",
               "right_x": "Right_COP_x_mm", "right_y": "Right_COP_y_mm"}
    has_feet = False

    def num(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return float("nan")

    try:
        with open(csv_path, mode="r", newline="") as f:
            reader = csv.DictReader(f)
            has_feet = all(c in (reader.fieldnames or []) for c in columns.values())
            for row in reader:
                try:
                    x = float(row["Deviation_x_mm"])
                    y = float(row["Deviation_y_mm"])
                except (KeyError, ValueError, TypeError):
                    continue
                xs.append(x)
                ys.append(y)
                if has_feet:
                    for key, col in columns.items():
                        feet[key].append(num(row.get(col)))
    except Exception:
        return None

    out = {"x": np.array(xs), "y": np.array(ys)}
    if has_feet:
        # v26+: left / right foot COP from the same pipeline, frame centre and mm scale
        out.update({k: np.array(v, dtype=float) for k, v in feet.items()})
    return out


def trim_deviation(dev_x, dev_y):
    """Drop the first/last 2 samples (settling frames) when there's enough data."""

    if dev_x is None or dev_y is None:
        return np.array([]), np.array([])
    if len(dev_x) > 4:
        return dev_x[2:-2], dev_y[2:-2]
    return dev_x, dev_y


# ============================================================
# v38.3: HEIGHT IN FEET + INCHES (session files always store cm)
# ============================================================

def parse_number(text):
    """float of a typed number ("5", "5.5", "5,5"); None if empty, not a number or negative."""
    try:
        value = float(str(text).strip().replace(",", "."))
    except (TypeError, ValueError):
        return None
    return value if value >= 0 else None


def ft_in_to_cm(feet, inches=0.0):
    """Height in cm (1 decimal) of feet + inches; None when that is not a height."""
    total = float(feet or 0) * 12.0 + float(inches or 0)
    return round(total * 2.54, 1) if total > 0 else None


def cm_to_ft_in(cm):
    """(feet, inches to 1 decimal) of a height in cm."""
    total = float(cm) / 2.54
    feet = int(total // 12)
    inches = round(total - feet * 12, 1)
    if inches >= 12.0:
        feet, inches = feet + 1, 0.0
    return feet, inches
