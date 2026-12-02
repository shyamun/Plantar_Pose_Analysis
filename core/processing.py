"""
core/processing.py  -  v38 Data Processing

Why
---
Up to v37 every test was fully processed the moment it was recorded: every recorded matrix became four
480 x 480 PNGs (Frames / COP / MAX / COP 4Q), plus annotated angle frames for Spot Marching. A Spot
Marching session with its Postural test came to 200-400 MB - about 99 % of it pictures that can be drawn
again at any time from the raw recording.

v38 splits a session folder into two kinds of files.

KEPT PERMANENTLY - written while collecting; "Delete processed data" never touches them
    session_info_*.csv                     subject, demographics, ADC threshold
    continuous_EyesOpen/EyesClosed_*.csv   EVERY raw matrix received - the exact source of every number
    video_*.mp4                            the recording as a video (Videos tab)
    recording_meta.json                    frame times, fps, mode, ADC threshold, gaussian sigma
    snapshot_Heatmap_*.png                 the static image (Static test, Spot Marching baseline capture,
    snapshot_ADC_* / snapshot_Voltage_*    manual snapshots) and its raw matrix
    baseline_Heatmap_Static.png            Spot Marching baseline drawn like a recorded frame
    Dynamic sessions                       everything (they never stored per-frame pictures)
    any file this module does not know     never deleted

PROCESSED - made by "Process", removed by "Delete processed data"
    Frames_Eyes*/  COP_Eyes*/  MAX_Eyes*/  COP4Q_Eyes*/  Angle_Frames/
    Eyes_open/close_CG_variation_csv.csv and _plot.png, StaticInfo_EyesOpen/EyesClosed.json
    spot_marching_analysis.json, baseline_COP / _MAX / _COP4Q.png
    Static: pressure_results_Static.xlsx, Static_*_pressure.png / _NxN_pressure.xlsx,
            snapshot_Heatmap_Static_*_COP / _MAX / _COP_CG.png, snapshot_AreaMarked_*.png
    processing_state.json                  bookkeeping: finished / interrupted, temporary / permanent

Processing draws the frames again from the raw CSV with the renderer, ADC threshold and gaussian sigma the
session was recorded with, then runs the unchanged v37 pipeline - the processed files are the ones v37 wrote at
collection time (tests/test_v38_processing.py). The video is NOT the source: it is compressed (mp4v), which
shifts colours and would change the decoded pressures and contact areas.

"Remove background" is taken from Settings when you press Process (a look of the pictures, not a number:
the decoder reads white as no contact).

"Delete processed data" is refused when something it would delete can't be made again exactly (e.g. an
old session whose frames have no raw CSV behind them) - those frames are the only copy.

v38.2 - ONE progress per session: processing_steps() lists the steps Process runs for a session (Static 2,
Postural 3 per recorded eye, Spot Marching 3 per recorded eye of the marching and of its Postural test + 2
analysis steps, one more first when old processed data is removed). process_session() reports the WHOLE run as
progress(done, total, text) with total = steps x STEP_UNITS: every step gets the same share, the bar moves
through that share as the step's frames are done, and it never goes back (step_position / progress_caption:
"Step 3 of 6 · 41 %").
"""

import json
import os
import re
import shutil
import socket
import stat
import threading
import time
import warnings
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from core import parallel
from core import render as RND
from core import sessions as S

STATE_FILE = "processing_state.json"
STATE_VERSION = 1
KINDS = ("static", "postural", "spot_marching")            # sessions with processed data
TEST_KEY = {"static": "static", "postural": "postural", "spot_marching": "spot"}   # Settings keys

# ---- processed files and folders (lower-case names, directly inside a session / Postural folder)
_PROCESSED_DIR_PREFIXES = ("frames_eyes", "cop_eyes", "max_eyes", "cop4q_eyes")
_PROCESSED_DIRS = ("angle_frames",)
_PROCESSED_FILES = (
    re.compile(r"^eyes_(open|close|closed)_cg_variation_(csv\.csv|plot\.png)$"),
    re.compile(r"^staticinfo_eyes(open|closed)\.json$"),
    re.compile(r"^spot_marching_analysis\.json$"),
    re.compile(r"^baseline_(cop|max|cop4q)\.png$"),
    re.compile(r"^pressure_results_static\.xlsx$"),
    re.compile(r"^static_.+_pressure\.(png|xlsx)$"),
    re.compile(r"^snapshot_heatmap_.+_(cop|max|cop_cg)\.png$"),
    re.compile(r"^snapshot_areamarked.*\.png$"),
)
_CONTINUOUS = re.compile(r"^continuous_eyes(open|closed)_(.+)_(\d{2}-\d{2}-\d{4}_\d{2}-\d{2}(?:-\d{2})?)\.csv$", re.I)

_STATE_LOCK = threading.Lock()


def is_processed_name(name, is_dir):
    """True for a file / folder name that Process creates (see the module docstring)."""
    lower = name.lower()
    if is_dir:
        return lower in _PROCESSED_DIRS or lower.startswith(_PROCESSED_DIR_PREFIXES)
    return any(rx.match(lower) for rx in _PROCESSED_FILES)


def _eye_of(name):
    """"open" / "closed" for per-eye processed entries, None for the others."""
    lower = name.lower()
    if "eyesopen" in lower or lower.startswith("eyes_open"):
        return "open"
    if "eyesclosed" in lower or lower.startswith("eyes_close"):
        return "closed"
    return None


def folders(path, kind):
    """The folders of one session that hold recordings: the session, plus Postural/ for Spot Marching."""
    out = [path]
    if kind == "spot_marching":
        sub = S.spot_postural_path(path)
        if sub:
            out.append(sub)
    return out


def processed_entries(path, kind):
    """Absolute paths of the processed files / folders of a session (not the state file)."""
    if kind not in KINDS:
        return []
    out = []
    for folder in folders(path, kind):
        try:
            with os.scandir(folder) as it:
                for e in it:
                    if e.name.lower() == STATE_FILE:
                        continue
                    try:
                        is_dir = e.is_dir(follow_symlinks=False)
                    except OSError:
                        continue
                    if is_processed_name(e.name, is_dir):
                        out.append(e.path)
        except OSError:
            continue
    return sorted(out)


# ============================================================
# SIZES
# ============================================================

def tree_size(path):
    """Bytes of a file, or of every file below a folder."""
    try:
        if os.path.isfile(path):
            return os.path.getsize(path)
    except OSError:
        return 0
    total = 0
    stack = [path]
    while stack:
        d = stack.pop()
        try:
            with os.scandir(d) as it:
                for e in it:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        else:
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def sizes(path, kind):
    """{"processed", "kept", "total", "raw": bytes, "videos": count} of a session (walks the folder)."""
    processed = sum(tree_size(p) for p in processed_entries(path, kind))
    total = tree_size(path)
    videos = 0
    raw = 0
    for folder in folders(path, kind):
        try:
            with os.scandir(folder) as it:
                for e in it:
                    if not e.is_file():
                        continue
                    lower = e.name.lower()
                    if lower.endswith((".mp4", ".avi")):
                        videos += 1
                    elif lower.startswith(("continuous_", "snapshot_adc", "snapshot_voltage")) and lower.endswith(".csv"):
                        raw += e.stat().st_size
        except OSError:
            continue
    return {"processed": processed, "kept": max(0, total - processed), "total": total, "videos": videos, "raw": raw}


def human_size(n):
    n = float(n or 0)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024.0
    return f"{n:.1f} TB"


# ============================================================
# STATE FILE
# ============================================================

def read_state(path):
    try:
        with open(os.path.join(path, STATE_FILE), "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def write_state(path, fresh=False, **fields):
    """Update processing_state.json (written first by Process and deleted last by Delete); fresh=True starts
    a new file instead of updating the old one."""
    with _STATE_LOCK:
        data = {} if fresh else (read_state(path) or {})
        data.update(fields)
        data["version"] = STATE_VERSION
        tmp = os.path.join(path, STATE_FILE + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1)
        for attempt in range(10):
            try:
                os.replace(tmp, os.path.join(path, STATE_FILE))
                break
            except PermissionError:                 # Windows: the file is being read this very moment
                if attempt == 9:
                    raise
                time.sleep(0.05)
        return data


def is_temporary(path):
    st = read_state(path)
    return bool(st and st.get("temporary"))


def set_permanent(path):
    """Keep a temporarily processed session (it is no longer deleted when you leave it)."""
    if read_state(path) is not None:
        write_state(path, temporary=False, kept=_now())


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _host():
    try:
        return socket.gethostname()
    except Exception:
        return ""


def _pid_alive(pid):
    """True if process `pid` is running on this computer (unknown -> True, so nothing is deleted by mistake)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.restype = ctypes.c_void_p
            k32.OpenProcess.argtypes = (ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32)
            k32.GetExitCodeProcess.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32))
            k32.CloseHandle.argtypes = (ctypes.c_void_p,)
            handle = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return ctypes.get_last_error() == 5             # access denied: it exists
            try:
                code = ctypes.c_uint32()
                if k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return code.value == 259                    # STILL_ACTIVE
                return True
            finally:
                k32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def left_over_temporary(path, live_paths=()):
    """True if the session's processed data is temporary and no running copy of the app is showing it
    (the app was closed hard, crashed, or the PC lost power) - it should be deleted."""
    st = read_state(path)
    if not st or not st.get("temporary"):
        return False
    if os.path.normcase(os.path.abspath(path)) in live_paths:
        return False
    host = st.get("host")
    if host and host != _host():
        return False                                  # another PC's copy of the app cleans up its own
    pid = st.get("owner_pid")
    if pid is None:
        return True
    try:
        if int(pid) == os.getpid():
            return True                               # this app owns it but no longer shows it (or pid reuse)
    except (TypeError, ValueError):
        return True
    return not _pid_alive(pid)


# ============================================================
# RAW DATA
# ============================================================

def read_continuous_recording(csv_path):
    """([elapsed_s ...], [16 x 16 matrix ...]) of a continuous_*.csv, in recording order.

    The capture writes 16 rows per matrix (Timestamp, Elapsed_Sec, Row_Index 0..15, Col_0..Col_15) with the
    same Elapsed_Sec on every row of a matrix. Same block rule as core.sessions.read_continuous_matrices (an
    incomplete or out-of-order block is skipped).
    """
    if not csv_path or not os.path.isfile(csv_path):
        return [], []
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")             # an empty phase (header only) is not an error
            data = np.loadtxt(csv_path, delimiter=",", skiprows=1, usecols=range(1, 19), ndmin=2)
    except Exception:
        return [], []
    times, mats, block, block_t = [], [], [], None
    for row in data:
        idx = int(round(row[1]))
        if idx == 0:
            block, block_t = [], float(row[0])
        if idx != len(block):
            block = []
            continue
        block.append(row[2:])
        if len(block) == 16:
            mats.append(np.asarray(block, dtype=float))
            times.append(block_t)
            block = []
    return times, mats


def _has_rows(csv_path, matrices=2):
    """Cheap check: the CSV holds at least `matrices` x 16 data rows (two complete matrices by default)."""
    if not csv_path:
        return False
    try:
        with open(csv_path, "rb") as f:
            for n, _line in enumerate(f):
                if n >= 16 * matrices:              # line 0 is the header
                    return True
        return False
    except OSError:
        return False


def recording_eyes(folder):
    """{"open": csv path, "closed": csv path} of the raw recordings in one folder (empty phases left out)."""
    out = {}
    for eye in ("open", "closed"):
        p = S.find_continuous_csv(folder, eye)
        if p and _has_rows(p):
            out[eye] = p
    return out


def _tag_and_stamp(folder, csv_paths, session_root):
    """(subject tag, recording time stamp) from continuous_<Eye>_<tag>_<stamp>.csv, else session_info / folder."""
    for p in csv_paths:
        m = _CONTINUOUS.match(os.path.basename(p))
        if m:
            return m.group(2), m.group(3)
    info = S.read_session_info(folder) or S.read_session_info(session_root)
    patient = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(session_root))))
    return f"{info.get('name') or patient}_{info.get('weight_kg')}kg", os.path.basename(os.path.abspath(session_root))


def read_recording(folder, session_root=None):
    """(samples {"EYES_OPEN": [(t, matrix), ...], ...}, tag, stamp) of a recording folder."""
    session_root = session_root or folder
    samples = {}
    names = []
    raw = recording_eyes(folder)
    for eye, phase in (("open", "EYES_OPEN"), ("closed", "EYES_CLOSED")):
        p = raw.get(eye)
        if not p:
            continue
        times, mats = read_continuous_recording(p)
        if len(mats) >= 2:
            samples[phase] = list(zip(times, mats))
            names.append(p)
    tag, stamp = _tag_and_stamp(folder, names, session_root)
    return samples, tag, stamp


def _weight(*folders_):
    for folder in folders_:
        if folder:
            w = S.read_session_info(folder).get("weight_kg")
            if w:
                return float(w)
    for folder in folders_:
        if folder:
            _, w = S.extract_subject_weight(folder)
            if w:
                return float(w)
    return None


def _meta(folder):
    try:
        with open(os.path.join(folder, "recording_meta.json"), "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def session_threshold(folder, session_root=None):
    """ADC threshold a recording was made with: its recording_meta.json / session_info, else the session's
    (the Postural folder of a Spot Marching session uses the Spot session's), else 0 (before v29)."""
    for f in (folder, session_root):
        if not f:
            continue
        value = _meta(f).get("adc_threshold")
        if value is None:
            value = S.read_session_info(f).get("adc_threshold")
        if value is not None:
            return RND.clean_adc_threshold(value, 0)
    return 0


def _snapshot_is_blank(static_files):
    """True when the Static capture holds no sensor data at all (an all-zero placeholder)."""
    adc = static_files.get("adc_csv")
    if not adc:
        return False
    try:
        return float(np.max(np.loadtxt(adc, delimiter=",", ndmin=2))) <= 0.0
    except Exception:
        return False


# ============================================================
# STATUS
# ============================================================

@dataclass
class Status:
    state: str                  # "processed" | "none" | "partial" | "n/a"
    temporary: bool = False     # made in "temporary" mode: deleted when you leave it / close the app
    interrupted: bool = False   # the last Process did not finish (state file "processing" / "failed" / ...)
    error: str = ""             # why the last Process failed
    can_process: bool = False
    can_delete: bool = False
    reason: str = ""            # why Process / Delete is not possible

    @property
    def viewable(self):
        return self.state in ("processed", "n/a")


def _folder_complete(folder, eyes):
    """Every recorded eye of a folder has its CG CSV and its frames."""
    if not eyes:
        return False
    for eye in eyes:
        csv_path = os.path.join(folder, "Eyes_open_CG_variation_csv.csv" if eye == "open" else "Eyes_close_CG_variation_csv.csv")
        frames = S.find_postural_subfolder(folder, "frames", eye)
        if not os.path.isfile(csv_path) or not S.list_images(frames):
            return False
    return True


def _recorded_eyes(folder):
    """Eyes with a raw recording - or, for old sessions without raw CSVs, with frames."""
    eyes = list(recording_eyes(folder))
    if not eyes:
        eyes = [e for e in ("open", "closed") if S.list_images(S.find_postural_subfolder(folder, "frames", e))]
    return eyes


def _static_complete(path):
    try:
        names = [n.lower() for n in os.listdir(path)]
    except OSError:
        return False
    return ("pressure_results_static.xlsx" in names
            and any(n.startswith("snapshot_heatmap") and n.endswith("_max.png") for n in names)
            and any(n.startswith("snapshot_heatmap") and n.endswith("_cop_cg.png") for n in names))


def _complete(path, kind):
    if kind == "static":
        return _static_complete(path)
    if kind == "postural":
        return _folder_complete(path, _recorded_eyes(path))
    if kind == "spot_marching":
        if not _folder_complete(path, _recorded_eyes(path) or ["open"]):
            return False
        if not os.path.isfile(os.path.join(path, S.SPOT_ANALYSIS_JSON)):
            return False
        sub = S.spot_postural_path(path)
        if sub and (recording_eyes(sub) or S.list_images(S.find_postural_subfolder(sub, "frames", "open"))):
            return _folder_complete(sub, _recorded_eyes(sub))
        return True
    return True


def _raw_problem(path, kind):
    """"" if the session can be processed from what is kept permanently, else the reason."""
    if kind == "static":
        files = S.find_static_files(path)
        if not files.get("frame"):
            return "This Static session has no snapshot heatmap image (snapshot_Heatmap_Static_*.png)."
        if _snapshot_is_blank(files):
            return "The snapshot holds no sensor data (all zero - no frame was received from the mat)."
        return ""
    if not recording_eyes(path):
        return "This session has no raw recording (continuous_Eyes*_*.csv with two or more matrices)."
    if kind == "spot_marching":
        b = S.find_spot_baseline(path)
        if not (b.get("render") or b.get("adc") or b.get("snapshot")):
            return "This Spot Marching session has no baseline (baseline image or snapshot_ADC_Static CSV)."
    return ""


def _delete_problem(path, kind, entries, thorough=False):
    """"" if everything in `entries` can be made again exactly by Process, else the reason."""
    if kind == "static":
        return "" if S.find_static_files(path).get("frame") else \
            "The snapshot heatmap image is missing - the processed pictures are the only copy."
    for folder in folders(path, kind):
        mine = [e for e in entries if os.path.dirname(e) == folder]
        eyes = {_eye_of(os.path.basename(e)) for e in mine} - {None}
        if any(os.path.basename(e).lower() == "angle_frames" for e in mine):
            for sub in ("Open", "Closed"):
                if os.path.isdir(os.path.join(folder, "Angle_Frames", sub)):
                    eyes.add(sub.lower())
        raw = recording_eyes(folder)
        where = "Postural test" if folder != path else "session"
        for eye in sorted(eyes):
            if eye not in raw:
                return (f"The eyes-{eye} frames of this {where} have no raw recording behind them - "
                        f"they are the only copy, so they are kept.")
            if thorough:
                frames = S.list_images(S.find_postural_subfolder(folder, "frames", eye))
                _times, mats = read_continuous_recording(raw[eye])
                if len(mats) < 2 or len(mats) < len(frames):
                    return (f"The raw eyes-{eye} recording of this {where} holds fewer matrices ({len(mats)}) "
                            f"than there are frames ({len(frames)}) - the frames are kept.")
    if kind == "spot_marching" and any(os.path.dirname(e) == path for e in entries):
        b = S.find_spot_baseline(path)
        if not (b.get("render") or b.get("adc")):
            return "The Spot Marching baseline can't be drawn again (no baseline image or ADC CSV)."
    return ""


def session_status(path, kind):
    """Status of one session folder - only cheap file checks (fine on the GUI thread)."""
    if kind not in KINDS:
        return Status("n/a", reason="Dynamic sessions are analysed from the raw recording when they are saved and "
                                    "keep no per-frame pictures - there is nothing to process or delete.")
    st = read_state(path) or {}
    entries = processed_entries(path, kind)
    interrupted = st.get("status") in ("processing", "failed", "cancelled")
    if not interrupted and _complete(path, kind):
        state = "processed"
    elif entries or interrupted:
        state = "partial"
    else:
        state = "none"
    raw_problem = _raw_problem(path, kind)
    del_problem = _delete_problem(path, kind, entries) if entries else ""
    return Status(state, temporary=bool(st.get("temporary")) and bool(entries), interrupted=interrupted,
                  error=str(st.get("error") or "") if st.get("status") == "failed" else "",
                  can_process=not raw_problem and not del_problem,
                  can_delete=bool(entries) and not del_problem,
                  reason=raw_problem or del_problem)


def quick_state(path, kind):
    """"processed" | "temporary" | "partial" | "none" | "n/a" for the session lists (a few cheap checks)."""
    if kind not in KINDS:
        return "n/a"
    try:
        st = read_state(path)
        entries = processed_entries(path, kind)
        if st:
            if st.get("status") in ("processing", "failed", "cancelled"):
                return "partial" if entries or st.get("status") == "processing" else "none"
            if st.get("status") == "done":
                if not entries:
                    return "none"
                return "temporary" if st.get("temporary") else "processed"
        if not entries:
            return "none"
        return "processed" if _complete(path, kind) else "partial"
    except Exception:
        return "none"


# ============================================================
# DELETE
# ============================================================

def _rm_tree(path, failed):
    def onerror(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)          # read-only files (Windows)
            func(p)
        except OSError:
            failed.append(p)
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path, onerror=onerror)
    else:
        try:
            os.remove(path)
        except OSError:
            try:
                os.chmod(path, stat.S_IWRITE)
                os.remove(path)
            except OSError:
                failed.append(path)


def delete_processed(path, kind, check=True):
    """Delete the processed files of a session (never raw data, videos or static images).

    check=True refuses (ValueError) when something would be lost for good (see _delete_problem).
    Returns (bytes freed, [paths that could not be deleted]). The state file goes last, and only when
    everything else is gone, so an interrupted delete is finished by the next clean-up.
    """
    if kind not in KINDS:
        return 0, []
    entries = processed_entries(path, kind)
    if check and entries:
        problem = _delete_problem(path, kind, entries, thorough=True)
        if problem:
            raise ValueError(problem)
    before = sum(tree_size(p) for p in entries)
    failed = []
    for p in entries:
        _rm_tree(p, failed)
    left = processed_entries(path, kind)
    if not left:
        for name in (STATE_FILE, STATE_FILE + ".tmp"):
            try:
                os.remove(os.path.join(path, name))
            except OSError:
                pass
    return max(0, before - sum(tree_size(p) for p in left)), failed


# ============================================================
# PROCESS
# ============================================================

def background_setting(test_key, settings=None):
    """(on, threshold) of "Remove background" for "static" / "postural" / "spot" (the global switch wins)."""
    if settings is None:
        try:
            import app_settings
            settings = app_settings._current
        except Exception:
            settings = {}
    if settings.get("remove_background"):
        return True, settings.get("remove_background_threshold", 50)
    return (bool(settings.get(f"{test_key}_remove_background", False)),
            settings.get(f"{test_key}_remove_background_threshold", 50))


# ---- v38.2: the steps of a Process run, and ONE progress for all of them
STEP_UNITS = 1000                       # progress units per step: a run goes from 0 to steps x STEP_UNITS
STEP_REMOVE = "Removing the previous processed data"
STEP_STATIC = ("Static · pressure table", "Static · COP / MAX / COP + CG")
FOLDER_PARTS = ("frames", "COP / MAX / CG", "COP 4Q / Static Info")     # posturography_module.process_recording
EYE_TITLES = (("open", "Eyes Open"), ("closed", "Eyes Closed"))
STEP_SPOT_FRAMES = "Spot Marching analysis · areas & angles"
STEP_SPOT_ANGLES = "Spot Marching analysis · Angle frames"


def folder_steps(folder, title):
    """The steps of one recording folder: frames, COP / MAX / CG and COP 4Q / Static Info of every recorded eye."""
    eyes = recording_eyes(folder)
    return [f"{title} · {eye_title}: {part}" for eye, eye_title in EYE_TITLES if eye in eyes for part in FOLDER_PARTS]


def processing_steps(path, kind):
    """The steps Process runs for this session, in order (cheap file checks - fine on the GUI thread).

    Static 2 · Postural 3 per recorded eye (6) · Spot Marching 3 per recorded eye of the marching + 3 per recorded eye
    of its Postural test + 2 analysis steps; one more first when old processed data has to be removed.
    """
    if kind not in KINDS:
        return []
    steps = [STEP_REMOVE] if processed_entries(path, kind) else []
    if kind == "static":
        steps += list(STEP_STATIC)
    elif kind == "postural":
        steps += folder_steps(path, "Postural")
    else:
        steps += folder_steps(path, "Spot Marching")
        sub = S.spot_postural_path(path)
        if sub and recording_eyes(sub):
            steps += folder_steps(sub, "Postural test")
        steps += [STEP_SPOT_FRAMES, STEP_SPOT_ANGLES]
    return steps


def step_position(done, total):
    """(step, steps) of a progress (done, total) of process_session - "Step <step> of <steps>", step 1-based."""
    steps = max(1, int(total) // STEP_UNITS)
    return min(steps, max(0, int(done)) // STEP_UNITS + 1), steps


def progress_caption(done, total):
    """"Step 3 of 6 · 41 %" for a progress (done, total) of process_session; "" while it has no steps yet
    (waiting, starting, cancelling)."""
    if int(total) < STEP_UNITS:
        return ""
    step, steps = step_position(done, total)
    return f"Step {step} of {steps} · {int(100 * min(max(int(done), 0), int(total)) / int(total))} %"


class SmoothProgress:
    """v38.9: what a progress bar shows for a run of process_session. It follows the real progress (eases up to it)
    and, when no update has come for QUIET_S (a step without a frame count, the worker start-up, writing the plots),
    keeps creeping slowly inside the running step - never past CREEP_SHARE of that step, never backwards - so the bar
    does not stand still. tick(dt) -> the value to show (None while there are no steps)."""

    QUIET_S = 0.6
    CREEP_SHARE = 0.9
    CREEP_RATE = 0.12            # share of the remaining room per second while creeping

    def __init__(self):
        self.reset()

    def reset(self):
        self.shown, self.target, self.total, self.quiet = 0.0, 0, 0, 0.0

    def update(self, done, total):
        done, total = int(done), int(total)
        if total != self.total:                  # a new run (or the plan grew): start from the real value
            self.shown = float(min(done, self.shown)) if self.total else float(done)
            self.target = done
        self.total, self.target, self.quiet = total, max(self.target, done), 0.0

    def tick(self, dt):
        if self.total < STEP_UNITS:
            return None
        self.quiet += dt
        if self.shown < self.target:
            self.shown = min(self.target, self.shown + max(STEP_UNITS * dt, (self.target - self.shown) * min(1.0, 8 * dt)))
        elif self.quiet >= self.QUIET_S and self.target < self.total:
            step, _steps = step_position(self.target, self.total)
            cap = (step - 1 + self.CREEP_SHARE) * STEP_UNITS
            if self.shown < cap:
                self.shown += (cap - self.shown) * min(1.0, self.CREEP_RATE * dt)
        self.shown = min(max(self.shown, 0.0), float(self.total))
        return int(self.shown)


class _Report:
    """Turns the steps of ONE Process run and their per-frame counts into one progress (v38.2).

    plan             the step texts of the run (processing_steps); every step gets the same share of the bar
    stage(text)      a step starts - `text` is its entry in the plan; a planned step that never runs (a phase
                     without data) is passed over, a text that isn't planned counts as the next step
    enter(text)      stage(text) unless that step is the one running
    __call__(d, t)   the running step has done d of its t items (frames) - parallel.scope() calls it
    finish()         everything is done: the bar is full

    progress(done, total, text) gets the WHOLE run: total = steps x STEP_UNITS, done = the steps finished x
    STEP_UNITS + the part of the running step - never less than before - and the text of the running step.
    """

    def __init__(self, progress, plan=()):
        self.progress = progress
        self.plan = list(plan) or ["Processing"]
        self.steps = len(self.plan)
        self.total = self.steps * STEP_UNITS
        self.index = -1
        self.text = ""
        self.done = 0

    def stage(self, text):
        later = self.plan[self.index + 1:]
        i = self.index + 1 + later.index(text) if text in later else self.index + 1
        self.index = min(i, self.steps - 1)            # more steps than planned: they share the last part
        self.text = text
        self._emit(self.index * STEP_UNITS)

    def enter(self, text):
        if self.index < 0 or self.text != text:
            self.stage(text)

    def __call__(self, done, total, text=None):
        if self.index < 0:
            self.index, self.text = 0, self.text or self.plan[0]
        try:
            part = min(1.0, max(0.0, float(done) / float(total))) if total else 0.0
        except (TypeError, ValueError):
            part = 0.0
        self._emit(self.index * STEP_UNITS + int(part * STEP_UNITS))

    def finish(self):
        self._emit(self.total)

    def _emit(self, units):
        self.done = max(self.done, min(int(units), self.total))
        if self.progress:
            try:
                self.progress(self.done, self.total, self.text)
            except Exception:
                pass


def _process_folder(folder, session_root, mode, weight, report, background, title):
    """Frames, COP / MAX / CG / COP 4Q and Static Info of one recording folder, from its raw CSVs."""
    import posturography_module as PM
    samples, tag, stamp = read_recording(folder, session_root)
    if not samples:
        raise ValueError(f"{title}: no raw recording with two or more matrices.")
    if not weight:
        raise ValueError(f"{title}: the subject's weight is unknown (session_info).")
    sigma = _meta(folder).get("gaussian_sigma")
    if sigma is None and folder != session_root:
        sigma = _meta(session_root).get("gaussian_sigma")
    with RND.overrides(white=background, sigma=sigma):
        ok = PM.process_recording(folder, tag, stamp, samples, weight, status=lambda _m: None, mode=mode,
                                  adc_threshold=session_threshold(folder, session_root), frames=True,
                                  video="missing", meta="missing",
                                  on_stage=lambda text: report.stage(f"{title} · {text}"))
    if not ok:
        raise RuntimeError(f"{title}: the COP / MAX / CG step failed.")


def _process_static(path, report, background):
    import snapshot_analysis_module
    import static_result_module
    files = S.find_static_files(path)
    image = files.get("frame")
    info = S.read_session_info(path)
    weight = info.get("weight_kg") or S.static_weight_kg(None, image, info)
    if not weight:
        raise ValueError("The subject's weight is unknown (session_info), so the pressures can't be computed.")
    stem = os.path.splitext(os.path.basename(image))[0]
    base_name = stem[len("snapshot_Heatmap_"):] if stem.lower().startswith("snapshot_heatmap_") else stem
    with RND.overrides(white=background):
        report.stage(STEP_STATIC[0])
        snapshot_analysis_module.analyze_static_snapshot(image_path=image, base_name=base_name, weight_kg=float(weight),
                                                          output_folder=path, subject_name=info.get("name"))
        parallel.check_cancel()
        report.stage(STEP_STATIC[1])
        result = static_result_module.process_static_image(file_path=image, output_folder=path)
    if not result.get("success"):
        raise RuntimeError(str(result.get("error") or "The static analysis failed."))


def process_session(path, kind, *, temporary=False, background=None, progress=None, cancel=None, job_id=None):
    """Create the processed files of one session from what is kept permanently. Blocking; run it on a worker.

    temporary   stored in processing_state.json: the Data Processing page deletes the files again when you
                leave the session / close the app
    background  (on, threshold) of "Remove background" for every folder, None = Settings of each test
                (Spot Marching folder: Spot settings; its Postural folder: Postural settings)
    progress    progress(done, total, text) for the WHOLE run (v38.2): total = processing_steps() x STEP_UNITS,
                done goes from 0 to total and never back, text = the step that runs (progress_caption: "Step k of m")
    cancel      threading.Event - parallel.Cancelled is raised between two frames once it is set
    job_id      stored in processing_state.json, so the caller can tell whether this run got as far as
                writing anything (ValueError before that: nothing was changed)

    The previous processed files (complete or not) are deleted first, so nothing old is mixed in.
    """
    if kind not in KINDS:
        return {"ok": True, "skipped": True}
    status = session_status(path, kind)
    if not status.can_process:
        raise ValueError(status.reason or "This session can't be processed.")
    report = _Report(progress, processing_steps(path, kind))
    if processed_entries(path, kind):
        report.stage(STEP_REMOVE)
        delete_processed(path, kind, check=True)
    t0 = time.perf_counter()
    write_state(path, fresh=True, status="processing", temporary=bool(temporary), kind=kind, started=_now(),
                app="v38", owner_pid=os.getpid(), host=_host(), job=job_id)

    def bg(key):
        return background if background is not None else background_setting(key)

    try:
        with parallel.scope(cancel=cancel, progress=report):
            parallel.check_cancel()
            if kind == "static":
                _process_static(path, report, bg("static"))
            elif kind == "postural":
                _process_folder(path, path, "postural", _weight(path), report, bg("postural"), "Postural")
            else:
                import spot_marching_module as SM
                sub = S.spot_postural_path(path)
                weight = _weight(path, sub)
                _process_folder(path, path, "spot_marching", weight, report, bg("spot"), "Spot Marching")
                if sub and recording_eyes(sub):
                    _process_folder(sub, path, "postural", _weight(sub, path), report, bg("postural"),
                                    "Postural test")
                parallel.check_cancel()
                report.stage(STEP_SPOT_FRAMES)

                def analysis_progress(done, total, text=""):
                    if text == "Angle frames":                  # spot_marching_module.write_angle_frames
                        report.enter(STEP_SPOT_ANGLES)
                    report(done, total)

                with RND.overrides(white=bg("spot"), sigma=_meta(path).get("gaussian_sigma")):
                    b = S.find_spot_baseline(path)
                    if not b.get("render") and b.get("adc"):
                        SM.render_baseline(path)
                    SM.analyze_session(path, weight_kg=weight, progress=analysis_progress)
    except parallel.Cancelled:
        write_state(path, status="cancelled", finished=_now())
        raise
    except Exception as exc:
        write_state(path, status="failed", error=str(exc), finished=_now())
        raise
    report.finish()
    write_state(path, status="done", finished=_now(), seconds=round(time.perf_counter() - t0, 1))
    return {"ok": True, "seconds": time.perf_counter() - t0}


# ============================================================
# MANY SESSIONS
# ============================================================

def iter_sessions(base_directory):
    """Every SessionRef of the data folder."""
    for patient in S.scan_data_folder(base_directory) or []:
        for refs in patient.analyses.values():
            for ref in refs:
                yield ref


# Processed data per recorded matrix (Frames + COP + MAX + COP 4Q pictures, CG, Static Info, Spot Marching angle
# frames), measured on v37 sessions: Postural 343 KB, Spot Marching + Postural 332 KB. Static: ~0.4 MB per session.
PER_MATRIX_BYTES = 340 * 1024
STATIC_BYTES = 420 * 1024


def recorded_matrices(folder):
    """{"open": n, "closed": n} of the raw recordings of a folder (recording_meta.json, else the CSV)."""
    meta = _meta(folder)
    out = {}
    for eye, csv_path in recording_eyes(folder).items():
        phase = meta.get("EYES_OPEN" if eye == "open" else "EYES_CLOSED") or {}
        try:
            n = int(phase.get("count") or len(phase.get("elapsed") or []))
        except (TypeError, ValueError):
            n = 0
        out[eye] = n or _count_matrices(csv_path)
    return out


def estimate_processed_bytes(path, kind):
    """About how much disk space Process will use for this session."""
    if kind == "static":
        return STATIC_BYTES
    if kind not in KINDS:
        return 0
    return PER_MATRIX_BYTES * sum(sum(recorded_matrices(f).values()) for f in folders(path, kind))


def free_space(path):
    """Free bytes on the drive of `path` (None if unknown)."""
    try:
        return shutil.disk_usage(path).free
    except OSError:
        return None


def batch_plan(status, action):
    """(can be included, what happens / why not) of one session for a batch: action "process" | "delete"."""
    if action == "process":
        if status.state == "processed":
            return (True, "Processed · temporary – will be kept") if status.temporary else (False, "Already processed")
        if status.can_process:
            return True, "Unfinished – processed again" if status.state == "partial" else "Not processed"
        return False, status.reason or "Can't be processed"
    if status.can_delete:
        if status.state == "partial":
            return True, "Unfinished processed data"
        return True, "Processed · temporary" if status.temporary else "Processed"
    return False, status.reason or "No processed data"


def survey(base_directory, action, progress=None, cancel=None):
    """[{"ref", "status", "eligible", "text", "bytes"}] of every Static / Postural / Spot Marching session for a batch
    (Settings -> Process / Delete multiple). bytes: about what Process will use, or what Delete will free.
    Walks the data folder - run it on a worker."""
    refs = [r for r in iter_sessions(base_directory) if r.kind in KINDS]
    out = []
    for i, ref in enumerate(refs, 1):
        if cancel is not None and cancel.is_set():
            break
        st = session_status(ref.path, ref.kind)
        eligible, text = batch_plan(st, action)
        size = 0
        if eligible and action == "process" and st.state != "processed":
            size = estimate_processed_bytes(ref.path, ref.kind)
        elif eligible and action == "delete":
            size = sum(tree_size(p) for p in processed_entries(ref.path, ref.kind))
        out.append({"ref": ref, "status": st, "eligible": eligible, "text": text, "bytes": size})
        if progress is not None:
            try:
                progress(i, len(refs))
            except Exception:
                pass
    return out


def storage_summary(base_directory, cancel=None):
    """Totals of the whole data folder (walks every session - run it on a worker):
    sessions, processed_sessions, processed_bytes, kept_bytes, deletable, deletable_bytes,
    to_process (not / not completely processed, can be), to_process_bytes (about), to_keep (temporary data)."""
    out = {"sessions": 0, "processed_sessions": 0, "processed_bytes": 0, "kept_bytes": 0,
           "deletable_bytes": 0, "deletable": 0, "to_process": 0, "to_process_bytes": 0, "to_keep": 0}
    for ref in iter_sessions(base_directory):
        if cancel is not None and cancel.is_set():
            break
        out["sessions"] += 1
        sz = sizes(ref.path, ref.kind)
        out["kept_bytes"] += sz["kept"]
        if ref.kind not in KINDS:
            continue
        st = session_status(ref.path, ref.kind)
        if sz["processed"]:
            out["processed_sessions"] += 1
            out["processed_bytes"] += sz["processed"]
            if st.can_delete:
                out["deletable"] += 1
                out["deletable_bytes"] += sz["processed"]
        eligible, _text = batch_plan(st, "process")
        if eligible and st.state == "processed":
            out["to_keep"] += 1
        elif eligible:
            out["to_process"] += 1
            out["to_process_bytes"] += estimate_processed_bytes(ref.path, ref.kind)
    return out


def _count_matrices(csv_path):
    """Complete 16-row matrices in a continuous_*.csv (counted from its line count - fast)."""
    try:
        with open(csv_path, "rb") as f:
            lines = sum(chunk.count(b"\n") for chunk in iter(lambda: f.read(1 << 20), b""))
        return max(0, lines - 1) // 16
    except OSError:
        return 0


def saved_summary(path, kind):
    """What a test saved while collecting (v38: nothing processed): {"raw" | "video" | "image" | "other" |
    "processed": [files, bytes], "recordings": [(folder title, eye, matrices, seconds or None)]}."""
    out = {key: [0, 0] for key in ("raw", "video", "image", "other", "processed")}
    out["recordings"] = []
    for folder in folders(path, kind) if kind in KINDS else [path]:
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        for e in entries:
            try:
                is_dir = e.is_dir(follow_symlinks=False)
                if is_processed_name(e.name, is_dir):
                    out["processed"][0] += 1
                    out["processed"][1] += tree_size(e.path)
                    continue
                if is_dir:
                    continue
                size = e.stat().st_size
            except OSError:
                continue
            lower = e.name.lower()
            if lower.endswith(".csv") and lower.startswith(("continuous_", "snapshot_adc", "snapshot_voltage")):
                key = "raw"
            elif lower.endswith((".mp4", ".avi")):
                key = "video"
            elif lower.endswith((".png", ".jpg", ".jpeg", ".bmp")):
                key = "image"
            else:
                key = "other"
            out[key][0] += 1
            out[key][1] += size
        meta = _meta(folder)
        title = "Postural test" if folder != path else {"spot_marching": "Spot Marching", "postural": "Postural"}.get(kind, "")
        for eye, csv_path in recording_eyes(folder).items():
            n = _count_matrices(csv_path)
            phase = meta.get("EYES_OPEN" if eye == "open" else "EYES_CLOSED") or {}
            seconds = None
            try:
                if phase.get("fps") and phase.get("count", 0) > 1:
                    seconds = (int(phase["count"]) - 1) / float(phase["fps"])
            except (TypeError, ValueError, ZeroDivisionError):
                seconds = None
            out["recordings"].append((title, eye, n, seconds))
    return out
