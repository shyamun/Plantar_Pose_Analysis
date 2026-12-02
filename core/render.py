"""
core/render.py

ONE place that turns a 16 x 16 sensor matrix into the heatmap image that the
rest of the pipeline decodes.

Before this module existed the same steps lived inside posturography_module
(video frames) while the Spot Marching baseline was saved by static_module
with matplotlib from the *raw* matrix. Those are two different images of the
same pressure, so a baseline foot area and a marching-frame foot area were
not comparable (see SPOT_MARCHING_IMPLEMENTATION.md, "Baseline rendering").

Every image whose foot area is compared with another one must come from
render_heatmap(). The steps are exactly the ones posturography_module has
always used for its video frames, plus step 0 (v29):

    0. ADC threshold (Settings, default 50): raw sensor values below it -> 0.
       This happens before anything is drawn, so every number calculated from
       the images (contact area, force, average / maximum pressure, COP, CG,
       angles, distances) only sees cells at or above the threshold. 0 = off.
       The raw ADC CSV files keep the values exactly as received.
    1. noise floor: values below (min + 12) -> 0, then subtract the minimum
    2. gaussian smoothing, sigma 0.6 (in sensor cells)
    3. per-frame scaling: vmax = frame maximum if > 15, else 50
    4. 0..255, cubic up-sampling 16 -> RECORDING_SIZE px, vertical flip
       (row 0 of the matrix is drawn at the bottom, like origin="lower")
    5. OpenCV JET colour map
    6. optional (Settings -> "Remove background", files on disk only): the
       no-contact background is painted white - only levels that every
       calculation already treats as no contact (core.pressure.background_cutoff),
       and the decoder reads white as no contact, so no number changes.
"""

import json
import math
import os
import threading
from contextlib import contextmanager

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from core import pressure as P

_WHITE_BACKGROUND = {"on": False, "threshold": None}

# v38: per-THREAD overrides for one job (saving a recording, processing a session). A test that is being
# recorded and a session that is being processed in the background can each use their own "Remove
# background" switch and gaussian sigma without changing the app-wide values the other one is using.
_LOCAL = threading.local()


def set_white_background(on, threshold=None):
    """Configure optional white background and its 0..255 image-intensity cutoff."""
    _WHITE_BACKGROUND["on"] = bool(on)
    if threshold is not None:
        try: _WHITE_BACKGROUND["threshold"] = int(max(0, min(255, int(threshold))))
        except (TypeError, ValueError): _WHITE_BACKGROUND["threshold"] = None


def _white():
    local = getattr(_LOCAL, "white", None)
    return local if local is not None else _WHITE_BACKGROUND


def white_background_enabled():
    return bool(_white()["on"])


def _white_threshold():
    return _white().get("threshold")


def _clean_white(on, threshold):
    try:
        thr = int(max(0, min(255, int(threshold)))) if threshold is not None else None
    except (TypeError, ValueError):
        thr = None
    return {"on": bool(on), "threshold": thr}


@contextmanager
def overrides(white=None, sigma=None):
    """Use these settings for everything drawn on THIS thread (and the worker processes it starts).

    white   (on, threshold) of "Remove background", or None = the app-wide setting
    sigma   gaussian sigma (cells) the session was recorded with, or None = Settings -> gaussian sigma
    """
    previous = (getattr(_LOCAL, "white", None), getattr(_LOCAL, "sigma", None))
    if white is not None:
        _LOCAL.white = _clean_white(*white)
    if sigma is not None:
        try:
            _LOCAL.sigma = max(0.0, float(sigma))
        except (TypeError, ValueError):
            pass
    try:
        yield
    finally:
        _LOCAL.white, _LOCAL.sigma = previous


def local_overrides():
    """This thread's (white, sigma) overrides - handed to helper threads that draw for it (core.parallel)."""
    return getattr(_LOCAL, "white", None), getattr(_LOCAL, "sigma", None)


@contextmanager
def use_local_overrides(state):
    """Run the body with another thread's local_overrides() (a helper thread working for that thread)."""
    previous = local_overrides()
    _LOCAL.white, _LOCAL.sigma = state if state else (None, None)
    try:
        yield
    finally:
        _LOCAL.white, _LOCAL.sigma = previous


def gaussian_sigma():
    """Sigma of step 2: this thread's override (the session's own value), else Settings, else 0.6."""
    local = getattr(_LOCAL, "sigma", None)
    if local is not None:
        return local
    try:
        import app_settings
        return max(0.0, float(app_settings.get("gaussian_sigma", GAUSSIAN_SIGMA)))
    except Exception:
        return GAUSSIAN_SIGMA


def export_state():
    """Snapshot of the live settings (white background, ADC threshold, this thread's sigma) for worker processes."""
    return {"white": dict(_white()), "adc": int(_ADC_THRESHOLD["value"]), "sigma": getattr(_LOCAL, "sigma", None)}


def import_state(state):
    """Apply an export_state() snapshot (done in every worker process before each task)."""
    if not state:
        return
    white = state.get("white") or {}
    _WHITE_BACKGROUND["on"] = bool(white.get("on", False))
    _WHITE_BACKGROUND["threshold"] = white.get("threshold")
    _LOCAL.white = None
    _LOCAL.sigma = state.get("sigma")
    if state.get("adc") is not None:
        _ADC_THRESHOLD["value"] = clean_adc_threshold(state["adc"])

RECORDING_SIZE = 480          # px, square; the mat (28 x 28 cm) fills the whole image
NOISE_FLOOR_OFFSET = 12
GAUSSIAN_SIGMA = 0.6
DYNAMIC_VMAX_MIN = 15
DEFAULT_VMAX = 50
DEFAULT_ADC_THRESHOLD = 50    # Settings -> "ADC threshold"
ADC_MAX = 1023

_ADC_THRESHOLD = {"value": DEFAULT_ADC_THRESHOLD}


def clean_adc_threshold(value, default=DEFAULT_ADC_THRESHOLD):
    """An ADC threshold as an int in 0..1023 (anything unreadable -> default)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return int(round(min(max(v, 0.0), float(ADC_MAX))))


def set_adc_threshold(value):
    """Settings -> "ADC threshold" (set at start-up and when the settings are saved)."""
    _ADC_THRESHOLD["value"] = clean_adc_threshold(value)


def adc_threshold():
    """The current Settings value. A test reads it once when it starts and keeps it for the whole recording."""
    return _ADC_THRESHOLD["value"]


def apply_adc_threshold(matrix, threshold=None):
    """Step 0: float copy of a raw sensor matrix with every value below the threshold set to 0.

    threshold None = the current Settings value; 0 = off.
    """
    data = np.asarray(matrix, dtype=float).copy()
    t = adc_threshold() if threshold is None else clean_adc_threshold(threshold, 0)
    if t > 0:
        data[data < t] = 0
    return data


def session_adc_threshold(session_dir):
    """ADC threshold a recorded session was drawn with.

    recording_meta.json ("adc_threshold"), else the session_info CSV (ADC_Threshold column); sessions
    recorded before v29 have neither and were drawn without a threshold -> 0.
    """
    try:
        with open(os.path.join(str(session_dir), "recording_meta.json"), "r", encoding="utf-8") as f:
            value = json.load(f).get("adc_threshold")
        if value is not None:
            return clean_adc_threshold(value, 0)
    except (OSError, ValueError, AttributeError):
        pass
    try:
        from core import sessions as S
        value = S.read_session_info(str(session_dir)).get("adc_threshold")
        if value is not None:
            return clean_adc_threshold(value, 0)
    except Exception:
        pass
    return 0


def smoothed_matrix(matrix, threshold=None):
    """Steps 0-2: the processed 16 x 16 values that are displayed and recorded.

    threshold: ADC threshold of step 0 (None = the current Settings value, 0 = off).
    """
    data = apply_adc_threshold(matrix, threshold)
    noise_floor = np.min(data) + NOISE_FLOOR_OFFSET
    data[data < noise_floor] = 0
    data = data - np.min(data)
    data[data < 0] = 0
    return gaussian_filter(data, sigma=gaussian_sigma())


def display_vmax(smoothed):
    """Step 3: the colour-scale maximum used for this frame."""
    max_val = float(np.max(smoothed))
    return max_val if max_val > DYNAMIC_VMAX_MIN else DEFAULT_VMAX


def render_heatmap(matrix, size=RECORDING_SIZE, white_background=False, threshold=None):
    """BGR uint8 heatmap image (size x size) of one sensor matrix (threshold: see smoothed_matrix)."""
    smoothed = smoothed_matrix(matrix, threshold)
    norm = np.clip(smoothed / display_vmax(smoothed), 0, 1)
    img8 = (norm * 255).astype(np.uint8)
    big = cv2.resize(img8, (size, size), interpolation=cv2.INTER_CUBIC)
    big = np.clip(big, 0, 255).astype(np.uint8)
    big = np.ascontiguousarray(np.flipud(big))
    image = cv2.applyColorMap(big, cv2.COLORMAP_JET)
    if white_background:
        configured = _white_threshold()
        cutoff = int(configured) if configured is not None else int(P.background_cutoff("opencv"))
        image[big < cutoff] = 255
    return image


def displayed_adc_map(matrix, size=RECORDING_SIZE, threshold=None):
    """(size x size) float map of the ADC value drawn at every pixel of render_heatmap().

    Same steps as the image (threshold, noise floor, gaussian smoothing, cubic up-sampling, vertical
    flip) but kept in ADC units instead of colours: map[y, x] is the value whose colour the pixel shows
    (colour = value / display_vmax(...) on the JET scale). Used by the hover read-outs.
    """
    smoothed = smoothed_matrix(matrix, threshold).astype(np.float32)
    big = cv2.resize(smoothed, (size, size), interpolation=cv2.INTER_CUBIC)
    return np.ascontiguousarray(np.flipud(np.clip(big, 0.0, None)))


def render_for_saving(matrix, size=RECORDING_SIZE, threshold=None):
    """render_heatmap() for an image written to disk: follows Settings -> "Remove background"."""
    return render_heatmap(matrix, size, white_background=white_background_enabled(), threshold=threshold)


# ------------------------------------------------------------
# v30: sensor cells <-> image positions, threshold background removal
# ------------------------------------------------------------

def cell_at(fx, fy, shape=(16, 16)):
    """(row, col) of the matrix cell drawn at a relative image position (fx, fy in 0..1, y downward).

    Every heatmap in the app fills the whole image with the 16 x 16 matrix and draws matrix row 0 at the
    BOTTOM (render_heatmap flips it, the matplotlib snapshots use origin="lower"); COP / MAX images are
    drawn on those images, so the same mapping holds for them.
    """
    rows, cols = int(shape[0]), int(shape[1])
    col = min(max(int(float(fx) * cols), 0), cols - 1)
    row_from_top = min(max(int(float(fy) * rows), 0), rows - 1)
    return rows - 1 - row_from_top, col


def threshold_cell_mask(matrix, threshold, shape):
    """Bool mask (image rows x cols) of the sensor cells whose RAW value is >= threshold.

    The 0/1 cell map is flipped (row 0 at the bottom) and enlarged with cubic interpolation, cut at 0.5:
    a straight edge between an active and an inactive cell lands exactly on the cell border, corners are
    rounded, and the area stays within about 1 % of (cells >= threshold) x cell area.
    """
    active = (np.asarray(matrix, dtype=float) >= float(threshold)).astype(np.float32)[::-1]
    h, w = int(shape[0]), int(shape[1])
    big = cv2.resize(np.ascontiguousarray(active), (w, h), interpolation=cv2.INTER_CUBIC)
    return big >= 0.5


def remove_below_threshold(image_bgr, matrix, threshold):
    """Copy of a heatmap image with everything outside the cells >= threshold painted white.

    White is read as no contact by every decoder in the app (core.pressure.jet_levels and the HSV rule of
    the COP / MAX / CG pipelines), so the contact area, forces and pressures calculated from the image
    only cover the sensor cells at or above the threshold. threshold <= 0 (off): unchanged copy.
    """
    image = np.array(image_bgr, copy=True)
    t = clean_adc_threshold(threshold, 0)
    if t <= 0 or matrix is None:
        return image
    mask = threshold_cell_mask(matrix, t, image.shape[:2])
    image[~mask, :3] = 255
    return image


def remove_below_threshold_file(path, matrix, threshold):
    """remove_below_threshold() on a saved heatmap image, in place. Returns True if the file was written."""
    if clean_adc_threshold(threshold, 0) <= 0 or matrix is None:
        return False
    image = P.read_image(path)
    if image is None:
        return False
    return write_image(path, remove_below_threshold(image, matrix, threshold))


def remove_background(image_bgr, colormap="opencv", tolerance=6.0, threshold=None):
    """Paint low-intensity heatmap background pixels white while preserving annotations."""
    image = np.array(image_bgr, copy=True)
    rgb = image[:, :, :3]
    levels = P.jet_levels(rgb, colormap)
    nearest = P._jet_lut(colormap)[levels]
    dist2 = ((rgb.astype(np.float32) - nearest) ** 2).sum(axis=2)
    if threshold is None:
        threshold = _white_threshold()
    cutoff = int(threshold) if threshold is not None else int(P.background_cutoff(colormap))
    mask = (levels < cutoff) & (dist2 <= tolerance * tolerance)
    image[mask, :3] = 255
    return image


def remove_background_file(path, colormap="matplotlib"):
    """Whiten the background of a saved heatmap PNG in place (matplotlib-drawn snapshots)."""
    image = P.read_image(path)
    if image is None:
        return False
    return write_image(path, remove_background(image, colormap, threshold=_white_threshold()))


def write_image(path, image, png_level=None):
    """cv2.imwrite that also works for non-ASCII Windows paths. Returns True on success.

    png_level (0-9) only changes the file size, never the pixels (PNG is lossless).
    """
    params = [cv2.IMWRITE_PNG_COMPRESSION, int(png_level)] if png_level is not None else []
    ok = False
    try:
        ok = bool(cv2.imwrite(path, image, params))
    except Exception:
        ok = False
    if not ok:
        try:
            ext = "." + str(path).rsplit(".", 1)[-1] if "." in str(path) else ".png"
            ok2, buf = cv2.imencode(ext, image, params)
            if ok2:
                buf.tofile(path)
                ok = True
        except Exception:
            ok = False
    return ok


def read_adc_csv(path):
    """16 x 16 matrix saved by the capture modules (snapshot_ADC_*.csv), or None."""
    try:
        m = np.loadtxt(path, delimiter=",", dtype=float)
    except Exception:
        return None
    if m.shape != (16, 16):
        return None
    return m
