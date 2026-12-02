"""
ui/adc_readout.py

v30: the raw ADC value of the sensor cell under the pointer, for every hover
read-out in Data Retrieval (Static view, Static Info, Mid-Frame Overview,
Spot Marching baseline).

Where the numbers come from
---------------------------
    Static snapshot / Spot baseline   snapshot_ADC_Static_*.csv  (one 16 x 16 matrix)
    Recorded frames                   continuous_EyesOpen/Closed_*.csv, frame i = matrix i
The hover shows the ADC value of the IMAGE PIXEL under the pointer (after the ADC threshold,
noise floor and gaussian smoothing, as drawn). The CSVs keep the raw 16 x 16 values.

Pointer -> cell: core.render.cell_at (row 0 is drawn at the bottom of every
heatmap; COP / MAX images are drawn on the same frames).
"""

import os
import re

from core import render as RND
from core import sessions as S

_FRAME_RE = re.compile(r"(?:frame|image)[_\-]?(\d+)", re.IGNORECASE)


def frame_number(path, fallback=None):
    """Frame number in a recorded frame's file name (frame_00012.png -> 12), else `fallback`."""
    m = _FRAME_RE.search(os.path.basename(str(path or "")))
    return int(m.group(1)) if m else fallback


_MAP_CACHE = {"key": None, "map": None}


def displayed_value(matrix, fx, fy, threshold=0):
    """ADC value of the image pixel under the pointer (smoothed, as drawn) - not the raw 16 x 16 cell."""
    key = (id(matrix), float(threshold or 0), RND.RECORDING_SIZE)
    if _MAP_CACHE["key"] != key:
        _MAP_CACHE["map"] = RND.displayed_adc_map(matrix, threshold=threshold)
        _MAP_CACHE["key"] = key
    m = _MAP_CACHE["map"]
    h, w = m.shape
    x = min(max(int(float(fx) * w), 0), w - 1)
    y = min(max(int(float(fy) * h), 0), h - 1)
    return float(m[y, x])


def adc_line(matrix, fx, fy, threshold=0):
    """HTML line '<br>ADC 412' for the hover tip ('' without a matrix).

    The number is the ADC value of the pixel as it is drawn (after the ADC threshold, noise floor and
    gaussian smoothing), so it follows the colours of the image. The CSV files keep the raw 16 x 16 values.
    """
    if matrix is None:
        return ""
    try:
        value = displayed_value(matrix, fx, fy, threshold)
    except Exception:
        return ""
    return (f"<br><span style='color:#9fb0c8'>ADC</span> <span style='font-weight:600'>{value:.0f}</span>"
            f"<span style='color:#9fb0c8'> (at this pixel, as drawn)</span>")


def pending_line():
    return "<br><span style='color:#9fb0c8'>ADC …</span>"


class RecordingADC:
    """Raw matrices of one recorded session (both eyes), read once on a worker thread when first needed.

    matrix(eye, index) returns the matrix or None; None while loading (`on_loaded` is called afterwards,
    so the hover can be refreshed) or when the session has no continuous CSV.
    """

    def __init__(self):
        self.path = None
        self.threshold = 0
        self._mats = {}
        self._loading = set()
        self._token = 0

    def set_session(self, path):
        self._token += 1
        self.path = path
        self._mats = {}
        self._loading = set()
        self.threshold = RND.session_adc_threshold(path) if path else 0

    def available(self, eye):
        return eye in self._mats

    def matrix(self, eye, index, owner=None, on_loaded=None):
        mats = self._mats.get(eye)
        if mats is None:
            self._load(eye, owner, on_loaded)
            return None
        if index is None or not mats or not (0 <= int(index) < len(mats)):
            return None
        return mats[int(index)]

    def is_loading(self, eye):
        return eye in self._loading

    def _load(self, eye, owner, on_loaded):
        if not self.path or eye in self._loading:
            return
        self._loading.add(eye)
        token, path = self._token, self.path

        def work():
            return S.read_continuous_matrices(S.find_continuous_csv(path, eye))

        def done(mats):
            if token != self._token:
                return
            self._loading.discard(eye)
            self._mats[eye] = mats or []
            if on_loaded:
                try:
                    on_loaded()
                except Exception:
                    pass

        def failed(_e):
            if token == self._token:
                self._loading.discard(eye)
                self._mats[eye] = []

        from ui import workers
        workers.run_task(work, on_done=done, on_error=failed, owner=owner)
