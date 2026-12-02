"""
standing_balance_report.py

The PDF reports of all three tests, laid out like the clinic's template
(Standing__Balance_analysis.docx). v28: Static and Postural sessions use the
same template as Spot Marching, each with the sections it has data for:

    Static    1. Demographic Details  2. Foot Map (A heatmap + COP, B 4 quadrants
              + weight distribution, C foot metrics, D CG and load split)
    Postural  1. Demographic Details  2. Foot Map (A COP of the selected frame,
              B 4 quadrants + parameter table, C foot metrics)  3. Balance
              Analysis  4. Pressure Variation
    (both)    Summary of Machine Auto Conclusions / Remarks

"Standing and Balance Analysis Report" for a Spot Marching session:

    GATI header (page 1)  Date (right, 14 pt)  title (14 pt bold, #2E74B5, underlined)
    1. Demographic Details:            red bold numbered headings, Times New Roman 12 pt
    2. Foot Map:      A. COP (static baseline)   B. 4-quadrant pressure + parameter table
                      C. Foot Metrics
    3. Balance Analysis:   A. CG   B. CG variation (Open vs closed eyes)   C. Sway Metrics
    4. Spot Marching:  A. Foot progression angle   B. Distance between 2 feet
                       C. Stance and Swing phase Duration
    Summary of Machine Auto Conclusions:  /  Remarks: ...      (green rounded boxes)

Geometry (indents, column splits, colours, font sizes) was measured from the
template rendered to PDF, so the printout matches it. Times New Roman comes
from Windows (C:\\Windows\\Fonts\\times*.ttf); elsewhere the bundled,
metric-compatible Liberation Serif is used.

Every number comes from data already saved by the pipeline:
    spot_marching_analysis.json              baseline, angles, distances, stance/swing
    Postural/Eyes_*_CG_variation_csv.csv     CG locus, sway metrics, COP deviations
    Postural/StaticInfo_Eyes*.json           per-frame quadrant pressures / forces
"""

import io
import json
import os
import re
import sys
from datetime import datetime

import numpy as np

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Flowable, Frame, Indenter, KeepTogether, PageTemplate,
    Paragraph, Spacer, Table, TableStyle,
)

from core import charts
from core import pressure as P
from core import sessions as S
from core import sway as SW

PAGE_W, PAGE_H = A4
MARGIN = 72.0
TEXT_W = PAGE_W - 2 * MARGIN
INDENT = 36.0                    # tables / figures start 0.5 in from the margin

RED = colors.HexColor("#EE0000")
BLUE = colors.HexColor("#0070C0")
CYAN = colors.HexColor("#00B0F0")
TITLE_BLUE = colors.HexColor("#2E74B5")
GREEN_BOX = colors.HexColor("#70AD47")
GREY = colors.HexColor("#6B7280")
INK = colors.HexColor("#111826")
NOTE = colors.HexColor("#4B5563")

OPTIONS = (
    ("demographics", "1. Demographic details", "Name, age / gender, height, shoe size, weight, BMI, foot / joint condition, doctor's diagnosis", True),
    ("foot_map", "2. Foot map", "Static baseline COP, 4-quadrant pressure, parameter table, foot metrics", True),
    ("balance", "3. Balance analysis", "CG plots, open vs closed comparison, sway metrics (Postural test)", True),
    ("spot", "4. Spot marching", "Foot progression angle frames, front / back-end foot distance, stance / swing", True),
    ("summary", "Summary of machine auto conclusions", "Automatic statements from the measured values", True),
    ("remarks", "Remarks box", "Clinician's notes (typed below or left blank for handwriting)", True),
)

STATIC_OPTIONS = (
    ("demographics", "1. Demographic details", "Name, age / gender, height, shoe size, weight, BMI, foot / joint condition, doctor's diagnosis", True),
    ("foot_map", "2. Foot map", "Heatmap + COP, 4-quadrant pressure, weight distribution, foot metrics, CG", True),
    ("summary", "Summary of machine auto conclusions", "Automatic statements from the measured values", True),
    ("remarks", "Remarks box", "Clinician's notes (typed below or left blank for handwriting)", True),
)

POSTURAL_OPTIONS = (
    ("demographics", "1. Demographic details", "Name, age / gender, height, shoe size, weight, BMI, foot / joint condition, doctor's diagnosis", True),
    ("foot_map", "2. Foot map", "COP of the selected frame, 4-quadrant pressure, parameter table, foot metrics", True),
    ("balance", "3. Balance analysis", "CG plots, open vs closed comparison, sway metrics", True),
    ("pressure", "4. Pressure variation", "Maximum / average pressure of every frame, eyes open vs closed", True),
    ("summary", "Summary of machine auto conclusions", "Automatic statements from the measured values", True),
    ("remarks", "Remarks box", "Clinician's notes (typed below or left blank for handwriting)", True),
)

REPORT_TITLES = {
    "spot_marching": "Standing and Balance Analysis Report",
    "static": "Static Foot Pressure Analysis Report",
    "postural": "Postural Balance Analysis Report",
}


def _assets_dir():
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "assets")


# ============================================================
# FONTS
# ============================================================

_FONTS = {}


def fonts():
    if _FONTS:
        return _FONTS
    win = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    bundled = os.path.join(_assets_dir(), "fonts")
    candidates = [
        {"regular": os.path.join(win, "times.ttf"), "bold": os.path.join(win, "timesbd.ttf"),
         "italic": os.path.join(win, "timesi.ttf"), "bolditalic": os.path.join(win, "timesbi.ttf")},
        {k: os.path.join(bundled, f"LiberationSerif-{v}.ttf") for k, v in
         (("regular", "Regular"), ("bold", "Bold"), ("italic", "Italic"), ("bolditalic", "BoldItalic"))},
    ]
    serif = None
    for cand in candidates:
        if all(os.path.isfile(p) for p in cand.values()):
            try:
                for key, path in cand.items():
                    pdfmetrics.registerFont(TTFont(f"SBR-Serif-{key}", path))
                serif = {k: f"SBR-Serif-{k}" for k in cand}
                break
            except Exception:
                serif = None
    if serif is None:
        serif = {"regular": "Times-Roman", "bold": "Times-Bold", "italic": "Times-Italic",
                 "bolditalic": "Times-BoldItalic"}
    else:
        from reportlab.pdfbase.pdfmetrics import registerFontFamily
        registerFontFamily("SBR-Serif", normal=serif["regular"], bold=serif["bold"], italic=serif["italic"],
                           boldItalic=serif["bolditalic"])
    sans = {"regular": "Helvetica", "bold": "Helvetica-Bold", "medium": "Helvetica"}
    try:
        for key, stem in (("regular", "Inter-Regular"), ("bold", "Inter-Bold"), ("medium", "Inter-Medium")):
            path = os.path.join(bundled, f"{stem}.ttf")
            if stem not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont(stem, path))
            sans[key] = stem
    except Exception:
        pass
    _FONTS.update(serif=serif, sans=sans)
    return _FONTS


def styles():
    f = fonts()["serif"]
    base = ParagraphStyle("sbr-body", fontName=f["regular"], fontSize=12, leading=13.8, textColor=colors.black)
    return {
        "body": base,
        "cell": ParagraphStyle("sbr-cell", parent=base, leading=13.8),
        "cell_c": ParagraphStyle("sbr-cell-c", parent=base, leading=13.8, alignment=TA_CENTER),
        "cell_b": ParagraphStyle("sbr-cell-b", parent=base, fontName=f["bold"], leading=13.8),
        "cell_bc": ParagraphStyle("sbr-cell-bc", parent=base, fontName=f["bold"], leading=13.8, alignment=TA_CENTER),
        "date": ParagraphStyle("sbr-date", parent=base, fontSize=14, leading=16.1, alignment=TA_RIGHT),
        "title": ParagraphStyle("sbr-title", parent=base, fontName=f["bold"], fontSize=14, leading=16.1,
                                alignment=TA_CENTER, textColor=TITLE_BLUE),
        "h1": ParagraphStyle("sbr-h1", parent=base, fontName=f["bold"], textColor=RED, leftIndent=36, bulletIndent=18,
                             bulletFontName=f["bold"], bulletFontSize=12, spaceBefore=6, spaceAfter=10),
        "h2": ParagraphStyle("sbr-h2", parent=base, textColor=BLUE, leftIndent=54, bulletIndent=36,
                             bulletFontName=f["regular"], bulletFontSize=12, spaceBefore=4, spaceAfter=8),
        "plain_h": ParagraphStyle("sbr-plain-h", parent=base, fontName=f["bold"], textColor=RED, spaceBefore=8,
                                  spaceAfter=8),
        "note": ParagraphStyle("sbr-note", parent=base, fontName=f["italic"], fontSize=9, leading=11,
                               textColor=NOTE, leftIndent=INDENT, spaceBefore=3),
        "box": ParagraphStyle("sbr-box", parent=base, fontSize=11, leading=14.5),
        "box_bullet": ParagraphStyle("sbr-box-b", parent=base, fontSize=11, leading=14.5, leftIndent=12,
                                     bulletIndent=0, bulletFontName=f["regular"], bulletFontSize=11),
        "caption": ParagraphStyle("sbr-caption", parent=base, fontName=f["italic"], fontSize=9, leading=11,
                                  textColor=NOTE),
    }


# ============================================================
# SMALL HELPERS
# ============================================================

def _fmt(v, d=2, unit=""):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "\u2013"
    if not np.isfinite(v):
        return "\u2013"
    return f"{v:.{d}f}{(' ' + unit) if unit else ''}"


def _deg(v, d=2):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return "\u2013"
    return f"{v:.{d}f}\u00b0" if np.isfinite(v) else "\u2013"


def _esc(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def h1(number, text, st):
    return Paragraph(text, st["h1"], bulletText=f"{number}.")


def h2(letter, text, st, color=BLUE, letter_color=None, rest=None):
    """A. <text in colour> <optional black rest> - the template's lettered sub-headings."""
    style = ParagraphStyle(f"sbr-h2-{letter}-{color.hexval()}", parent=st["h2"], textColor=color,
                           bulletColor=letter_color or color)
    body = f'<font color="{color.hexval().replace("0x", "#")}">{_esc(text)}</font>'
    if rest:
        body += f' <font color="#000000">{_esc(rest)}</font>'
    return Paragraph(body, style, bulletText=f"{letter}.")


def grid_table(rows, widths, st, header_rows=0, bold_header=False, center_cols=(), spans=(), valign="TOP",
               bold_cells=()):
    """Word "Table Grid": 0.5 pt black lines, Times New Roman 12 pt, 5.4 pt left padding."""
    data = []
    for r, row in enumerate(rows):
        cells = []
        for c, value in enumerate(row):
            if isinstance(value, Flowable):
                cells.append(value)
                continue
            bold = (bold_header and r < header_rows) or (r, c) in bold_cells
            centred = c in center_cols or (r < header_rows and c > 0)
            style = st["cell_bc" if bold and centred else "cell_b" if bold else "cell_c" if centred else "cell"]
            cells.append(Paragraph(_esc(value) if not str(value).startswith("<") else str(value), style))
        data.append(cells)
    t = Table(data, colWidths=widths, hAlign="LEFT")
    cmds = [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("VALIGN", (0, 0), (-1, -1), valign),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.4),
        ("TOPPADDING", (0, 0), (-1, -1), 0.4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0.6),
    ]
    for span in spans:
        cmds.append(("SPAN",) + tuple(span))
    t.setStyle(TableStyle(cmds))
    return t


class RoundBox(Flowable):
    """The template's green rounded rectangle (Word roundRect, accent 6 = #70AD47) with optional text."""

    def __init__(self, width, height, paragraphs=None, radius=26.0):
        super().__init__()
        self.width, self.height, self.radius = width, height, radius
        self.paragraphs = paragraphs or []

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self):
        c = self.canv
        c.saveState()
        c.setStrokeColor(GREEN_BOX)
        c.setFillColor(colors.white)
        c.setLineWidth(1.0)
        c.roundRect(0, 0, self.width, self.height, self.radius, stroke=1, fill=1)
        y = self.height - 16
        for p in self.paragraphs:
            w, h = p.wrap(self.width - 36, self.height)
            if y - h < 8:
                break
            p.drawOn(c, 18, y - h)
            y -= h + 2
        c.restoreState()


class SpanImage(Flowable):
    """Image placed at a fixed x offset from the frame's left edge (the template positions figures exactly)."""

    def __init__(self, source, width, height, x=0.0):
        super().__init__()
        self.source, self.w, self.h, self.x = source, width, height, x

    def wrap(self, aw, ah):
        return self.x + self.w, self.h

    def draw(self):
        src = ImageReader(io.BytesIO(self.source)) if isinstance(self.source, (bytes, bytearray)) else self.source
        self.canv.drawImage(src, self.x, 0, self.w, self.h, mask="auto")


def _image_size(path_or_bytes):
    reader = ImageReader(io.BytesIO(path_or_bytes)) if isinstance(path_or_bytes, (bytes, bytearray)) \
        else ImageReader(path_or_bytes)
    return reader.getSize()


def fitted_image(source, max_w, max_h, x=0.0):
    if source is None or (isinstance(source, str) and not os.path.isfile(source)):
        return None
    iw, ih = _image_size(source)
    scale = min(max_w / iw, max_h / ih)
    return SpanImage(source, iw * scale, ih * scale, x)


class FitToPage(Flowable):
    """v38.3: an image centred in the frame, as large as fits in the room left on the page (at most max_w x max_h,
    `reserve` points kept free below it for its caption) - the report's first picture stays on page 1."""

    def __init__(self, source, max_w, max_h, reserve=0.0, min_side=110.0):
        super().__init__()
        self.source, self.max_w, self.max_h, self.reserve, self.min_side = source, max_w, max_h, reserve, min_side
        self.iw, self.ih = _image_size(source)
        self.w = self.h = self.aw = 0.0

    def wrap(self, aw, ah):
        room = max(self.min_side, ah - self.reserve)
        scale = min(self.max_w / self.iw, self.max_h / self.ih, aw / self.iw, room / self.ih)
        self.w, self.h, self.aw = self.iw * scale, self.ih * scale, aw
        return aw, self.h

    def draw(self):
        src = ImageReader(io.BytesIO(self.source)) if isinstance(self.source, (bytes, bytearray)) else self.source
        self.canv.drawImage(src, (self.aw - self.w) / 2.0, 0, self.w, self.h, mask="auto")


# ---- v38.5: Settings -> Report, and the raw ADC frame behind each report picture ----
def _report_setting(key, default):
    try:
        import app_settings
        value = app_settings.get(key)
    except Exception:
        value = None
    return default if value is None else value


_MATS = {}                     # (folder, eye) -> raw matrices of that recording, for one report
_CTX = {"dir": None, "area_threshold": None}   # the session whose report is built (v38.6); its Area threshold (v38.7)


def _session_render(session_dir):
    """(ADC threshold, gaussian sigma) a session's pictures were drawn with (None, None = the current Settings)."""
    from core import render as RND
    if not session_dir or not os.path.isdir(str(session_dir)):
        return None, None
    try:
        thr = RND.session_adc_threshold(session_dir)
    except Exception:
        thr = None
    try:
        with open(os.path.join(str(session_dir), "recording_meta.json"), "r", encoding="utf-8") as f:
            sigma = json.load(f).get("gaussian_sigma")
    except (OSError, ValueError, AttributeError):
        sigma = None
    return thr, sigma


def displayed_adc(matrix, shape, session_dir=None):
    """v38.6: the ADC value at EVERY PIXEL of a picture drawn from `matrix` - after the ADC threshold, noise floor and
    gaussian smoothing, with the session's own threshold / sigma: the values the Mid-Frame Overview reads out
    (core/render.displayed_adc_map), resized to the picture. Continuous, not the 16 x 16 sensors."""
    import cv2
    from core import render as RND
    thr, sigma = _session_render(session_dir or _CTX["dir"])
    with RND.overrides(sigma=sigma):
        adc = RND.displayed_adc_map(np.asarray(matrix, float), threshold=thr)
    h, w = int(shape[0]), int(shape[1])
    if adc.shape != (h, w):
        adc = cv2.resize(adc, (w, h), interpolation=cv2.INTER_LINEAR)
    return adc


def _recording_mats(folder, eye):
    key = (os.path.abspath(str(folder or "")), eye)
    if key not in _MATS:
        mats = []
        try:
            from core import processing as PR
            csv_path = S.find_continuous_csv(folder, eye) if folder and os.path.isdir(folder) else None
            mats = PR.read_continuous_recording(csv_path)[1] if csv_path else []
        except Exception:
            mats = []
        _MATS[key] = mats
    return _MATS[key]


def _frame_matrix(folder, eye, index):
    mats = _recording_mats(folder, eye)
    try:
        i = int(index)
    except (TypeError, ValueError):
        return None
    return np.asarray(mats[i], float) if 0 <= i < len(mats) else None


def _mid_matrix(folder, eye="open"):
    """The middle frame of the eyes-open / eyes-closed recording in `folder` (None without one)."""
    mats = _recording_mats(folder, eye) if folder else []
    return np.asarray(mats[len(mats) // 2], float) if mats else None


def _adc_file(path):
    try:
        from core import render as RND
        return np.asarray(RND.read_adc_csv(path), float) if path and os.path.isfile(path) else None
    except Exception:
        return None


def _static_matrix(folder):
    """The raw ADC matrix of a Static snapshot (snapshot_ADC_Static_*.csv)."""
    try:
        names = sorted(n for n in os.listdir(folder)
                       if n.lower().startswith("snapshot_adc_static") and n.lower().endswith(".csv"))
    except OSError:
        return None
    return _adc_file(os.path.join(folder, names[0])) if names else None


def _picture_matrix(session_dir, picture, index=None):
    """Raw matrix of a frame picture of the eyes-open / eyes-closed recording: frame_00042.png = matrix 42."""
    text = str(picture or "")
    low = text.lower()
    eye = "closed" if "closed" in low else ("open" if "open" in low else None)
    if eye is None or not session_dir:
        return None
    m = re.search(r"(?:frame|image)[_\-]?(\d+)", os.path.splitext(os.path.basename(text))[0], re.I)
    return _frame_matrix(session_dir, eye, int(m.group(1)) if m else index)


def area_threshold():
    """The Area threshold of this report: the Print report dialog's value, else Settings -> Report (v38.7)."""
    value = _CTX.get("area_threshold")
    if value is None:
        value = _report_setting("report_contact_threshold", 100)
    try:
        return float(max(1, min(1023, int(value))))
    except (TypeError, ValueError):
        return 100.0


NO_FOOT_TYPE = {"arch_index": None, "arch_index_pressure": None, "foot_type": None, "borderline": False}


def normal_contact_mask(matrix, size, session_dir=None):
    """v38.9: the contact pixels of the app's NORMAL area calculation (core/pressure: colour level >= the contact
    level) on the frame's picture, drawn exactly as processing draws it (the session's ADC threshold and sigma)."""
    from core import render as RND
    thr, sigma = _session_render(session_dir or _CTX["dir"])
    with RND.overrides(sigma=sigma):
        img = RND.render_heatmap(np.asarray(matrix, float), size=size, white_background=False, threshold=thr)
    maps = P.compute_pressure_maps(None, 1.0, colormap="opencv", image=img)
    return np.asarray(maps["valid"], bool) if maps is not None else np.zeros((size, size), bool)


def contact_areas(matrix, threshold=None, session_dir=None):
    """Foot Metrics contact area AND foot type of ONE frame.

    v38.9: the app's NORMAL contact area of the frame (normal_contact_mask - the same rule as every other contact area
    in the app), and of those pixels only the ones whose per-pixel ADC after the gaussian (displayed_adc, the
    Mid-Frame Overview values) is >= the Area threshold (Print report dialog / Settings -> Report; separate from the
    picture background). 1 ADC = the normal area, higher values trim it. Area = those pixels x (28 cm / 480 px)².
    "feet": the arch index of each foot measured on that same footprint (core/spot_geometry.arch_indices, its own
    heel -> toe axis). Left / right = the picture halves. None without a frame.
    """
    from core import render as RND
    from core import spot_geometry as G
    if matrix is None:
        return None
    m = np.asarray(matrix, float)
    if m.ndim != 2 or not m.size:
        return None
    thr = float(threshold) if threshold is not None else area_threshold()
    size = int(RND.RECORDING_SIZE)
    adc = displayed_adc(m, (size, size), session_dir)
    active = normal_contact_mask(m, size, session_dir) & (adc >= thr)
    cmx, cmy = P.MAT_WIDTH_CM / size, P.MAT_HEIGHT_CM / size
    half = size // 2
    out = {"threshold": thr, "pixel_cm2": cmx * cmy, "feet": {}}
    for foot, cols in (("left", slice(0, half)), ("right", slice(half, size))):
        mask = np.zeros_like(active)
        mask[:, cols] = active[:, cols]
        out[foot] = float(mask.sum()) * cmx * cmy
        try:
            pts = G.progression_points(mask, adc) if mask.any() else None
            out["feet"][foot] = G.arch_indices(mask, pts, adc, cmx, cmy) or dict(NO_FOOT_TYPE)
        except Exception:
            out["feet"][foot] = dict(NO_FOOT_TYPE)
    out["both"] = out["left"] + out["right"]
    return out


# ---- background removal of the report pictures (Settings -> Report / Print report dialog), ADC threshold ----
_BG = {"on": False, "threshold": 100}


def set_background_removal(on, threshold=100):
    _BG["on"] = bool(on)
    try:
        _BG["threshold"] = int(max(1, min(1023, int(threshold))))
    except (TypeError, ValueError):
        _BG["threshold"] = 100


ANNOTATION_GUARD_PX = 10        # heat-map pixels this close to an annotation stay (a marker's coloured fill)


def _whiten_below_adc(img, matrix, threshold):
    """Paint white the heat-map pixels whose ADC - per pixel, after the gaussian (displayed_adc, v38.6) - is below the
    threshold. Annotations are kept: anything that is not on the colour scale (black rings, lines, labels) and every
    pixel within ANNOTATION_GUARD_PX of it, so a marker's coloured fill survives even outside the feet (the CG point)."""
    import cv2
    from core import render as RND
    colormap = P.snapshot_colormap(img)
    rgb = img[:, :, :3]
    levels = P.jet_levels(rgb, colormap)
    on_scale = ((rgb.astype(np.float32) - P._jet_lut(colormap)[levels]) ** 2).sum(axis=2) <= 36.0
    annotation = (~on_scale & ~(rgb >= 250).all(axis=2)).astype(np.uint8)
    size = 2 * ANNOTATION_GUARD_PX + 1
    near = cv2.dilate(annotation, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))) > 0
    outside = displayed_adc(matrix, img.shape[:2]) < float(threshold)
    out = np.array(img, copy=True)
    out[outside & on_scale & ~near, :3] = 255
    return out


def clean_heatmap(img, matrix=None):
    """BGR picture with its background painted white when "Remove background" is on for this report: every pixel whose
    ADC after the gaussian (per pixel, from its raw frame `matrix`) is below the threshold. A picture without a raw
    frame behind it is cleaned on its colour scale instead (full scale = 1023 ADC)."""
    if not _BG["on"] or img is None:
        return img
    from core import render as RND
    try:
        if matrix is not None and np.ndim(matrix) == 2:
            return _whiten_below_adc(img, matrix, _BG["threshold"])
        return RND.remove_background(img, P.snapshot_colormap(img),
                                     threshold=int(round(255 * _BG["threshold"] / 1023.0)))
    except Exception:
        return img


def clean_heatmap_source(src, matrix=None):
    """clean_heatmap() for an image file path or PNG bytes; returns PNG bytes (or `src` unchanged)."""
    if not _BG["on"] or src is None:
        return src
    import cv2
    try:
        img = (cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR) if isinstance(src, (bytes, bytearray))
               else P.read_image(src))
    except Exception:
        img = None
    if img is None:
        return src
    ok, buf = cv2.imencode(".png", clean_heatmap(img, matrix))
    return buf.tobytes() if ok else src


# ============================================================
# DATA
# ============================================================

def _trimmed(dev, key):
    a = dev.get(key) if dev else None
    if a is None:
        return np.array([])
    a = np.asarray(a, float)
    return a[2:-2] if len(a) > 4 else a


def _max_devs(x, y):
    """(max |medio-lateral| deviation, max anterior, max posterior) from the mean position, mm.
    Image y grows toward the heel, so anterior (toward the toes) = mean_y - y."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size == 0:
        return None, None, None
    return (float(np.max(np.abs(x - x.mean()))), float(np.max(y.mean() - y)), float(np.max(y - y.mean())))


def _static_info_records(path):
    """Per-frame Static Info records (forces corrected for version-1 files)."""
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return []
    return payload.get("records", [])


def _quadrant_series(records, unit):
    """{"Q1": {"avg": [...], "max": [...], "force": [...]}, ...} plus left / right force lists."""
    _ul, akey, mkey = _units(unit)
    out = {q: {"avg": [], "max": [], "force": []} for q in ("Q1", "Q2", "Q3", "Q4")}
    for rec in records:
        four = (rec.get("info") or {}).get("4_quadrant") or {}
        for q in out:
            d = four.get(q) or {}
            out[q]["avg"].append(float(_pv(d, akey) or 0.0))
            out[q]["max"].append(float(_pv(d, mkey) or 0.0))
            out[q]["force"].append(float(d.get("total_force_N") or 0.0))
    return out


def _distribution(forces):
    """Weight-distribution percentages from quadrant forces (Q1 LF, Q2 RF, Q3 LH, Q4 RH)."""
    lf, rf, lh, rh = forces
    left, right = lf + lh, rf + rh
    total = left + right
    if total <= 0:
        return None
    return {
        "bilateral": {"left": 100 * left / total, "right": 100 * right / total},
        "anterior": {"left": 100 * lf / left if left > 0 else None, "right": 100 * rf / right if right > 0 else None,
                     "both": 100 * (lf + rf) / total},
        "posterior": {"left": 100 * lh / left if left > 0 else None, "right": 100 * rh / right if right > 0 else None,
                      "both": 100 * (lh + rh) / total},
    }


def collect_postural(postural_path, unit, cg_state=None):
    """Everything the report needs from <spot>/Postural, or None."""
    if not postural_path or not os.path.isdir(postural_path):
        return None
    files = S.load_postural_files(postural_path)
    dev = {"open": S.read_deviation_csv(files.open_csv), "close": S.read_deviation_csv(files.close_csv)}
    if dev["open"] is None and dev["close"] is None:
        return None
    fps = {"open": S.video_fps(files.open_video), "close": S.video_fps(files.close_video)}
    meta_path = os.path.join(postural_path, "recording_meta.json")
    try:
        with open(meta_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        fps = {"open": meta.get("EYES_OPEN", {}).get("fps") or fps["open"],
               "close": meta.get("EYES_CLOSED", {}).get("fps") or fps["close"]}
    except Exception:
        pass
    sway = {side: SW.sway_metrics(d["x"], d["y"], fps.get(side)) if d else SW.sway_metrics([], [])
            for side, d in dev.items()}
    params = {}
    quadrants = {}
    for side, eye in (("open", "open"), ("close", "closed")):
        records = _static_info_records((files.static_info or {}).get(eye))
        q = _quadrant_series(records, unit)
        quadrants[side] = {name: {"avg": float(np.mean(v["avg"])) if v["avg"] else None,
                                  "max": float(np.max(v["max"])) if v["max"] else None}
                           for name, v in q.items()}
        dists = [_distribution([q[n]["force"][i] for n in ("Q1", "Q2", "Q3", "Q4")]) for i in range(len(records))]
        dists = [d for d in dists if d]

        def mean_of(path_keys):
            vals = [d[path_keys[0]][path_keys[1]] for d in dists if d[path_keys[0]].get(path_keys[1]) is not None]
            return float(np.mean(vals)) if vals else None

        d = dev.get(side)
        both = _max_devs(_trimmed(d, "x"), _trimmed(d, "y")) if d else (None, None, None)
        left = _max_devs(_trimmed(d, "left_x"), _trimmed(d, "left_y")) if d and "left_x" in d else (None, None, None)
        right = _max_devs(_trimmed(d, "right_x"), _trimmed(d, "right_y")) if d and "right_x" in d else (None, None, None)
        sm = sway.get(side) or {}
        params[side] = {
            "sway_distance": {"both": sm.get("path_length_mm")},
            "sway_velocity": {"both": sm.get("mean_velocity_mm_s")},
            "bilateral": {"left": mean_of(("bilateral", "left")), "right": mean_of(("bilateral", "right"))},
            "anterior": {f: mean_of(("anterior", f)) for f in ("left", "right", "both")},
            "posterior": {f: mean_of(("posterior", f)) for f in ("left", "right", "both")},
            "max_ml": {"left": left[0], "right": right[0], "both": both[0]},
            "max_ant": {"left": left[1], "right": right[1], "both": both[1]},
            "max_post": {"left": left[2], "right": right[2], "both": both[2]},
        }
    return {"path": postural_path, "files": files, "dev": dev, "fps": fps, "sway": sway, "params": params,
            "quadrants": quadrants, "cg_state": cg_state or {}}


def _static_params(baseline):
    """Parameter-table rows that a single static frame can give (weight distribution only)."""
    four = baseline.get("four_quadrant") or {}
    forces = [float((four.get(q) or {}).get("total_force_N") or 0.0) for q in ("Q1", "Q2", "Q3", "Q4")]
    d = _distribution(forces) or {}
    return {
        "sway_distance": {}, "sway_velocity": {},
        "bilateral": d.get("bilateral", {}), "anterior": d.get("anterior", {}), "posterior": d.get("posterior", {}),
        "max_ml": {}, "max_ant": {}, "max_post": {},
    }


def _uk_insole_cm2(uk):
    """Estimated insole (footbed) area of an adult UK / India shoe size: last length (size + 25) / 3 inch (the UK
    barleycorn scale), ball width 0.37 x the length, insole outline 0.70 of that length x width rectangle."""
    length = (float(uk) + 25.0) / 3.0 * 2.54
    return round(length * (0.37 * length) * 0.70, 1)


DEFAULT_INSOLE_CM2 = {f"UK {s:g}": _uk_insole_cm2(s) for s in [x / 2.0 for x in range(2, 31)]}   # v38.5: UK 1 - 15


def uk_shoe_size(text):
    """UK size of a typed shoe size: "UK 8", "8", "8.5", "IND 8" (= UK), "EU 42" (UK = EU / 1.27 - 25), "US 9" (men's,
    UK = US - 1); a bare number of 30 or more is read as EU. Rounded to half sizes; None without a number."""
    t = str(text or "").strip().upper().replace(",", ".")
    m = re.search(r"\d+(?:\.\d+)?", t)
    if not m:
        return None
    v = float(m.group(0))
    if "EU" in t or (v >= 30 and "UK" not in t and "US" not in t):
        v = v / 1.27 - 25.0
    elif "US" in t:
        v -= 1.0
    return round(v * 2.0) / 2.0


def insole_area(shoe_size):
    """cm2 of a shoe size: the clinic's chart (assets/report_template/insole_size_chart.json, exact key) when it lists
    the size, else the built-in UK chart (DEFAULT_INSOLE_CM2, v38.5). None without a usable size."""
    if not shoe_size:
        return None
    path = os.path.join(_assets_dir(), "report_template", "insole_size_chart.json")
    try:
        with open(path, "r", encoding="utf-8") as f:
            chart = json.load(f).get("sizes") or {}
    except Exception:
        chart = {}
    key = re.sub(r"\s+", " ", str(shoe_size).strip()).upper()
    for k, v in chart.items():
        if re.sub(r"\s+", " ", str(k).strip()).upper() == key:
            try:
                return float(v)
            except (TypeError, ValueError):
                break
    uk = uk_shoe_size(shoe_size)
    if uk is None or not 1.0 <= uk <= 15.0:
        return None
    return DEFAULT_INSOLE_CM2.get(f"UK {uk:g}") or _uk_insole_cm2(uk)


# ============================================================
# CHARTS
# ============================================================

def _png(fig, dpi=220):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    return buf.getvalue()


def render_cg_along_frames(dev_open, dev_close, cpal):
    """The CG Along Frames tab for print: A-P and M-L, eyes open vs eyes closed, against the sample index."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7.6, 3.0), layout="constrained")
    FigureCanvasAgg(fig)
    fig.set_facecolor("white")
    axes = fig.subplots(1, 2)
    # A-P: sample on x, deviation on y.  M-L is transposed: deviation on x, sample on y (as in the app).
    for ax, key, title, dev_label in ((axes[0], "y", "Antero-Posterior vs Sample", "Antero-Posterior (mm)"),
                                      (axes[1], "x", "Medio-Lateral vs Sample", "Medio-Lateral (mm)")):
        transposed = key == "x"
        span = 10.0
        n = 1
        for d, color, name in ((dev_open, cpal["accent"], "Eyes Open"), (dev_close, cpal["contrast"], "Eyes Closed")):
            if not d:
                continue
            v = np.asarray(d[key], float)
            if v.size:
                idx = np.arange(v.size)
                if transposed:
                    ax.plot(v, idx, color=color, linewidth=1.1, label=name)
                else:
                    ax.plot(idx, v, color=color, linewidth=1.1, label=name)
                span = max(span, float(np.nanmax(np.abs(v))) * 1.15)
                n = max(n, v.size)
        if transposed:
            ax.axvline(0, color=cpal["spine"], linewidth=0.8)
            charts.style_axes(ax, cpal, title=title, xlabel=dev_label, ylabel="Sample / Frame", title_size=9.5,
                              label_size=8.5, tick_size=7.5)
            ax.set_xlim(-span, span)
            ax.set_ylim(n, 0)           # sample index runs downwards
        else:
            ax.axhline(0, color=cpal["spine"], linewidth=0.8)
            charts.style_axes(ax, cpal, title=title, xlabel="Sample / Frame", ylabel=dev_label, title_size=9.5,
                              label_size=8.5, tick_size=7.5)
            ax.set_xlim(0, n)
            ax.set_ylim(-span, span)
        charts.style_legend(ax, cpal, loc="upper right", size=7.5)
    return _png(fig)


# ============================================================
# SPOT MARCHING FRAMES (angle frames, distance frame)
# ============================================================

def _frame_png(session_dir, rec, draw):
    """PNG bytes of a recorded frame drawn by `draw(raw_bgr)`, or None if the frame image is missing."""
    import cv2
    from core import pressure as P
    raw = P.read_image(os.path.join(session_dir, rec["image"]))
    if raw is None:
        return None
    ok, buf = cv2.imencode(".png", draw(clean_heatmap(raw, _picture_matrix(session_dir, rec["image"], rec.get("index")))))
    return buf.tobytes() if ok else None


def _angle_candidates(spot, foot):
    """[(eye, record)] in which this foot has a valid angle (eyes open first, then closed; frame order)."""
    out = []
    for eye in ("open", "closed"):
        for r in spot["eyes"][eye]["frames"]:
            d = r.get(foot) or {}
            if d.get("valid") and d.get("angle") is not None and d.get("points"):
                out.append((eye, r))
    return out


def pick_angle_frame(spot, foot, session_path=None):
    """(eye, record) of the most typical frame for `foot`: among the frames with a valid angle, the one
    whose foot area is closest to the mean of the foot's per-contact MAXIMUM areas (every stance = one
    run of consecutive frames with the foot in contact; its largest area is that contact's maximum).
    Deterministic: re-printing always gives the same frame."""
    cands = _angle_candidates(spot, foot)
    if not cands:
        return None
    peaks = []
    for eye in ("open", "closed"):
        run = []
        for r in spot["eyes"][eye]["frames"]:
            d = r.get(foot) or {}
            if d.get("stance") and d.get("area_cm2") is not None:
                run.append(float(d["area_cm2"]))
            elif run:
                peaks.append(max(run))
                run = []
        if run:
            peaks.append(max(run))
    pool = [float(rec[foot]["area_cm2"]) for _, rec in cands]
    target = float(np.mean(peaks)) if peaks else float(np.mean(pool))
    return min(cands, key=lambda c: abs(float(c[1][foot]["area_cm2"]) - target))


def foot_crop(drawn, raw, foot, factor=2, margin=40, top_margin=84):
    """One foot cut out of a full-frame picture (the other foot is outside the crop).

    `drawn` = the annotated heat-map (factor x the size of `raw`). The foot lies in its own image half
    (left foot = left half); the crop is the bounding box of the contact pixels in that half plus a margin
    that leaves room for the annotations."""
    from core import pressure as P
    h, w = drawn.shape[:2]
    half = (0, w // 2) if foot == "left" else (w // 2, w)
    x0, x1, y0, y1 = half[0], half[1], 0, h
    try:
        levels = P.jet_levels(raw[:, :, :3], "opencv")
        hw = raw.shape[1] // 2
        sub = levels[:, :hw] if foot == "left" else levels[:, hw:]
        ys, xs = np.nonzero(sub >= 25)
        if ys.size:
            off = 0 if foot == "left" else hw
            x0 = max(half[0], (int(xs.min()) + off) * factor - margin)
            x1 = min(half[1], (int(xs.max()) + off + 1) * factor + margin)
            y0 = max(0, int(ys.min()) * factor - top_margin)
            y1 = min(h, (int(ys.max()) + 1) * factor + margin)
    except Exception:
        pass
    return drawn[y0:y1, x0:x1]


def pick_distance_frame(spot):
    """(eye, record) for the foot-distance picture: the frame (both feet valid, distance measured) whose
    LEFT and RIGHT foot angles are together closest to their own average angles. If no frame has both
    angles, the frame whose distances are closest to the mean distances. None when no frame has a distance."""
    ds = spot["summary"]["distance"]
    ang = spot["summary"].get("angle") or {}
    ml = (ang.get("left") or {}).get("all", {}).get("mean")
    mr = (ang.get("right") or {}).get("all", {}).get("mean")
    best, best_err = None, None
    if ml is not None and mr is not None:
        for eye in ("open", "closed"):
            for r in spot["eyes"][eye]["frames"]:
                d = r.get("distance")
                al, ar = (r.get("left") or {}).get("angle"), (r.get("right") or {}).get("angle")
                if not d or d.get("forefoot_cm") is None or d.get("hindfoot_cm") is None or al is None or ar is None:
                    continue
                err = abs(al - ml) + abs(ar - mr)
                if best_err is None or err < best_err:
                    best, best_err = (eye, r), err
        if best:
            return best
    mf, mh = ds["forefoot"]["all"]["mean"], ds["hindfoot"]["all"]["mean"]
    for eye in ("open", "closed"):
        for r in spot["eyes"][eye]["frames"]:
            d = r.get("distance")
            if not d or d.get("forefoot_cm") is None or d.get("hindfoot_cm") is None:
                continue
            err = abs(d["forefoot_cm"] - (mf or 0.0)) + abs(d["hindfoot_cm"] - (mh or 0.0))
            if best_err is None or err < best_err:
                best, best_err = (eye, r), err
    return best


def angle_frames_row(spot, session_path, valid_ratio, width):
    """ONE left-foot picture (left) and ONE right-foot picture (right) - each cut out around its own foot,
    not the full frame - or a note if there is none."""
    from reportlab.platypus import Image as RLImage
    import cv2
    import spot_marching_module as SM
    from core import pressure as P
    from core import spot_geometry as G
    st = styles()
    cells, captions, ok_any = [], [], False
    gap = 10.0
    col_w = (width - gap) / 2.0
    max_h = 230.0
    for foot in ("left", "right"):
        pick = pick_angle_frame(spot, foot, session_path)
        png = None
        if pick:
            eye, rec = pick
            raw = P.read_image(os.path.join(session_path, rec["image"]))
            if raw is not None:
                raw = clean_heatmap(raw, _picture_matrix(session_path, rec["image"], rec.get("index")))
                drawn = G.draw_angle_overlay(raw, rec, SM.EYE_LABEL[eye], valid_ratio, factor=2, feet=(foot,),
                                             header=False)
                ok, buf = cv2.imencode(".png", foot_crop(drawn, raw, foot))
                png = buf.tobytes() if ok else None
        if png:
            ok_any = True
            iw, ih = _image_size(png)
            scale = min(col_w / iw, max_h / ih)
            cells.append(RLImage(io.BytesIO(png), width=iw * scale, height=ih * scale))
            captions.append(Paragraph(f"{foot.title()} foot \u2013 {SM.EYE_LABEL[eye]}, frame {rec['frame']}: "
                                      f"{rec[foot]['angle']:+.1f}\u00b0 (area {rec[foot]['area_cm2']:.0f} cm\u00b2)", st["note"]))
        else:
            cells.append(Paragraph(f"No frame with a valid {foot}-foot angle.", st["note"]))
            captions.append("")
    if not ok_any:
        return None
    t = Table([cells, captions], colWidths=[col_w + gap / 2, col_w + gap / 2])
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("TOPPADDING", (0, 0), (-1, -1), 0), ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                           ("ALIGN", (0, 0), (-1, 0), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def _cpal(accent, contrast):
    p = dict(charts.PRINT_PALETTE)
    p["accent"] = accent or p["accent"]
    p["contrast"] = contrast or p["contrast"]
    return p


# ============================================================
# TABLE FLOWABLES IN THE TEMPLATE'S OWN LOOK
# ============================================================

def sway_tables(so, sc):
    """The two side-by-side sway tables exactly as in the template (Inter 7.5 / 8.5 pt, zebra rows)."""
    f = fonts()["sans"]
    head = ParagraphStyle("sw-h", fontName=f["bold"], fontSize=7.5, leading=9.5, textColor=GREY)
    head_c = ParagraphStyle("sw-hc", parent=head, alignment=TA_CENTER)
    cell = ParagraphStyle("sw-c", fontName=f["regular"], fontSize=8.5, leading=10.3, textColor=INK)
    cell_r = ParagraphStyle("sw-cr", parent=cell, alignment=TA_RIGHT)
    cell_c = ParagraphStyle("sw-cc", parent=cell, alignment=TA_CENTER)
    rows = {key: (lab, unit, dec) for key, lab, unit, dec in SW.SWAY_ROWS}
    short = {"hull_area_mm2": "Area, convex hull (mm\u00b2)", "ellipse95_area_mm2": "Area, 95 % ellipse (mm\u00b2)",
             "path_length_mm": "Path length (mm)", "mean_velocity_mm_s": "Mean velocity (mm/s)"}
    left = [[Paragraph("Sway", head), Paragraph("Open", head_c), Paragraph("Closed", head_c), Paragraph("EC/EO", head_c)]]
    for key in ("hull_area_mm2", "ellipse95_area_mm2", "path_length_mm", "mean_velocity_mm_s"):
        dec = rows[key][2]
        eo, ec = so.get(key), sc.get(key)
        left.append([Paragraph(short[key], cell), Paragraph(_fmt(eo, dec), cell_r), Paragraph(_fmt(ec, dec), cell_c),
                     Paragraph(_fmt(SW.romberg(eo, ec)), cell_r)])
    left.append([Paragraph("Samples used", cell), Paragraph(str(so.get("samples", "\u2013")), cell_r),
                 Paragraph(str(sc.get("samples", "\u2013")), cell_c), ""])
    left.append([Paragraph("Duration (s)", cell), Paragraph(_fmt(so.get("duration_s"), 1), cell_r),
                 Paragraph(_fmt(sc.get("duration_s"), 1), cell_c), ""])
    right = [[Paragraph("Spread (mm)", head), Paragraph("Open", head_c), Paragraph("Closed", head_c)]]
    for key, name in (("rms_ml_mm", "RMS,  medio-lateral"), ("rms_ap_mm", "RMS,  antero-post."),
                      ("range_ml_mm", "Range, medio-lateral"), ("range_ap_mm", "Range,  antero-post."),
                      ("mean_x_mm", "Mean offset X"), ("mean_y_mm", "Mean offset Y")):
        dec = rows[key][2]
        right.append([Paragraph(name, cell), Paragraph(_fmt(so.get(key), dec), cell_r),
                      Paragraph(_fmt(sc.get(key), dec), cell_r)])

    def style(t, n):
        cmds = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7), ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 4.0), ("BOTTOMPADDING", (0, 0), (-1, -1), 4.0),
                ("LINEBELOW", (0, 0), (-1, 0), 1.0, colors.HexColor("#9CA3AF")),
                ("LINEBELOW", (0, 1), (-1, -1), 0.5, colors.HexColor("#E4E6EB"))]
        for r in range(2, n, 2):
            cmds.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F6F7FB")))
        t.setStyle(TableStyle(cmds))
        return t

    lt = style(Table(left, colWidths=[88.4, 51.1, 43.3, 37.4]), len(left))
    rt = style(Table(right, colWidths=[92.9, 79.4, 40.4]), len(right))
    outer = Table([[lt, rt]], colWidths=[221.6, 212.7], hAlign="LEFT")
    outer.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("TOPPADDING", (0, 0), (-1, -1), 0),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 0), ("LEFTPADDING", (1, 0), (1, 0), 1.3)]))
    return outer


class ParameterTable(Flowable):
    """The stabilometry parameter table (Parameter | Left | Right | Both), drawn like the template's picture:
    a light card, grey column heads and every value in its own rounded box."""

    ROWS = (("sway_distance", "Sway Distance", "mm", 2), ("sway_velocity", "Sway Velocity", "mm/s", 2),
            ("bilateral", "Bilateral Weight Distribution", "%", 2), ("anterior", "Anterior Weight Distribution", "%", 2),
            ("posterior", "Posterior Weight Distribution", "%", 2),
            ("max_ml", "Maximum Medio Lateral Deviation", "mm", 2),
            ("max_ant", "Maximum Anterior Deviation", "mm", 2), ("max_post", "Maximum Posterior Deviation", "mm", 2))

    def __init__(self, groups, width, rows=None):
        """groups: [(title, {row_key: {"left"/"right"/"both": value}})]; rows: subset of ROWS (default all)"""
        super().__init__()
        self.groups = groups
        self.width = width
        self.rows = tuple(rows) if rows else self.ROWS
        self.row_h = 18.2
        self.height = 34 + self.row_h * len(self.rows) + 10

    def wrap(self, aw, ah):
        return self.width, self.height

    def draw(self):
        c = self.canv
        f = fonts()["sans"]
        n_cols = 3 * len(self.groups)
        label_w = 138.0
        col_w = (self.width - label_w - 8) / n_cols
        c.saveState()
        c.setStrokeColor(colors.HexColor("#D9DEE5"))
        c.setFillColor(colors.white)
        c.setLineWidth(0.7)
        c.roundRect(0, 0, self.width, self.height, 6, stroke=1, fill=1)
        top = self.height - 12
        # group titles
        c.setFont(f["medium"], 8.6)
        c.setFillColor(colors.HexColor("#374151"))
        for g, (title, _vals) in enumerate(self.groups):
            x0 = label_w + g * 3 * col_w
            c.drawCentredString(x0 + 1.5 * col_w, top, title)
        # column heads
        y = top - 14
        c.setFont(f["regular"], 7.6)
        c.setFillColor(colors.HexColor("#9CA3AF"))
        c.drawString(8, y, "Parameter")
        for g in range(len(self.groups)):
            for k, name in enumerate(("Left", "Right", "Both")):
                x = label_w + (3 * g + k) * col_w
                c.drawCentredString(x + col_w / 2, y, name)
        # rows
        y -= 6
        for key, name, unit, dec in self.rows:
            y -= self.row_h
            c.setFont(f["medium"], 7.4)
            c.setFillColor(colors.HexColor("#1F2937"))
            c.drawString(8, y + 5.5, name)
            for g, (_title, vals) in enumerate(self.groups):
                row = vals.get(key) or {}
                for k, side in enumerate(("left", "right", "both")):
                    x = label_w + (3 * g + k) * col_w
                    c.setFillColor(colors.HexColor("#F5F9FF"))
                    c.setStrokeColor(colors.HexColor("#A9C4E6"))
                    c.setLineWidth(0.6)
                    c.roundRect(x + 2.5, y + 1.5, col_w - 5, 12.5, 2.5, stroke=1, fill=1)
                    v = row.get(side)
                    text = "-" if v is None or not np.isfinite(float(v)) else f"{float(v):.{dec}f} {unit}"
                    c.setFillColor(colors.HexColor("#111827"))
                    size = 7.2 if len(text) <= 10 else 6.4
                    c.setFont(f["medium"], size)
                    c.drawCentredString(x + col_w / 2, y + 5.0, text)
        c.restoreState()


# ============================================================
# STORY - pieces shared by the three reports (clinic template)
# ============================================================

def _session_date(payload):
    when = S.parse_timestamp(payload.get("timestamp") or os.path.basename(os.path.normpath(payload.get("path") or "")))
    return (when or datetime.now()).strftime("%d/%m/%Y")


def _bmi(weight, height):
    try:
        w, h = float(weight), float(height)
        return w / (h / 100.0) ** 2 if w > 0 and h > 0 else None
    except (TypeError, ValueError):
        return None


def _units(unit):
    """(label, average key, maximum key) of a pressure unit. 1.3: the N/m² keys are not stored anywhere - _pv()
    makes them from the kPa values (x 1000), so every report reads its pressures through _pv / _pf."""
    if unit == "N/m2":
        return "N/m²", "average_pressure(n/m2)", "maximum_pressure(n/m2)"
    ul = "g/cm²" if unit == "g/cm2" else "kPa"
    akey = "average_pressure(kpa)" if unit == "kPa" else "average_pressure(g/cm2)"
    mkey = "maximum_pressure(kpa)" if unit == "kPa" else "maximum_pressure(g/cm2)"
    return ul, akey, mkey


def _pv(d, key):
    """A stats value; the N/m² keys of _units() are made from the stored kPa value."""
    return P.info_value(d or {}, key)


def _pf(d, key):
    """A stats value as printed (N/m² without decimals, kPa / g/cm² with two)."""
    return _fmt(_pv(d, key), P.info_decimals(key))


def _head(payload, title, st):
    """Room for the GATI header, the date (right) and the underlined blue title."""
    return [Spacer(1, 74), Paragraph(f"Date: {_session_date(payload)}", st["date"]), Spacer(1, 10),
            Paragraph(f"<u>{_esc(title)}</u>", st["title"]), Spacer(1, 4)]


def _demographics(payload, options, info, st):
    """(section 1 flowables, demographics, name, weight, height)."""
    demo = dict(options.get("demographic_values") or {})
    for k in ("age", "gender", "shoe_size", "foot_joint_condition"):
        if demo.get(k) in (None, ""):
            demo[k] = info.get(k)
    name = payload.get("subject") or info.get("name") or "-"
    weight = payload.get("weight_kg") or info.get("weight_kg")
    height = info.get("height_cm")
    flow = []
    if options.get("demographics", True):
        bmi = _bmi(weight, height)
        age_gender = " / ".join(str(v) for v in (demo.get("age"), demo.get("gender")) if v)
        rows = [[f"Name: {name}", f"Age/Gender: {age_gender}"],
                [f"Height: {_fmt(height, 0, 'cm')}" if height else "Height", f"Shoe Size: {demo.get('shoe_size') or ''}"],
                [f"Weight: {_fmt(weight, 1, 'kg')}" if weight else "Weight",
                 f"Foot / Joint Condition: {demo.get('foot_joint_condition') or ''}"],      # v38.3: from Data Collection
                [f"BMI: {_fmt(bmi, 1)}" if bmi else "BMI", ""],
                # v38.3: one merged row for the doctor to fill in by hand - the label and two empty lines
                ["<b>Doctor's Diagnosis:</b><br/>&nbsp;<br/>&nbsp;", ""]]
        flow = [h1(1, "Demographic Details:", st), Indenter(left=INDENT),
                grid_table(rows, [247.4, 167.8], st, spans=[((0, 4), (1, 4))]), Indenter(left=-INDENT),
                Spacer(1, 22)]
    return flow, demo, name, weight, height


def _zoomed_out(src, margin=0.16):
    """PNG bytes of the image with a margin of its own background around it, so the feet don't touch the
    frame (a foot is ~25 cm on the 28 cm mat). Background = white if the corners are white (Remove
    background), else the jet no-contact blue. Returns `src` unchanged if it can't be read."""
    import cv2
    try:
        if isinstance(src, (bytes, bytearray)):
            img = cv2.imdecode(np.frombuffer(src, np.uint8), cv2.IMREAD_COLOR)
        else:
            img = P.read_image(src)
    except Exception:
        img = None
    if img is None:
        return src
    h, w = img.shape[:2]
    corners = [img[0, 0], img[0, w - 1], img[h - 1, 0], img[h - 1, w - 1]]
    white = sum(bool((c >= 250).all()) for c in corners) >= 2
    color = (255, 255, 255) if white else (128, 0, 0)          # BGR: jet level 0 (dark blue)
    m = int(round(max(h, w) * margin))
    padded = cv2.copyMakeBorder(img, m, m, m, m, cv2.BORDER_CONSTANT, value=color)
    ok, buf = cv2.imencode(".png", padded)
    return buf.tobytes() if ok else src


def _image_pair(items, st, max_h=190.0):
    """[(path or PNG bytes, caption)] side by side, captions underneath (template italics).
    The images are shown slightly zoomed out (see _zoomed_out)."""
    from reportlab.platypus import Image as RLImage
    gap = 18.0
    col_w = (TEXT_W - INDENT - gap) / 2.0
    cells, caps = [], []
    for item in items:                                   # (src, caption) or (src, caption, raw matrix) - v38.5
        src, cap = item[0], item[1]
        ok = src is not None and (not isinstance(src, str) or os.path.isfile(src))
        if ok:
            src = _zoomed_out(clean_heatmap_source(src, item[2] if len(item) > 2 else None))
            iw, ih = _image_size(src)
            scale = min(col_w / iw, max_h / ih)
            data = io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src
            cells.append(RLImage(data, width=iw * scale, height=ih * scale))
        else:
            cells.append(Paragraph("Image not available.", st["note"]))
        caps.append(Paragraph(_esc(cap), st["caption"]))
    t = Table([cells, caps], colWidths=[col_w + gap, col_w], hAlign="LEFT")
    t.setStyle(TableStyle([("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                           ("RIGHTPADDING", (0, 0), (0, -1), gap), ("TOPPADDING", (0, 0), (-1, -1), 0),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 2), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return [Indenter(left=INDENT), t, Indenter(left=-INDENT)]


def _quadrant_block(groups, ul, st, note):
    """B. Pressure Distribution in 4 quadrants: groups = [(title, {"Q1".."Q4": stats}, avg key, max key)]."""
    q = lambda d, k: _pf(d, k)  # noqa: E731
    qrows = [["", "", "Left", "", "Right", ""],
             ["", "", f"Avg Pr ({ul})", f"Max Pr ({ul})", f"Avg Pr ({ul})", f"Max Pr ({ul})"]]
    span_cmds = [((2, 0), (3, 0)), ((4, 0), (5, 0)), ((0, 0), (1, 1))]
    for g, (title, dd, ak, mk) in enumerate(groups):
        r = len(qrows)
        qrows.append([title, "Hind foot" if g == 0 else ("Hind foot" if g == 1 else "Hindfoot"),
                      q(dd.get("Q3"), ak), q(dd.get("Q3"), mk), q(dd.get("Q4"), ak), q(dd.get("Q4"), mk)])
        qrows.append(["", "Forefoot", q(dd.get("Q1"), ak), q(dd.get("Q1"), mk), q(dd.get("Q2"), ak),
                      q(dd.get("Q2"), mk)])
        span_cmds.append(((0, r), (0, r + 1)))
    t = grid_table(qrows, [96.0, 85.9, 62.8, 46.7, 73.2, 51.0], st, header_rows=2, center_cols=(0, 2, 3, 4, 5),
                   spans=span_cmds, bold_cells={(0, 2), (0, 4)})
    return KeepTogether([
        h2("B", "Pressure Distribution", st, rest="(in 4 Quadrants - Forefoot and Hind foot- Left & Right side)"),
        Indenter(left=INDENT), t, Indenter(left=-INDENT), Paragraph(note, st["note"]),
    ])


def _parameter_block(groups, note, st, rows=None):
    return KeepTogether([Indenter(left=INDENT), ParameterTable(groups, 429.0, rows=rows), Indenter(left=-INDENT),
                         Paragraph(note, st["note"])])


# v38.4: foot type in the Foot Metrics tables (core/spot_geometry.arch_indices)
FOOT_TYPE_NOTE = ("Foot type: Cavanagh–Rodgers arch index of the Contact-area footprint (the pixels \u2265 the Area "
                  "threshold) = the middle third's share of that area without the toes (front 20 % of its length) "
                  "along its heel\u2192toe axis; \u2264 0.21 high arch, 0.21–0.26 mid arch, \u2265 0.26 flat foot, "
                  "within 0.01 of a cut-off = borderline. A screening value; a high BMI makes feet read flatter.")


def _foot_type_of(contact, feet, foot):
    """v38.8: the foot type measured on the Contact-area footprint; the picture's footprint only without a raw frame."""
    if contact:
        return (contact.get("feet") or {}).get(foot) or NO_FOOT_TYPE
    return feet.get(foot) or NO_FOOT_TYPE
FOOT_TYPE_KEYS = ("arch_index", "arch_index_pressure", "foot_type", "borderline")


def foot_type_cell(foot):
    """"Mid arch / AI 0.24" (+ "borderline") for one foot's metrics; "–" without a value."""
    label, ai = (foot or {}).get("foot_type"), (foot or {}).get("arch_index")
    if not label or ai is None:
        return "–"
    return (f"<b>{_esc(label)}</b><br/>AI {float(ai):.2f}"
            + ("<br/><i>borderline</i>" if (foot or {}).get("borderline") else ""))


def foot_type_over_frames(frame_path, weight_kg, count=9):
    """Arch index of a recording: the mean over `count` frames spread over the folder of the selected frame (one frame
    on the 1.75 cm grid can move by a sensor). {"left": {...}, "right": {...}} - a foot without a value is left out."""
    from core import spot_geometry as G
    folder = frame_path if frame_path and os.path.isdir(frame_path) else os.path.dirname(frame_path or "")
    if not folder or not os.path.isdir(folder):
        return {}
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".png"))
    picks = list(dict.fromkeys(names[int(round(i * (len(names) - 1) / max(count - 1, 1)))]
                               for i in range(min(count, len(names)))))
    values = {"left": [], "right": []}
    for name in picks:
        fa = foot_analysis(os.path.join(folder, name), weight_kg)
        for foot in values:
            f = (fa or {}).get("feet", {}).get(foot) or {}
            if f.get("arch_index") is not None:
                values[foot].append((f["arch_index"], f.get("arch_index_pressure")))
    out = {}
    for foot, vals in values.items():
        if vals:
            ai = float(np.mean([v[0] for v in vals]))
            pressure = [v[1] for v in vals if v[1] is not None]
            label, borderline = G.arch_class(ai)
            out[foot] = {"arch_index": round(ai, 3), "foot_type": label, "borderline": borderline, "frames": len(vals),
                         "arch_index_pressure": round(float(np.mean(pressure)), 3) if pressure else None}
    return out


def _contact_note(contact, contact_from, ins):
    """The Foot Metrics note about contact area / insole area (v38.5)."""
    if contact:
        text = (f"Contact area = the normal contact area of {contact_from}, of it only the pixels whose ADC, per pixel "
                f"after the smoothing (as read out in the Mid-Frame Overview), is \u2265 {contact['threshold']:g} – the "
                f"Area threshold, separate from the picture background (left / right = picture halves). ")
    else:
        text = "Contact area from the picture (no raw frame found). "
    return text + ("Insole area from the shoe size (built-in UK chart, or the clinic's "
                   "assets/report_template/insole_size_chart.json). " if ins else "Insole area: no usable shoe size. ")


def _area_row_values(contact, feet, comb, ins):
    """(contact L, R, both), (insole L, R, both), (% L, R, both) of the Foot Metrics table."""
    if contact:
        area = (contact["left"], contact["right"], contact["both"])
    else:
        area = (feet["left"].get("area_cm2"), feet["right"].get("area_cm2"), comb.get("contact_area_cm2"))
    insole = (ins, ins, 2.0 * ins if ins else None)
    pct = tuple(100.0 * a / i if a is not None and i else None for a, i in zip(area, insole))
    return area, insole, pct


def _foot_metrics_block(feet, comb, ins, st, lead, contact=None, contact_from="the frame", unit="kPa"):
    """C. Foot Metrics of one frame: contact area (v38.5: raw sensors >= the Report threshold), insole area (shoe size)
    and contact / insole, length / width, foot type, force and pressures."""
    st_l, st_r = feet["left"].get("stats") or {}, feet["right"].get("stats") or {}
    area, insole, pct = _area_row_values(contact, feet, comb, ins)
    rows = [["", "Left", "Right", "Both"],
            ["Contact area (cm²)"] + [_fmt(v) for v in area],
            ["Insole area (cm²)"] + [_fmt(v) for v in insole],
            ["Contact / insole (%)"] + [_fmt(v, 1) for v in pct],
            ["Length of the foot (cm)", _fmt(feet["left"].get("length_cm"), 1),
             _fmt(feet["right"].get("length_cm"), 1), ""],
            ["Width of the foot (cm)", _fmt(feet["left"].get("width_cm"), 1), _fmt(feet["right"].get("width_cm"), 1), ""],
            ["Foot type (arch index)", foot_type_cell(_foot_type_of(contact, feet, "left")),
             foot_type_cell(_foot_type_of(contact, feet, "right")), ""],
            ["Total force (N)", _fmt(st_l.get("total_force_N")), _fmt(st_r.get("total_force_N")),
             _fmt(comb.get("total_force_N"))]]
    if unit == "N/m2":                         # 1.3: one row each, in N/m² (= kPa x 1000)
        units = (("N/m²", "average_pressure(n/m2)", "maximum_pressure(n/m2)"),)
    else:                                      # as before: kPa and g/cm²
        units = (("kPa", "average_pressure(kpa)", "maximum_pressure(kpa)"),
                 ("g/cm²", "average_pressure(g/cm2)", "maximum_pressure(g/cm2)"))
    rows += [[f"Average pressure ({ul})", _pf(st_l, ak), _pf(st_r, ak), _pf(comb, ak)] for ul, ak, _mk in units[:1]]
    rows += [[f"Maximum pressure ({ul})", _pf(st_l, mk), _pf(st_r, mk), _pf(comb, mk)] for ul, _ak, mk in units[:1]]
    rows += [[f"Average pressure ({ul})", _pf(st_l, ak), _pf(st_r, ak), _pf(comb, ak)] for ul, ak, _mk in units[1:]]
    rows += [[f"Maximum pressure ({ul})", _pf(st_l, mk), _pf(st_r, mk), _pf(comb, mk)] for ul, _ak, mk in units[1:]]
    t = grid_table(rows, [191.3, 74.6, 74.6, 74.7], st, header_rows=1, center_cols=(1, 2, 3), bold_header=True)
    notes = [f"{lead} " + _contact_note(contact, contact_from, ins)
             + "Length / width along / across the foot axis of the contact area. " + FOOT_TYPE_NOTE]
    return KeepTogether([h2("C", "Foot Metrics:", st), Indenter(left=INDENT), t, Indenter(left=-INDENT),
                         Paragraph(" ".join(notes), st["note"])])


def _balance_section(post, cpal, st, number=3):
    """N. Balance Analysis: A. CG (Advanced View print)  B. CG along the frames  C. sway metrics."""
    heading = h1(number, "Balance Analysis:", st)
    flow = [CondPageBreak(250)]
    if post is None:
        flow += [heading, Paragraph("The Postural test was not recorded in this session.",
                                    ParagraphStyle("np", parent=st["body"], leftIndent=54))]
        return flow
    import pdf_report_generator as R
    state = dict(post["cg_state"] or {})
    state["advanced"] = True
    if not any((state.get("limits") or {}).values()):
        # no view from the app: the app's default view (fitted to the data, same scale for both eyes)
        state["limits"] = charts.cg_fit_limits(post["dev"])
    img = R.render_cg(post["dev"], state, cpal)
    flow.append(KeepTogether([heading, h2("A", "CG", st), fitted_image(img, 387.0, 305.0, x=INDENT)]))
    flow.append(Spacer(1, 12))
    img2 = render_cg_along_frames(post["dev"].get("open"), post["dev"].get("close"), cpal)
    flow.append(KeepTogether([h2("B", "CG variation (Open vs closed eyes)", st),
                              fitted_image(img2, TEXT_W - INDENT, 200.0, x=INDENT)]))
    flow.append(Spacer(1, 12))
    so, sc = post["sway"].get("open") or {}, post["sway"].get("close") or {}
    sm_head = Paragraph('<font color="#00B0F0">Sway Metrics:</font>',
                        ParagraphStyle("h2c", parent=st["h2"], bulletColor=BLUE), bulletText="C.")
    flow.append(KeepTogether([sm_head, Indenter(left=INDENT - 0.6), sway_tables(so, sc),
                              Indenter(left=-(INDENT - 0.6))]))
    return flow


def _summary_and_remarks(lines, options, st):
    flow = []
    box_w, box_h = 484.6, 156.6
    if options.get("summary", True):
        bullets = [Paragraph(_esc(t), st["box_bullet"], bulletText="•") for t in lines]
        flow.append(KeepTogether([Paragraph("Summary of Machine Auto Conclusions:", st["plain_h"]),
                                  RoundBox(box_w, box_h, bullets)]))
        flow.append(Spacer(1, 24))
    if options.get("remarks", True):
        remarks = (options.get("remarks_text") or "").strip()
        paras = [Paragraph(_esc(line), st["box"]) for line in remarks.splitlines() if line.strip()]
        flow.append(KeepTogether([Paragraph("Remarks: Clinicians manual notes, interpretation; stage of evaluation, "
                                            "advice for rehab", st["plain_h"]), RoundBox(box_w, box_h, paras)]))
    return flow


# ---------------- auto conclusions (neutral statements; the clinician interprets them)

CLOSING_LINE = "Generated automatically from the measured values - to be interpreted by the clinician."


def _split_line(split, label):
    if not (split and split.get("left") and split.get("right")):
        return None
    lp, rp = split["left"]["share_pct"], split["right"]["share_pct"]
    side = "left" if lp > rp else "right"
    note = f" – more load on the {side} foot" if abs(lp - rp) >= 10 else " – near-symmetric"
    return f"{label}: left {lp:.1f} % / right {rp:.1f} % of body weight{note}."


def _sway_lines(post):
    out = []
    so, sc = post["sway"].get("open") or {}, post["sway"].get("close") or {}
    r = SW.romberg(so.get("hull_area_mm2"), sc.get("hull_area_mm2"))
    if r is not None:
        word = "larger" if r > 1 else "smaller"
        out.append(f"Sway area (convex hull) {_fmt(so.get('hull_area_mm2'), 1)} mm² eyes open vs "
                   f"{_fmt(sc.get('hull_area_mm2'), 1)} mm² eyes closed: {word} with eyes closed "
                   f"(EC/EO {r:.2f}).")
    v = SW.romberg(so.get("mean_velocity_mm_s"), sc.get("mean_velocity_mm_s"))
    if v is not None:
        out.append(f"Mean CG velocity {_fmt(so.get('mean_velocity_mm_s'))} → "
                   f"{_fmt(sc.get('mean_velocity_mm_s'))} mm/s (EC/EO {v:.2f}).")
    return out


def _conclusions(spot, post, demo):
    """Spot Marching report."""
    out = []
    line = _split_line(spot["baseline"].get("load_split") or {}, "Static standing")
    if line:
        out.append(line)
    if post:
        out += _sway_lines(post)
    sm = spot["summary"]
    for foot in ("left", "right"):
        a = sm["angle"][foot]["all"]
        if a["avg"] is not None:
            # analysis version 6 stores outward = + for BOTH feet (spot_geometry.progression_angle flips the left
            # foot already) - v37 flipped the left foot a second time and called a left toe-out "toe-in"
            direction = "toe-out" if a["avg"] > 0 else "toe-in"
            out.append(f"{foot.title()} foot progression angle {a['avg']:+.1f}° ± {a['sd']:.1f}° "
                       f"({direction} relative to the vertical; {a['n']} valid frames).")
    d = sm["distance"]
    if d["forefoot"]["all"]["mean"] is not None:
        out.append(f"Distance between the feet (front / back ends) during double support: forefoot {d['forefoot']['all']['mean']:.1f} cm, "
                   f"hindfoot {d['hindfoot']['all']['mean']:.1f} cm ({d['forefoot']['all']['n']} frames).")
    ss = sm["stance_swing"]
    if ss["left"]["all"]["stance_pct"] is not None and ss["right"]["all"]["stance_pct"] is not None:
        out.append(f"Stance / swing: left {ss['left']['all']['stance_pct']:.0f} / {ss['left']['all']['swing_pct']:.0f} %, "
                   f"right {ss['right']['all']['stance_pct']:.0f} / {ss['right']['all']['swing_pct']:.0f} %.")
    out.append(CLOSING_LINE)
    return out


def _static_conclusions(fa, unit):
    ul, akey, mkey = _units(unit)
    out = []
    if fa is None:
        return ["The heatmap could not be decoded, so no values are available.", CLOSING_LINE]
    line = _split_line(fa["load_split"] or {}, "Static standing")
    if line:
        out.append(line)
    forces = [float((fa["four_quadrant"].get(q) or {}).get("total_force_N") or 0.0) for q in ("Q1", "Q2", "Q3", "Q4")]
    dist = _distribution(forces)
    if dist:
        out.append(f"Forefoot / hind foot: {dist['anterior']['both']:.1f} % / {dist['posterior']['both']:.1f} % "
                   f"of the load.")
    feet, comb = fa["feet"], fa["combined"] or {}
    out.append(f"Contact area: left {_fmt(feet['left']['area_cm2'], 1)} cm², right "
               f"{_fmt(feet['right']['area_cm2'], 1)} cm² (total {_fmt(comb.get('contact_area_cm2'), 1)} cm²).")
    peak = {f: _pv(feet[f].get("stats"), mkey) for f in ("left", "right")}
    if peak["left"] is not None and peak["right"] is not None:
        if abs(peak["left"] - peak["right"]) < 0.005 * P.unit_factor(unit):
            where = "under both feet"
        else:
            where = "under the " + ("left" if peak["left"] > peak["right"] else "right") + " foot"
        out.append(f"Peak pressure {_fmt(max(peak.values()), P.info_decimals(mkey))} {ul} {where}; average pressure "
                   f"{_pf(comb, akey)} {ul}.")
    out.append(f"Combined CG {_fmt(comb.get('cg variation(x direction)'))} cm (x) / "
               f"{_fmt(comb.get('cg variation (in y direction)'))} cm (y) from the mat centre.")
    out.append(CLOSING_LINE)
    return out


def _postural_conclusions(post):
    out = []
    if post is None:
        return ["No CG data was found for this session.", CLOSING_LINE]
    for side, name in (("open", "Eyes open"), ("close", "Eyes closed")):
        b = post["params"][side]["bilateral"]
        if b.get("left") is not None and b.get("right") is not None:
            lp, rp = b["left"], b["right"]
            note = (f" – more load on the {'left' if lp > rp else 'right'} foot" if abs(lp - rp) >= 10
                    else " – near-symmetric")
            out.append(f"{name}: left {lp:.1f} % / right {rp:.1f} % of body weight (mean over the frames){note}.")
    out += _sway_lines(post)
    ao, ac = post["params"]["open"]["anterior"].get("both"), post["params"]["close"]["anterior"].get("both")
    if ao is not None and ac is not None:
        out.append(f"Forefoot share of the load {ao:.1f} % (eyes open) → {ac:.1f} % (eyes closed).")
    out.append(CLOSING_LINE)
    return out


# ---------------- one heatmap image -> per-foot numbers (Static and Postural reports)

def foot_analysis(image_path, weight_kg, colormap="opencv"):
    """Per-foot contact area, length / width, force and pressures, 4 quadrants, load split and CG of one
    heatmap image - the same calls as the Spot Marching baseline analysis. None if it can't be decoded."""
    from core import spot_geometry as G
    if not image_path or not os.path.isfile(image_path):
        return None
    maps = P.compute_pressure_maps(image_path, weight_kg if weight_kg else 1.0, colormap=colormap)
    if maps is None:
        return None
    info = P.region_static_info(maps)
    cmx, cmy = maps["mat_width_cm"] / maps["width"], maps["mat_height_cm"] / maps["height"]
    feet = {}
    for foot, mask in zip(("left", "right"), P.foot_masks(maps)):
        pts = G.progression_points(mask, maps["relative"])
        length, width = G.foot_dimensions(mask, pts, cmx, cmy) if pts else (None, None)
        feet[foot] = {"area_cm2": info["individual"][foot]["contact_area_cm2"], "length_cm": length,
                      "width_cm": width, "stats": info["individual"][foot]}
        feet[foot].update(G.arch_indices(mask, pts, maps["relative"], cmx, cmy) or {})      # v38.4: foot type
    return {"feet": feet, "combined": P.stats_from_pressure_maps(maps), "four_quadrant": info["4_quadrant"],
            "load_split": P.left_right_split(maps)}


WEIGHT_ROWS = tuple(r for r in ParameterTable.ROWS if r[0] in ("bilateral", "anterior", "posterior"))


# ============================================================
# SPOT MARCHING REPORT
# ============================================================

def build_story(payload, options, unit, accent=None, contrast=None, progress=None):
    import spot_marching_module as SM
    st = styles()
    path = payload["path"]
    spot = payload.get("spot") or SM.load_or_analyze(path)
    ratio = float(spot.get("valid_ratio", 0.85))
    info = dict(payload.get("info") or S.read_session_info(path))
    ul, akey, mkey = _units(unit)
    cpal = _cpal(accent, contrast)
    b = spot["baseline"]
    postural_payload = payload.get("postural") or {}
    post = collect_postural(S.spot_postural_path(path), unit, postural_payload.get("cg_state"))

    story = _head(payload, REPORT_TITLES["spot_marching"], st)
    demo_flow, demo, name, weight, height = _demographics(payload, options, info, st)
    images = {k: os.path.join(path, v) for k, v in (b.get("images") or {}).items()}
    if not images.get("cop") or not os.path.isfile(images["cop"]):
        images.update(SM.write_baseline_images(path, weight))
    story += demo_flow

    # 2. Foot Map
    if options.get("foot_map", True):
        story.append(h1(2, "Foot Map:", st))
        # the baseline picture: centred, 75 % of the page width (it is square, so also 75 % tall)
        base_w = 0.75 * PAGE_W
        cop_src = clean_heatmap_source(images.get("cop"), _adc_file(S.find_spot_baseline(path).get("adc")))
        caption = ("Baseline: middle frame of the Postural test, eyes open."
                   if SM.baseline_source(path).get("source") == "postural_mid" else
                   "Static baseline captured before Spot Marching (initial frame).")
        story.append(h2("A", "COP in eyes open (Avg. COP pic)", st))
        if cop_src is not None and not (isinstance(cop_src, str) and not os.path.isfile(cop_src)):
            # v38.3: as large as fits on the rest of page 1 (at most 75 % of the page width) - never pushed to page 2
            story += [FitToPage(cop_src, base_w, base_w, reserve=26.0),
                      Paragraph(caption, ParagraphStyle("c1", parent=st["caption"], alignment=TA_CENTER))]
        story.append(Spacer(1, 14))
        # B. four quadrants: static baseline (this image) + eyes open / closed from the Postural test
        four = b.get("four_quadrant") or {}
        groups = [("Static (baseline)", {"Q1": four.get("Q1"), "Q2": four.get("Q2"), "Q3": four.get("Q3"),
                                         "Q4": four.get("Q4")}, akey, mkey)]
        if post:
            for side, title in (("open", "Eyes Open"), ("close", "Eyes closed")):
                groups.append((title, {k: {akey: v["avg"], mkey: v["max"]} for k, v in post["quadrants"][side].items()},
                               akey, mkey))
        else:
            groups += [("Eyes Open", {}, akey, mkey), ("Eyes closed", {}, akey, mkey)]
        story.append(_quadrant_block(groups, ul, st,
                                     "Quadrants of the heatmap: forefoot = upper half, hind foot = lower half, left / right = image "
                                     "halves. Static = the baseline image above; eyes open / closed = mean of the frame averages and "
                                     "highest frame maximum of the Postural test."))
        story.append(Spacer(1, 12))
        pgroups = ([("Eyes Open", post["params"]["open"]), ("Eyes Closed", post["params"]["close"])] if post
                   else [("Static baseline", _static_params(b))])
        story.append(_parameter_block(pgroups, "Sway distance / velocity and the deviations come from the CG of the "
                                               "Postural test (same samples as section 3); deviations are measured from "
                                               "the mean position. Weight distribution = share of the decoded force.", st))
        story.append(Spacer(1, 14))
        # C. Foot Metrics (static baseline); v38.4: foot type - computed here for analyses made before it was stored
        base_feet = {f: dict(b["feet"][f]) for f in ("left", "right")}
        if any(base_feet[f].get("arch_index") is None for f in base_feet):
            try:
                base_img, base_cmap, _legacy = SM._baseline_image(path)
                fa_base = foot_analysis(base_img, weight, colormap=base_cmap) or {}
                for f in base_feet:
                    base_feet[f].update({k: (fa_base.get("feet") or {}).get(f, {}).get(k) for k in FOOT_TYPE_KEYS})
            except Exception:
                pass
        # v38.5: contact area = one raw frame - the middle eyes-open frame of the Postural test, else the baseline
        sub = S.spot_postural_path(path)
        contact_matrix, contact_from = (_mid_matrix(sub, "open") if sub else None), \
            "the middle frame of the Postural test (eyes open)"
        if contact_matrix is None:
            contact_matrix, contact_from = _adc_file(S.find_spot_baseline(path).get("adc")), "the baseline frame"
            sub = None
        story.append(_foot_metrics_block(base_feet, b.get("combined") or {}, insole_area(demo.get("shoe_size")), st,
                                         "Static baseline.", contact=contact_areas(contact_matrix, session_dir=sub or path),
                                         contact_from=contact_from, unit=unit))
        story.append(Spacer(1, 16))
    if progress:
        progress(0.45, "Balance analysis…")

    # 3. Balance Analysis
    if options.get("balance", True):
        story += _balance_section(post, cpal, st, 3)
        story.append(Spacer(1, 18))
    if progress:
        progress(0.7, "Spot marching…")

    # 4. Spot Marching
    if options.get("spot", True):
        sm = spot["summary"]
        story.append(CondPageBreak(330))
        story.append(h1(4, "Spot Marching:", st))
        frames_row = angle_frames_row(spot, path, ratio, TEXT_W - INDENT)
        rows = [["", "Foot Progression Angle", ""]]
        for foot in ("left", "right"):
            a = sm["angle"][foot]["all"]
            for j, (k, nm) in enumerate((("avg", "Avg"), ("max", "Max"), ("min", "Min"), ("sd", "SD"))):
                rows.append([foot.title() if j == 0 else "", nm, _deg(a.get(k))])
        t = grid_table(rows, [141.7, 127.6, 120.5], st, spans=[((0, 1), (0, 4)), ((0, 5), (0, 8))], valign="MIDDLE",
                       center_cols=(2,))
        story.append(KeepTogether([
            h2("A", "Foot progression angle", st, color=CYAN),
            Indenter(left=INDENT), frames_row if frames_row is not None else Spacer(1, 1),
            Spacer(1, 8), t, Indenter(left=-INDENT),
            Paragraph(f"Angle of the heel\u2192toe axis from the vertical (Point 1 / Point 2 = centres of the "
                      f"forefoot / hindfoot contours: toe-end and heel-end 40 % of the foot, contour at half of "
                      f"that zone's peak pressure, lowest contour when there are two); outward = +, inward = \u2212 "
                      f"(right foot: clockwise +, counter-clockwise \u2212; left foot: counter-clockwise +, clockwise \u2212). Only frames where that foot's area \u2265 {ratio * 100:.0f} % of its "
                      f"baseline area: left n = {sm['angle']['left']['all']['n']}, right n = "
                      f"{sm['angle']['right']['all']['n']} (eyes open and closed). The two pictures are examples: one left foot (left) and one right foot (right), "
                      f"each the frame whose foot area is closest to the mean of that foot's maximum contact areas.", st["note"]),
        ]))
        story.append(Spacer(1, 12))
        d = sm["distance"]
        pick = pick_distance_frame(spot)
        dframe = dval = None
        if pick:
            import spot_marching_module as SM
            from core import spot_geometry as G
            deye, drec = pick
            dval = drec["distance"]
            dframe = _frame_png(path, drec, lambda raw: G.draw_distance_overlay(raw, drec, SM.EYE_LABEL[deye], factor=2))
        # the table shows the values measured on the printed frame
        fore = dval["forefoot_cm"] if dval else d["forefoot"]["all"]["mean"]
        hind = dval["hindfoot_cm"] if dval else d["hindfoot"]["all"]["mean"]
        rows = [["", "Distance (cm)", ""],
                ["Left Forefoot", _fmt(fore), "Right Fore foot"],
                ["Left Hind foot", _fmt(hind), "Right Hind foot"]]
        parts = [
            h2("B", "Distance between 2 feet", st, color=CYAN,
               rest="(front end to front end, back end to back end of the foot lines)"),
            Indenter(left=INDENT), grid_table(rows, [136.6, 138.9, 139.3], st, center_cols=(1,)), Indenter(left=-INDENT),
        ]
        if dval:
            n_ok = d["forefoot"]["all"]["n"]
            note = (f"Each foot's angle line (Point 1 / Point 2) is extended forwards and backwards to where the "
                    f"contact ends; forefoot = distance between the two front ends, hind foot = between the two back "
                    f"ends. Values are from frame {drec['frame']} ({SM.EYE_LABEL[deye]}), the recorded frame in which the left and right "
                    f"foot angles are closest to their averages, among the {n_ok} frames in which both feet are \u2265 {ratio * 100:.0f} % of their baseline "
                    f"area (mean forefoot {_fmt(d['forefoot']['all']['mean'])} \u00b1 {_fmt(d['forefoot']['all']['sd'])} cm, "
                    f"hind foot {_fmt(d['hindfoot']['all']['mean'])} \u00b1 {_fmt(d['hindfoot']['all']['sd'])} cm).")
        else:
            note = (f"No frame had both feet \u2265 {ratio * 100:.0f} % of their baseline area, so no distance could "
                    f"be measured.")
        parts.append(Paragraph(note, st["note"]))
        if dframe:
            iw, ih = _image_size(dframe)
            w = min(300.0, TEXT_W - INDENT)
            parts += [Spacer(1, 6), SpanImage(dframe, w, w * ih / iw, x=INDENT)]
        story.append(KeepTogether(parts))
        story.append(Spacer(1, 12))
        ss = sm["stance_swing"]
        rows = [["", "Stance %", "Swing %", "Stance Time (Sec)", "Swing Time (Sec)"]]
        for foot in ("left", "right"):
            a = ss[foot]["all"]
            rows.append([foot.title(), _fmt(a["stance_pct"], 1), _fmt(a["swing_pct"], 1), _fmt(a["stance_phase_s"]),
                         _fmt(a["swing_phase_s"])])
        story.append(KeepTogether([
            h2("C", "Stance and Swing phase Duration:", st, color=CYAN),
            Indenter(left=INDENT), grid_table(rows, [77.6, 57.0, 70.9, 106.3, 103.8], st, center_cols=(1, 2, 3, 4)),
            Indenter(left=-INDENT),
            Paragraph(f"Stance = the foot's contact area \u2265 {100 * float(spot.get('contact_ratio') or 0.05):g} % "
                      f"of its baseline area, swing = below. % of the "
                      "recorded marching time (eyes open + closed); times = mean duration of one complete phase.",
                      st["note"]),
        ]))
        story.append(Spacer(1, 26))

    story += _summary_and_remarks(_conclusions(spot, post, demo), options, st)
    return story


# ============================================================
# STATIC REPORT (same template, the static snapshot's own data)
# ============================================================

def _cg_block(fa, st):
    """D. Centre of gravity and load split of the static snapshot."""
    split = fa.get("load_split") or {}
    feet, comb = fa["feet"], fa.get("combined") or {}
    L, R = split.get("left") or {}, split.get("right") or {}
    sl, sr = feet["left"].get("stats") or {}, feet["right"].get("stats") or {}
    both_force = (L.get("force_N") or 0.0) + (R.get("force_N") or 0.0) if L and R else None
    rows = [["", "Left", "Right", "Both"],
            ["Share of body weight (%)", _fmt(L.get("share_pct"), 1), _fmt(R.get("share_pct"), 1),
             _fmt(100.0 if L and R else None, 1)],
            ["Force (N)", _fmt(L.get("force_N"), 1), _fmt(R.get("force_N"), 1), _fmt(both_force, 1)],
            ["CG X from the centre (cm)", _fmt(sl.get("cg variation(x direction)")),
             _fmt(sr.get("cg variation(x direction)")), _fmt(comb.get("cg variation(x direction)"))],
            ["CG Y from the centre (cm)", _fmt(sl.get("cg variation (in y direction)")),
             _fmt(sr.get("cg variation (in y direction)")), _fmt(comb.get("cg variation (in y direction)"))],
            ["CG → centre distance (cm)", _fmt(sl.get("distance between cg and center point")),
             _fmt(sr.get("distance between cg and center point")),
             _fmt(comb.get("distance between cg and center point"))]]
    t = grid_table(rows, [191.3, 74.6, 74.6, 74.7], st, header_rows=1, center_cols=(1, 2, 3), bold_header=True)
    return KeepTogether([h2("D", "Centre of Gravity and Load Split:", st), Indenter(left=INDENT), t,
                         Indenter(left=-INDENT),
                         Paragraph("Left / right = image halves. Each foot's CG is measured from the centre of its "
                                   "half, Both = combined CG from the mat centre (x to the right, y toward the heel).",
                                   st["note"])])


def build_static_story(payload, options, unit, accent=None, contrast=None, progress=None):
    st = styles()
    path = payload["path"]
    files = payload.get("files") or S.find_static_files(path)
    info = dict(payload.get("info") or S.read_session_info(path))
    ul, akey, mkey = _units(unit)

    story = _head(payload, REPORT_TITLES["static"], st)
    demo_flow, demo, name, weight, height = _demographics(payload, options, info, st)
    story += demo_flow
    if progress:
        progress(0.3, "Foot map…")
    fa = foot_analysis(files.get("frame"), weight, colormap=P.snapshot_colormap(files.get("frame")))

    # 2. Foot Map
    if options.get("foot_map", True):
        story.append(h1(2, "Foot Map:", st))
        story.append(KeepTogether(
            [h2("A", "Pressure map and COP", st, rest="(static snapshot)")]
            + _image_pair([(files.get("frame"), "Pressure heatmap as captured", _static_matrix(path)),
                           (files.get("cop_cg") or files.get("cop"), "Row-wise COP of each foot, left / right COP "
                                                                     "and combined CG", _static_matrix(path))], st)))
        story.append(Spacer(1, 14))
        if fa is None:
            story.append(Paragraph("The heatmap could not be decoded (image or body weight missing), so the foot "
                                   "map values are not available.", ParagraphStyle("nf", parent=st["body"], leftIndent=54)))
        else:
            story.append(_quadrant_block([("Static", fa["four_quadrant"], akey, mkey)], ul, st,
                                         "Quadrants of the heatmap: forefoot = upper half, hind foot = lower half, "
                                         "left / right = image halves."))
            story.append(Spacer(1, 12))
            story.append(_parameter_block([("Static snapshot", _static_params({"four_quadrant": fa["four_quadrant"]}))],
                                          "Weight distribution = share of the decoded force: bilateral = left / right "
                                          "half, anterior / posterior = forefoot / hind foot of each side (Both = whole "
                                          "image). Sway values need a recording (Postural test).", st, rows=WEIGHT_ROWS))
            story.append(Spacer(1, 14))
            story.append(_foot_metrics_block(fa["feet"], fa["combined"] or {}, insole_area(demo.get("shoe_size")), st,
                                             "Static snapshot.", contact=contact_areas(_static_matrix(path), session_dir=path),
                                             contact_from="the static snapshot", unit=unit))
            story.append(Spacer(1, 14))
            story.append(_cg_block(fa, st))
        story.append(Spacer(1, 22))
    if progress:
        progress(0.8, "Summary…")
    story += _summary_and_remarks(_static_conclusions(fa, unit), options, st)
    return story


# ============================================================
# POSTURAL REPORT (same template, the recording's own data)
# ============================================================

def _foot_metrics_two_eyes(fas, idx, st, unit, types=None, contact=None, ins=None):
    """C. Foot Metrics of the selected frame, eyes open and eyes closed side by side; types (v38.4) = the foot type of
    each recording (foot_type_over_frames)."""
    ul, akey, mkey = _units(unit)

    def val(eye, foot, key, d=2, stat=False):
        fa = fas.get(eye)
        if not fa:
            return "–"
        f = fa["feet"][foot]
        return _fmt(_pv(f.get("stats"), key) if stat else f.get(key), d)

    rows = [["", "Eyes Open", "", "Eyes Closed", ""], ["", "Left", "Right", "Left", "Right"]]
    for label_, key, d, stat in (("Contact area (cm²)", "area_cm2", 2, False),
                                 ("Length of the foot (cm)", "length_cm", 1, False),
                                 ("Width of the foot (cm)", "width_cm", 1, False),
                                 ("Total force (N)", "total_force_N", 2, True),
                                 (f"Average pressure ({ul})", akey, P.info_decimals(akey), True),
                                 (f"Maximum pressure ({ul})", mkey, P.info_decimals(mkey), True)):
        rows.append([label_] + [val(eye, foot, key, d, stat) for eye in ("open", "closed") for foot in ("left", "right")])
    types = types or {}
    contact = contact or {}
    if any(contact.values()):                  # v38.5: contact area of the middle frame of each recording (raw ADC)
        rows[2] = ["Contact area (cm²)"] + [_fmt((contact.get(eye) or {}).get(foot) if contact.get(eye) else None)
                                            for eye in ("open", "closed") for foot in ("left", "right")]
    rows.insert(3, ["Insole area (cm²)"] + [_fmt(ins)] * 4)
    rows.insert(4, ["Contact / insole (%)"] + [
        _fmt(100.0 * contact[eye][foot] / ins if ins and contact.get(eye) else None, 1)
        for eye in ("open", "closed") for foot in ("left", "right")])
    rows.insert(7, ["Foot type (arch index)"] + [foot_type_cell(types.get(eye, {}).get(foot) or
                                                                ((fas.get(eye) or {}).get("feet") or {}).get(foot))
                                                 for eye in ("open", "closed") for foot in ("left", "right")])
    t = grid_table(rows, [155.2, 65.0, 65.0, 65.0, 65.0], st, header_rows=2, center_cols=(1, 2, 3, 4),
                   bold_header=True, spans=[((1, 0), (2, 0)), ((3, 0), (4, 0)), ((0, 0), (0, 1))])
    return KeepTogether([h2("C", "Foot Metrics:", st, rest=f"(frame {idx})"), Indenter(left=INDENT), t,
                         Indenter(left=-INDENT),
                         Paragraph("The frame selected in the Mid-Frame Overview (the middle frame if none was "
                                   "selected). Left / right = image halves; length / width along / across the foot "
                                   "axis of the contact area. "
                                   + _contact_note(next((c for c in contact.values() if c), None),
                                                   "the middle frame of each recording", ins)
                                   + FOOT_TYPE_NOTE, st["note"])])


def _pressure_section(payload, cpal, unit, st, number):
    """N. Pressure Variation: maximum / average pressure of every frame, eyes open vs closed."""
    import pdf_report_generator as R
    ul, _a, _m = _units(unit)
    heading = h1(number, "Pressure Variation:", st)
    flow = [CondPageBreak(320)]
    data = payload.get("pressure")
    if data is None:
        flow += [heading, Paragraph("Pressure curves could not be computed for this session.",
                                    ParagraphStyle("npv", parent=st["body"], leftIndent=54))]
        return flow
    img = R.render_pressure(data, payload.get("pressure_state") or {}, cpal, unit)
    flow.append(KeepTogether([heading, h2("A", "Pressure per frame", st, rest="(eyes open vs eyes closed)"),
                              fitted_image(img, TEXT_W - INDENT, 300.0, x=INDENT)]))
    flow.append(Spacer(1, 12))
    s = data["series"]

    d = P.UNIT_DECIMALS.get(unit, 2)

    def ms(a):
        a = np.asarray(a, float)
        a = a[np.isfinite(a)]
        if not a.size:
            return "–", "–"
        return f"{a.mean():.{d}f} ± {a.std():.{d}f}", f"{a.max():.{d}f}"

    def series(eye, key):
        unit_series = s[eye][key]
        if unit in unit_series:
            return unit_series[unit]
        return np.asarray(unit_series[P.source_unit(unit)], float) * P.unit_factor(unit)

    rows = [["", "Eyes open", "Eyes closed"]]
    for key, name_ in (("max", "Maximum pressure"), ("avg", "Average pressure")):
        o_m, o_x = ms(series("open", key))
        c_m, c_x = ms(series("closed", key))
        rows.append([f"{name_} – mean ± SD", o_m, c_m])
        rows.append([f"{name_} – highest frame", o_x, c_x])
    flow.append(KeepTogether([h2("B", "Per-frame summary", st, rest=f"({ul})"), Indenter(left=INDENT),
                              grid_table(rows, [195.2, 110.0, 110.0], st, header_rows=1, center_cols=(1, 2),
                                         bold_header=True),
                              Indenter(left=-INDENT),
                              Paragraph("Each frame's pressure is decoded from its colours like the Static Info table "
                                        "(levels ≥ 10 = contact, body weight distributed over the contact).",
                                        st["note"])]))
    return flow


def build_postural_story(payload, options, unit, accent=None, contrast=None, progress=None):
    st = styles()
    path = payload["path"]
    files = payload.get("files") or S.load_postural_files(path)
    info = dict(payload.get("info") or getattr(files, "info", None) or S.read_session_info(path))
    ul, akey, mkey = _units(unit)
    cpal = _cpal(accent, contrast)
    post = collect_postural(path, unit, payload.get("cg_state"))

    story = _head(payload, REPORT_TITLES["postural"], st)
    demo_flow, demo, name, weight, height = _demographics(payload, options, info, st)
    story += demo_flow
    frames = payload.get("frames") or {}
    n = files.frame_count()
    idx = payload.get("frame_index")
    if idx is None:
        idx = max(n - 1, 0) // 2
    if progress:
        progress(0.3, "Foot map…")

    # 2. Foot Map
    if options.get("foot_map", True):
        story.append(h1(2, "Foot Map:", st))
        story.append(KeepTogether(
            [h2("A", "COP", st, rest=f"(frame {idx} of {max(n - 1, 0)})")]
            + _image_pair([(frames.get(("cop", eye)), f"Eyes {eye}", _picture_matrix(path, frames.get(("cop", eye)), idx))
                           for eye in ("open", "closed")], st)
            + [Paragraph("Row-wise centre of pressure of each foot in the frame selected in the Mid-Frame Overview "
                         "(the middle frame if none was selected).", st["note"])]))
        story.append(Spacer(1, 14))
        if post:
            groups = [(title, {k: {akey: v["avg"], mkey: v["max"]} for k, v in post["quadrants"][side].items()},
                       akey, mkey) for side, title in (("open", "Eyes Open"), ("close", "Eyes closed"))]
            story.append(_quadrant_block(groups, ul, st,
                                         "Quadrants of the heatmap: forefoot = upper half, hind foot = lower half, "
                                         "left / right = image halves. Mean of the frame averages and highest frame "
                                         "maximum of the recording."))
            story.append(Spacer(1, 12))
            story.append(_parameter_block([("Eyes Open", post["params"]["open"]), ("Eyes Closed", post["params"]["close"])],
                                          "Sway distance / velocity and the deviations come from the CG of the "
                                          "recording (same samples as section 3); deviations are measured from the mean "
                                          "position. Weight distribution = share of the decoded force, mean over the "
                                          "frames.", st))
            story.append(Spacer(1, 14))
        fas = {eye: foot_analysis(frames.get(("normal", eye)), weight) for eye in ("open", "closed")}
        contact = {eye: contact_areas(_mid_matrix(path, eye), session_dir=path) for eye in ("open", "closed")}
        # v38.8: the foot type of each column is measured on that column's Contact-area footprint
        types = {eye: (contact.get(eye) or {}).get("feet") or {} for eye in ("open", "closed")}
        story.append(_foot_metrics_two_eyes(fas, idx, st, unit, types, contact=contact,
                                            ins=insole_area(demo.get("shoe_size"))))
        story.append(Spacer(1, 16))
    if progress:
        progress(0.5, "Balance analysis…")

    # 3. Balance Analysis
    if options.get("balance", True):
        story += _balance_section(post, cpal, st, 3)
        story.append(Spacer(1, 18))
    if progress:
        progress(0.7, "Pressure variation…")

    # 4. Pressure Variation
    if options.get("pressure", True):
        story += _pressure_section(payload, cpal, unit, st, 4)
        story.append(Spacer(1, 22))
    story += _summary_and_remarks(_postural_conclusions(post), options, st)
    return story


# ============================================================
# DOCUMENT
# ============================================================

def _header_image():
    """The GATI header, cropped exactly like the template (srcRect l 4.307 %, t 1.785 %, r 2.196 %, b 83.395 %)."""
    path = os.path.join(_assets_dir(), "report_template", "gati_header.jpeg")
    if not os.path.isfile(path):
        return None
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        box = (int(round(w * 0.04307)), int(round(h * 0.01785)), int(round(w * (1 - 0.02196))),
               int(round(h * (1 - 0.83395))))
        crop = im.convert("RGB").crop(box)
        buf = io.BytesIO()
        crop.save(buf, format="JPEG", quality=92)
        return buf.getvalue()


def build_pdf(path, payload, options, unit="kPa", accent=None, contrast=None, progress=None):
    header = _header_image()

    def first_page(c, doc):
        if header:
            c.drawImage(ImageReader(io.BytesIO(header)), 19.5, PAGE_H - 13.0 - 124.5, 553.5, 124.5)

    frame = Frame(MARGIN, MARGIN, TEXT_W, PAGE_H - 2 * MARGIN, id="body", leftPadding=0, rightPadding=0,
                  topPadding=0, bottomPadding=0)
    subject = payload.get("subject") or "Subject"
    kind = payload.get("kind") or "spot_marching"
    title = REPORT_TITLES.get(kind, REPORT_TITLES["spot_marching"])
    doc = BaseDocTemplate(path, pagesize=A4, title=f"{subject} - {title}",
                          author="Plantar Analysis Framework", subject=title,
                          leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN)
    doc.addPageTemplates([PageTemplate(id="first", frames=[frame], onPage=first_page, autoNextPageTemplate="later"),
                          PageTemplate(id="later", frames=[frame])])
    _MATS.clear()                              # v38.5: raw frames are read again for every report
    _CTX["dir"] = payload.get("path")          # v38.6: per-pixel ADC with this session's threshold / sigma
    _CTX["area_threshold"] = options.get("contact_threshold")      # v38.7: None -> Settings -> Report
    set_background_removal(options.get("remove_background", _report_setting("report_remove_background", True)),
                           options.get("background_threshold", _report_setting("report_background_threshold", 100)))
    builder = {"static": build_static_story, "postural": build_postural_story}.get(kind, build_story)
    story = builder(payload, options, unit, accent, contrast, progress)
    if progress:
        progress(0.9, "Writing PDF\u2026")
    doc.build(story)
    return path
