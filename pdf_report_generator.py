"""
pdf_report_generator.py - PDF reports of saved sessions.

v28: every session kind (Static, Postural, Spot Marching) is printed in the
clinic's template - the "Standing and Balance Analysis Report" layout of
standing_balance_report.py, each test with the sections it has data for.
This module prepares the payload (frames, pressure curves) and keeps the
public API and the print renderers of the CG and pressure charts.

Everything is read from files already saved by the capture pipeline, or
handed over from the Data Retrieval view (current Convex Hull / Lines /
Points / Advanced View settings, zoom ranges, the frame selected in the
Mid-Frame Overview, cached pressure curves). No capture analysis is re-run.
Charts are re-drawn for print (white background, high resolution) from the
same data and the same view settings as on screen - never recomputed with
different formulas.

Safe to call from a worker thread (matplotlib Agg only, no GUI).

Public API
----------
    build_report(payload, options, output_dir, ...)       new GUI
    generate_static_report(static_path, ...)               old signature
    generate_postural_report(postural_path, ...)           old signature
    report_output_directory(session_path, subject, kind, base_dir)
"""

import io
import os
import re
import sys

import numpy as np

try:
    import reportlab  # noqa: F401
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

from core import charts
from core import pressure as P
from core import sessions as S
from core import sway as SW


REPORT_DIR = r"C:\Users\91935\website\research internship\Dept_Data_Analysis\Dept Data\PDF_Reports"

APP_NAME = "Plantar Analysis Framework"
GCM2 = "g/cm\u00b2"
CM2 = "cm\u00b2"


def _assets_dir():
    base = getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base, "assets")


# ============================================================
# OUTPUT LOCATION (unchanged behaviour)
# ============================================================

def _safe_filename(name):
    name = str(name or "Subject").strip()
    name = re.sub(r'[<>:"/\\|?*]+', "_", name)
    name = re.sub(r"\s+", "_", name)
    return name or "Subject"


def report_output_directory(session_path, subject_name, analysis_type, base_dir=REPORT_DIR):
    """<reports>/<Patient>/<Postural Report|Static Report>/ (created). The session
    timestamp goes into the PDF file name, so no timestamp folder is created."""
    subject = _safe_filename(subject_name or "Subject")
    analysis = str(analysis_type or "").lower()
    if "spot" in analysis or "march" in analysis:
        report_type = "Spot Marching Report"
    else:
        report_type = "Postural Report" if "postural" in analysis else "Static Report"
    path = os.path.join(base_dir, subject, report_type)
    os.makedirs(path, exist_ok=True)
    return path


def report_file_name(subject, session_path):
    timestamp = _safe_filename(os.path.basename(os.path.normpath(session_path or "")) or "Session")
    return f"{_safe_filename(subject)}_{timestamp}_report.pdf"


def _writable_path(path):
    """If the PDF is open in a viewer (locked on Windows), write a numbered copy instead."""
    if not os.path.exists(path):
        return path
    try:
        with open(path, "ab"):
            pass
        return path
    except OSError:
        root, ext = os.path.splitext(path)
        for i in range(2, 100):
            candidate = f"{root} ({i}){ext}"
            if not os.path.exists(candidate):
                return candidate
    return path


# ============================================================
# CHARTS FOR PRINT (matplotlib Agg) - used by the template reports
# ============================================================

def _mpl():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    return Figure, FigureCanvasAgg


def _png(fig, dpi=220):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    return buf.getvalue()


def render_cg(dev, state, cpal):
    """Eyes open / eyes closed CG variation, drawn like the app's current view."""
    Figure, Canvas = _mpl()
    advanced = bool(state.get("advanced"))
    convex, lines, points = state.get("convex", True), state.get("lines", True), state.get("points", False)
    limits = state.get("limits") or {}

    if advanced:
        # print layout of Advanced View: one row per eye  [locus | A-P vs time | M-L vs time]
        fig = Figure(figsize=(7.4, 5.9), layout="constrained")
        Canvas(fig)
        fig.set_facecolor("white")
        gs = fig.add_gridspec(2, 3, width_ratios=(1.25, 1.0, 1.0))
        for row, (side, is_open, name) in enumerate((("open", True, "Eyes open"), ("close", False, "Eyes closed"))):
            d = dev.get(side)
            if d is None:
                continue
            main = fig.add_subplot(gs[row, 0])
            ap = fig.add_subplot(gs[row, 1])
            ml = fig.add_subplot(gs[row, 2])
            charts.draw_cg_variation(main, d["x"], d["y"], cpal, convex, lines, points, is_open,
                                     show_title=True, show_legend=False, compact=True,
                                     title=f"{name} \u2013 CG locus")
            charts.draw_advanced_panels(ap, ml, d["x"], d["y"], cpal, is_open)
            lim = limits.get(side)
            if lim:
                main.set_xlim(lim[0])
                main.set_ylim(lim[1])
    else:
        fig = Figure(figsize=(7.4, 3.85), layout="constrained")
        Canvas(fig)
        fig.set_facecolor("white")
        subs = fig.subfigures(1, 2, wspace=0.03)
        for sf, side, is_open in ((subs[0], "open", True), (subs[1], "close", False)):
            d = dev.get(side)
            if d is None:
                continue
            main, _r, _b = charts.build_cg_figure(sf, d, cpal, advanced=False, show_convex=convex,
                                                  show_lines=lines, show_points=points, is_open=is_open,
                                                  compact=True, clear=False, legend=False)
            lim = limits.get(side)
            if lim:
                main.set_xlim(lim[0])
                main.set_ylim(lim[1])
    handles = charts.cg_legend_handles(cpal, convex, lines, points)
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False,
               prop=charts.legend_props(8), handletextpad=0.5, columnspacing=1.6)
    return _png(fig)


def render_pressure(data, state, cpal, unit):
    Figure, Canvas = _mpl()
    ul = P.unit_label(unit)
    fig = Figure(figsize=(7.4, 5.2), layout="constrained")
    Canvas(fig)
    fig.set_facecolor("white")
    axes = fig.subplots(2, 1)
    x = data["x"]
    s = data["series"]
    def series(eye, key):                       # 1.3: N/m² from kPa when an older series has no N/m² curve
        if unit in s[eye][key]:
            return s[eye][key][unit]
        return np.asarray(s[eye][key][P.source_unit(unit)], float) * P.unit_factor(unit)

    for ax, key, title in ((axes[0], "max", "Maximum pressure per frame"), (axes[1], "avg", "Average pressure per frame")):
        oy, cy = series("open", key), series("closed", key)
        charts.draw_pressure_curve(ax, x, oy, cy, cpal, state.get("lines", True), state.get("points", False),
                                   title=title, unit_label=ul)
        xlim, ylim = charts.pressure_default_limits(len(x), oy, cy)
        ax.set_xlim(xlim)
        ylim_state = (state.get("ylim") or {}).get(key) if state.get("unit") == unit else None
        ax.set_ylim(ylim_state or ylim)
    return _png(fig)


# ============================================================
# REPORT CONTENTS (the switches of the Print dialog)
# ============================================================

try:
    from standing_balance_report import OPTIONS as SPOT_OPTIONS, POSTURAL_OPTIONS, STATIC_OPTIONS
except Exception:  # pragma: no cover - reportlab missing
    SPOT_OPTIONS = STATIC_OPTIONS = POSTURAL_OPTIONS = ()


def default_options(kind):
    opts = SPOT_OPTIONS if kind == "spot_marching" else (POSTURAL_OPTIONS if kind == "postural" else STATIC_OPTIONS)
    return {k: default for k, _l, _d, default in opts}


# ============================================================
# BUILD
# ============================================================

def build_report(payload, options=None, output_dir=None, accent=None, contrast=None, unit=None,
                 progress=None, cancel=None):
    """
    Create the PDF for a session payload (from the Data Retrieval view) and
    return its path. Fills in anything missing (frames, pressure curves) from
    the saved files.
    """

    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("reportlab is not installed. Install it with: pip install reportlab")

    def step(fraction, text=""):
        if progress is not None:
            progress(int(fraction * 100), 100, text)

    import standing_balance_report as SBR

    kind = payload.get("kind", "static")
    options = dict(default_options(kind), **(options or {}))
    unit = unit if unit in P.PRESSURE_UNITS else "kPa"
    step(0.05, "Collecting data\u2026")
    subject = payload.get("subject") or (payload.get("info") or {}).get("name") or payload.get("patient") or "Subject"
    payload["subject"] = subject

    if kind == "postural":
        files = payload["files"]
        if not payload.get("frames"):
            mid = max(files.frame_count() - 1, 0) // 2
            payload["frames"] = {(k, eye): files.image_path(label, eye, mid)
                                 for k, label in (("normal", "Frame"), ("cop", "COP"), ("max", "MAX"))
                                 for eye in ("open", "closed")}
            payload.setdefault("frame_index", mid)
        if options.get("pressure", options.get("pressure_variation")) and payload.get("pressure") is None:
            n = files.raw_frame_count()
            if n and files.weight_kg is not None:
                def sub_progress(done, total, *_):
                    step(0.08 + 0.25 * done / max(total, 1), f"Computing pressure curves  {done}/{total}")
                payload["pressure"] = P.series_for_frames(
                    files.raw_frame_paths("open")[:n], files.raw_frame_paths("closed")[:n], files.weight_kg,
                    progress=sub_progress, cancel_event=cancel)

    if cancel is not None and cancel.is_set():
        return None

    base = output_dir or REPORT_DIR
    out_dir = report_output_directory(payload.get("path"), subject, kind, base_dir=base)
    path = _writable_path(os.path.join(out_dir, report_file_name(subject, payload.get("path"))))
    SBR.build_pdf(path, payload, options, unit=unit, accent=accent or "#2563eb", contrast=contrast or "#dc2626",
                  progress=step)
    step(1.0, "Done")
    return path


# ============================================================
# OLD SIGNATURES (legacy Tk GUI / scripts)
# ============================================================

def _static_payload(static_path, subject_name=None):
    files = S.find_static_files(static_path)
    info = S.read_session_info(static_path)
    weight = S.static_weight_kg(files["details"], files["frame"], info)
    subject = subject_name or S.static_subject(files["details"], files["frame"], info)
    return {"kind": "static", "path": static_path, "files": files, "info": info, "subject": subject,
            "weight_kg": weight, "stats": None, "saved": S.read_static_details(files["details"]), "split": None,
            "timestamp": os.path.basename(os.path.normpath(static_path))}


def generate_static_report(static_path, subject_name=None, output_dir=REPORT_DIR, include_heatmap=True,
                           include_max=True, include_cop_cg=True, include_static_info=True, **kwargs):
    payload = _static_payload(static_path, subject_name)
    options = {"demographics": True, "foot_map": bool(include_heatmap or include_max or include_cop_cg
                                                     or include_static_info), "summary": True, "remarks": True}
    # the old signature received an already-built <reports>/<subject>/<type> folder
    base = os.path.dirname(os.path.dirname(os.path.normpath(output_dir))) if output_dir != REPORT_DIR else REPORT_DIR
    return build_report(payload, options, base, unit=_legacy_unit())


def generate_postural_report(postural_path, subject_name=None, output_dir=REPORT_DIR, include_normal_frame=True,
                             include_cop_frame=True, include_max_frame=True, include_static_info=True,
                             include_cg_variation=True, include_pressure_variation=True, pressure_figures=None,
                             cg_figures=None, frame_paths=None, static_stats=None, **kwargs):
    files = S.load_postural_files(postural_path)
    payload = {"kind": "postural", "path": postural_path, "files": files, "info": files.info,
               "subject": subject_name or files.subject, "weight_kg": files.weight_kg,
               "frames": dict(frame_paths or {}), "frame_stats": dict(static_stats or {}),
               "timestamp": os.path.basename(os.path.normpath(postural_path))}
    options = {"demographics": True, "foot_map": bool(include_normal_frame or include_cop_frame or include_max_frame
                                                     or include_static_info),
               "balance": bool(include_cg_variation), "pressure": bool(include_pressure_variation),
               "summary": True, "remarks": True}
    base = os.path.dirname(os.path.dirname(os.path.normpath(output_dir))) if output_dir != REPORT_DIR else REPORT_DIR
    return build_report(payload, options, base, unit=_legacy_unit())


def _legacy_unit():
    try:
        import app_settings
        return app_settings.pressure_unit()
    except Exception:
        return "N/m2"
