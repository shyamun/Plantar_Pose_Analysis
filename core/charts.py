"""
core/charts.py

Drawing functions shared by the on-screen plots (Qt) and the PDF report
(Agg, worker thread). Only matplotlib/numpy/scipy - no GUI imports.

Every function takes a palette dict:
    bg, plot_bg, fg, muted, grid, spine, accent, contrast, center

Styling is applied per artist; matplotlib's global rcParams are never
modified (the capture modules' saved PNGs must stay unaffected).

The data shown is exactly what the old Data Retrieval tab drew:
    CG variation  - Deviation_x_mm / Deviation_y_mm, first/last 2 samples
                    trimmed, symmetric limits (1.15 x largest deviation),
                    image-style inverted Y axis, equal aspect
    Advanced View - A-P (Y) vs time and M-L (X) vs time panels
    Pressure      - max / average pressure per frame, eyes open vs closed
"""

import os

import numpy as np

from core.sessions import trim_deviation

FONT = {"family": None}

PRINT_PALETTE = {
    "bg": "#ffffff", "plot_bg": "#ffffff", "fg": "#1f2937", "muted": "#6b7280",
    "grid": "#e5e7eb", "spine": "#9ca3af", "accent": "#2563eb", "contrast": "#dc2626",
    "center": "#111827",
}


def register_fonts(font_dir):
    """Make the bundled Inter font available to matplotlib (does not change defaults)."""

    try:
        from matplotlib import font_manager
    except ImportError:
        return None
    found = False
    if font_dir and os.path.isdir(font_dir):
        for name in os.listdir(font_dir):
            if name.lower().startswith("inter") and name.lower().endswith(".ttf"):
                try:
                    font_manager.fontManager.addfont(os.path.join(font_dir, name))
                    found = True
                except Exception:
                    pass
    FONT["family"] = "Inter" if found else None
    return FONT["family"]


def _fk(size=None, weight=None, color=None):
    """Font kwargs for text artists."""
    kw = {}
    if FONT["family"]:
        kw["fontfamily"] = FONT["family"]
    if size is not None:
        kw["fontsize"] = size
    if weight is not None:
        kw["fontweight"] = weight
    if color is not None:
        kw["color"] = color
    return kw


def legend_props(size=8):
    props = {"size": size}
    if FONT["family"]:
        props["family"] = FONT["family"]
    return props


def style_axes(ax, pal, grid=True, grid_axis="both", title=None, xlabel=None, ylabel=None,
               title_size=10.5, label_size=9, tick_size=8.5, title_loc="left"):
    ax.set_facecolor(pal["plot_bg"])
    for side, spine in ax.spines.items():
        if side in ("top", "right"):
            spine.set_visible(False)
        else:
            spine.set_visible(True)
            spine.set_color(pal["spine"])
            spine.set_linewidth(0.8)
    tick_kw = {"colors": pal["muted"], "labelsize": tick_size, "length": 3, "width": 0.8}
    ax.tick_params(which="both", **tick_kw)
    if FONT["family"]:
        try:
            ax.tick_params(labelfontfamily=FONT["family"])
        except (TypeError, ValueError, AttributeError):
            pass
    ax.tick_params(axis="both", labelcolor=pal["muted"])
    if grid:
        ax.grid(True, axis=grid_axis, color=pal["grid"], linewidth=0.8, linestyle="-", alpha=1.0)
        ax.set_axisbelow(True)
    else:
        ax.grid(False)
    if title is not None:
        ax.set_title(title, loc=title_loc, pad=8, **_fk(title_size, "semibold", pal["fg"]))
    if xlabel is not None:
        ax.set_xlabel(xlabel, labelpad=4, **_fk(label_size, None, pal["muted"]))
    if ylabel is not None:
        ax.set_ylabel(ylabel, labelpad=4, **_fk(label_size, None, pal["muted"]))


def style_legend(ax, pal, loc="upper right", size=8, ncol=1):
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    leg = ax.legend(loc=loc, prop=legend_props(size), ncol=ncol, frameon=True, fancybox=True,
                    borderpad=0.6, handletextpad=0.6, borderaxespad=0.6, markerscale=1.1)
    frame = leg.get_frame()
    frame.set_facecolor(pal["plot_bg"])
    frame.set_edgecolor(pal["grid"])
    frame.set_alpha(0.92)
    frame.set_linewidth(0.8)
    for text in leg.get_texts():
        text.set_color(pal["fg"])
    return leg


def message(ax, pal, text):
    ax.clear()
    ax.set_facecolor(pal["plot_bg"])
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes,
            **_fk(10, None, pal["muted"]))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


# ============================================================
# CG VARIATION
# ============================================================

def cg_limit(dev_x, dev_y):
    """Default symmetric view limit (1.15 x largest |deviation|), as before."""
    tx, ty = trim_deviation(dev_x, dev_y)
    if len(tx) == 0:
        return 10.0
    max_dev = max(float(np.max(np.abs(tx))), float(np.max(np.abs(ty))))
    if max_dev == 0:
        max_dev = 10.0
    return max_dev * 1.15


def cg_fit_limits(devs, margin=0.15, min_half=5.0, max_half=150.0):
    """Default CG Variation view: fitted to the data.

    Each eye is centred on its own CG cloud (the convex hull fills the plot) and both eyes get the
    SAME scale - half-width = the largest half-extent of either eye's cloud + margin - so the two
    sway areas can still be compared by eye. y is inverted (image y grows downward).
    Returns {side: ((x0, x1), (y_top, y_bottom))} for the sides that have data.
    """
    boxes = {}
    for side, d in (devs or {}).items():
        if not d:
            continue
        tx, ty = trim_deviation(d["x"], d["y"])
        tx, ty = np.asarray(tx, float), np.asarray(ty, float)
        ok = np.isfinite(tx) & np.isfinite(ty)
        if not ok.any():
            continue
        tx, ty = tx[ok], ty[ok]
        boxes[side] = (float(tx.min()), float(tx.max()), float(ty.min()), float(ty.max()))
    if not boxes:
        return {}
    half = max(max(x1 - x0, y1 - y0) / 2.0 for x0, x1, y0, y1 in boxes.values()) * (1.0 + margin)
    half = min(max(half, min_half), max_half)
    out = {}
    for side, (x0, x1, y0, y1) in boxes.items():
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        out[side] = ((cx - half, cx + half), (cy + half, cy - half))
    return out


def draw_cg_variation(ax, dev_x, dev_y, pal, show_convex=True, show_lines=True, show_points=False,
                      is_open=True, show_title=True, show_legend=True, color=None, title=None,
                      compact=False):
    ax.clear()

    if dev_x is None or len(dev_x) == 0:
        message(ax, pal, "No data available.")
        return
    tx, ty = trim_deviation(dev_x, dev_y)
    if len(tx) == 0:
        message(ax, pal, "Not enough data points.")
        return

    trace = color or (pal["accent"] if is_open else pal["contrast"])

    if show_convex:
        pts = np.column_stack((tx, ty))
        if len(pts) >= 3:
            try:
                from scipy.spatial import ConvexHull
                from matplotlib.patches import Polygon
                hull = ConvexHull(pts)
                ax.add_patch(Polygon(pts[hull.vertices], closed=True, facecolor=trace, edgecolor="none",
                                     alpha=0.13, zorder=1, label="Sway area (convex hull)"))
                ax.add_patch(Polygon(pts[hull.vertices], closed=True, facecolor="none", edgecolor=trace,
                                     alpha=0.75, linewidth=1.2, zorder=2))
            except Exception:
                pass

    if show_lines:
        ax.plot(tx, ty, color=trace, linewidth=1.1, alpha=0.8, zorder=3, label="CG deviation path",
                solid_joinstyle="round")

    if show_points:
        ax.scatter(tx, ty, s=15 if not compact else 11, color=trace, edgecolors=pal["plot_bg"],
                   linewidths=0.5, alpha=0.95, zorder=4, label="CG deviation")

    ax.scatter([0], [0], color=pal["center"], marker="x", s=90, linewidths=1.8, zorder=5, label="Frame center")

    limit = 150.0
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.invert_yaxis()   # image y-axis grows downward

    ax.axhline(0, color=pal["spine"], linewidth=0.8, zorder=0.5)
    ax.axvline(0, color=pal["spine"], linewidth=0.8, zorder=0.5)

    default_title = "Open Eyes CG Deviation Locus" if is_open else "Closed Eyes CG Deviation Locus"
    style_axes(ax, pal, title=(title or default_title) if show_title else None,
               xlabel="Deviation X (mm)", ylabel="Deviation Y (mm)")
    ax.set_aspect("equal", adjustable="box")
    if show_legend:
        style_legend(ax, pal, loc="upper right", size=7.5 if compact else 8)


def draw_advanced_panels(right_ax, bottom_ax, dev_x, dev_y, pal, is_open=True, color=None):
    """A-P (Y) vs time and M-L (X) vs time; time = sample index of the trimmed data."""

    tx, ty = trim_deviation(dev_x, dev_y)
    idx = np.arange(len(tx))
    trace = color or (pal["accent"] if is_open else pal["contrast"])

    right_ax.clear()
    if len(ty) > 0:
        right_ax.plot(idx, ty, color=trace, linewidth=1.2)
        right_ax.fill_between(idx, ty, 0, color=trace, alpha=0.10, linewidth=0)
        right_ax.invert_yaxis()   # same sense as the main plot's inverted y
    else:
        right_ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=right_ax.transAxes,
                      **_fk(8, None, pal["muted"]))
    right_ax.axhline(0, color=pal["spine"], linewidth=0.8)
    style_axes(right_ax, pal, title="A-P vs Time", xlabel="Time (samples)", ylabel="Antero-Posterior (mm)",
               title_size=9, label_size=8, tick_size=7.5)

    bottom_ax.clear()
    if len(tx) > 0:
        bottom_ax.plot(tx, idx, color=trace, linewidth=1.2)
        bottom_ax.fill_betweenx(idx, tx, 0, color=trace, alpha=0.10, linewidth=0)
        bottom_ax.invert_yaxis()
    else:
        bottom_ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=bottom_ax.transAxes,
                       **_fk(8, None, pal["muted"]))
    bottom_ax.axvline(0, color=pal["spine"], linewidth=0.8)
    style_axes(bottom_ax, pal, title="M-L vs Time", xlabel="Medio-Lateral (mm)", ylabel="Time (samples)",
               title_size=9, label_size=8, tick_size=7.5)


def build_cg_figure(fig, dev, pal, advanced=False, show_convex=True, show_lines=True, show_points=False,
                    is_open=True, compact=False, clear=True, title=None, legend=True):
    """Draw one eye's CG variation (plain or Advanced View) into a Figure or SubFigure.
    Returns (main Axes, A-P Axes or None, M-L Axes or None)."""

    if clear:
        fig.clf()
    fig.set_facecolor(pal["bg"])
    if advanced:
        # no fixed wspace/hspace here: the canvas' tight_layout sizes the gaps from the
        # actual titles/labels (a gridspec with its own spacing is skipped by tight_layout)
        gs = fig.add_gridspec(2, 2, width_ratios=(2.0, 1.0), height_ratios=(1.0, 1.0))
        main = fig.add_subplot(gs[:, 0])
        right = fig.add_subplot(gs[0, 1])
        bottom = fig.add_subplot(gs[1, 1])
        draw_cg_variation(main, dev["x"], dev["y"], pal, show_convex, show_lines, show_points, is_open,
                          show_title=False, show_legend=False, compact=compact)
        draw_advanced_panels(right, bottom, dev["x"], dev["y"], pal, is_open)
        return main, right, bottom
    main = fig.add_subplot(111)
    draw_cg_variation(main, dev["x"], dev["y"], pal, show_convex, show_lines, show_points, is_open,
                      show_title=True, show_legend=legend, compact=compact, title=title)
    return main, None, None


def cg_legend_handles(pal, show_convex=True, show_lines=True, show_points=False):
    """Proxy handles for one shared legend under an eyes-open / eyes-closed pair."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = []
    if show_points or not show_lines:
        handles.append(Line2D([], [], marker="o", linestyle="", markersize=5.5, color=pal["accent"], label="Eyes open CG"))
        handles.append(Line2D([], [], marker="o", linestyle="", markersize=5.5, color=pal["contrast"], label="Eyes closed CG"))
    if show_lines:
        handles.append(Line2D([], [], color=pal["muted"], linewidth=1.2, label="CG path"))
    if show_convex:
        handles.append(Patch(facecolor=pal["grid"], edgecolor=pal["spine"], label="Convex hull (sway area)"))
    handles.append(Line2D([], [], marker="x", linestyle="", markersize=7, markeredgewidth=1.8,
                          color=pal["center"], label="Frame centre"))
    return handles


# ============================================================
# PRESSURE CURVES
# ============================================================

def pressure_default_limits(n, open_y, closed_y):
    """x: 0 .. number of images, y: 0 .. 1.5 x largest value (as before)."""
    x_hi = max(n, 1)
    both = np.concatenate([np.asarray(open_y, float), np.asarray(closed_y, float)])
    y_max = np.nanmax(both) if both.size and np.any(np.isfinite(both)) else 0.0
    if not np.isfinite(y_max) or y_max <= 0:
        y_max = 1.0
    return (0, x_hi), (0, 1.5 * y_max)


def draw_pressure_curve(ax, x, open_y, closed_y, pal, show_lines=True, show_points=False,
                        title=None, unit_label="kPa", fill=True):
    ax.clear()
    if x is None or len(x) == 0:
        message(ax, pal, "No data available.")
        return

    open_c, closed_c = pal["accent"], pal["contrast"]
    line_label = show_lines
    point_label = show_points and not show_lines

    if show_lines:
        if fill:
            ax.fill_between(x, np.nan_to_num(open_y), 0, color=open_c, alpha=0.07, linewidth=0)
            ax.fill_between(x, np.nan_to_num(closed_y), 0, color=closed_c, alpha=0.07, linewidth=0)
        ax.plot(x, open_y, color=open_c, linewidth=1.5, label="Eyes Open" if line_label else None)
        ax.plot(x, closed_y, color=closed_c, linewidth=1.5, label="Eyes Closed" if line_label else None)
    if show_points:
        ax.scatter(x, open_y, s=13, color=open_c, edgecolors=pal["plot_bg"], linewidths=0.4,
                   label="Eyes Open" if point_label else None, zorder=3)
        ax.scatter(x, closed_y, s=13, color=closed_c, edgecolors=pal["plot_bg"], linewidths=0.4,
                   label="Eyes Closed" if point_label else None, zorder=3)

    style_axes(ax, pal, title=title, xlabel="Frame index", ylabel=f"Pressure ({unit_label})", grid_axis="y")
    if show_lines or show_points:
        style_legend(ax, pal, loc="upper right", size=8, ncol=2)
