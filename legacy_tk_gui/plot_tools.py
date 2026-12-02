"""
plot_tools.py

Interaction helpers shared by the interactive graphs in the Data
Retrieval tab (CG Variation and Pressure):

    auto_tight_layout(fig)     - labels never get clipped on resize
    attach_zoom_pan(...)       - mouse-wheel zoom centered on the cursor and
                                 left-click drag to pan, optionally mirrored
                                 onto a second "linked" plot (Lock Zoom)
    build_view_controls(...)   - the right-hand toolbar: Reset, White plots,
                                 Lock Zoom and Zoom step

Axes are passed as zero-argument getters (lambda: ax) because some tabs
rebuild their Axes objects on every redraw.
"""

import tkinter as tk

import ttkbootstrap as tb

import app_settings
import theme_manager


# ============================================================
# LAYOUT
# ============================================================

def auto_tight_layout(figure):
    """Re-apply tight layout on every draw, so axis labels are never
    clipped when the plot area is resized."""

    try:
        figure.set_layout_engine("tight")
    except AttributeError:
        figure.set_tight_layout(True)


def embed_figure(figure, master):
    """
    Create a FigureCanvasTkAgg for `figure` inside `master`, packed to fill
    it, with auto tight layout. Returns the canvas.

    Also fixes a Tk/matplotlib quirk: with Windows display scaling (125%,
    150%...) matplotlib enlarges the figure's DPI when the widget is first
    shown, but Tk sends no new resize event - so the figure ends up bigger
    than its widget and the axis labels get cropped. Re-syncing the figure
    size to the widget after it's mapped fixes that.
    """

    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

    auto_tight_layout(figure)

    canvas = FigureCanvasTkAgg(figure, master=master)
    widget = canvas.get_tk_widget()
    widget.pack(fill="both", expand=True)

    fit_figure_to_widget(canvas)

    return canvas


class _SizeEvent:
    def __init__(self, width, height):
        self.width = width
        self.height = height


def fit_figure_to_widget(canvas):
    """Keep canvas.figure exactly the size of its Tk widget (see embed_figure)."""

    widget = canvas.get_tk_widget()
    figure = canvas.figure

    def sync(event=None):
        try:
            w, h = widget.winfo_width(), widget.winfo_height()
        except tk.TclError:
            return

        if w <= 1 or h <= 1:
            return

        dpi = figure.dpi
        have = figure.get_size_inches()

        if abs(have[0] * dpi - w) > 1 or abs(have[1] * dpi - h) > 1:
            # go through matplotlib's own resize so its image buffer is
            # resized too...
            canvas.resize(_SizeEvent(w, h))

            # ...then fix two details it leaves behind: w / dpi can come
            # back as e.g. 449.9999 px (renderer truncates to 449 rows),
            # and a shrunk Tk photo keeps the old frame's pixels - which
            # showed up as a cut-off "ghost" axis label under the plot.
            figure.set_size_inches((w + 0.01) / dpi, (h + 0.01) / dpi, forward=False)

            try:
                canvas._tkphoto.blank()
            except Exception:
                pass

            canvas.draw_idle()

    def later(event=None):
        try:
            widget.after(60, sync)
        except tk.TclError:
            pass

    widget.bind("<Map>", later, add="+")
    widget.bind("<Configure>", later, add="+")
    later()


def _clamp(limits, max_limit):
    return [max(min(v, max_limit), -max_limit) for v in limits]


def _fit_within(limits, bounds):
    """
    Keep a view range inside `bounds`: never wider than the bounds (that is
    the zoom-out limit) and shifted back inside if panned past an edge.
    Preserves orientation, so inverted axes stay inverted.
    """

    a, b = limits
    inverted = a > b
    lo, hi = min(a, b), max(a, b)
    b_lo, b_hi = min(bounds), max(bounds)

    span = hi - lo

    if span >= b_hi - b_lo:
        lo, hi = b_lo, b_hi
    elif lo < b_lo:
        lo, hi = b_lo, b_lo + span
    elif hi > b_hi:
        lo, hi = b_hi - span, b_hi

    return (hi, lo) if inverted else (lo, hi)


def _mirror(lock_var, get_linked_ax, linked_canvas, xlim, ylim, lock_axes="xy"):
    if lock_var is None or not lock_var.get() or get_linked_ax is None:
        return

    linked_ax = get_linked_ax()

    if linked_ax is None or linked_canvas is None:
        return

    if "x" in lock_axes:
        linked_ax.set_xlim(xlim)
    if "y" in lock_axes:
        linked_ax.set_ylim(ylim)
    linked_canvas.draw_idle()


# ============================================================
# ZOOM + PAN
# ============================================================

def attach_zoom_pan(
    canvas,
    get_ax,
    zoom_factor_var,
    max_limit=float("inf"),
    lock_var=None,
    get_linked_ax=None,
    linked_canvas=None,
    lock_axes="xy",
    axes="xy",
    get_bounds=None,
):
    """
    Wire scroll-to-zoom (centered on the mouse) and left-drag panning onto
    `canvas`, acting on the Axes returned by get_ax(). Views are clamped
    to +/- max_limit in data units. When lock_var is on, every change is
    copied to get_linked_ax() on linked_canvas as well - both axes, or
    only "x" when the two plots have different y scales.

    axes        - which axis zoom/pan may change: "xy", "x" or "y". The other
                  axis stays exactly as it is (e.g. a time axis).
    get_bounds  - optional function returning {"x": (lo, hi), "y": (lo, hi)}
                  (either key optional): the view can never be zoomed out
                  or panned beyond these ranges.
    """

    pan = {"dragging": False}

    def _restrict(ax, new_xlim, new_ylim):
        # locked axis keeps its current limits; then apply bounds
        if "x" not in axes:
            new_xlim = ax.get_xlim()
        if "y" not in axes:
            new_ylim = ax.get_ylim()

        bounds = get_bounds() if get_bounds is not None else None

        if bounds:
            if bounds.get("x") is not None and "x" in axes:
                new_xlim = _fit_within(new_xlim, bounds["x"])
            if bounds.get("y") is not None and "y" in axes:
                new_ylim = _fit_within(new_ylim, bounds["y"])

        return list(new_xlim), list(new_ylim)

    def on_scroll(event):

        ax = get_ax()

        if ax is None or event.inaxes != ax or event.xdata is None or event.ydata is None:
            return

        try:
            factor = float(zoom_factor_var.get())
        except (tk.TclError, ValueError):
            factor = 1.2

        if factor <= 1.0:
            factor = 1.2

        if event.button == "up":
            scale = 1.0 / factor
        elif event.button == "down":
            scale = factor
        else:
            return

        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()

        if x1 == x0 or y1 == y0:
            return

        # keep the point under the cursor fixed while the view scales
        relx = (x1 - event.xdata) / (x1 - x0)
        rely = (y1 - event.ydata) / (y1 - y0)

        new_w = (x1 - x0) * scale
        new_h = (y1 - y0) * scale

        new_xlim = _clamp([event.xdata - new_w * (1 - relx), event.xdata + new_w * relx], max_limit)
        new_ylim = _clamp([event.ydata - new_h * (1 - rely), event.ydata + new_h * rely], max_limit)

        new_xlim, new_ylim = _restrict(ax, new_xlim, new_ylim)

        ax.set_xlim(new_xlim)
        ax.set_ylim(new_ylim)
        canvas.draw_idle()

        _mirror(lock_var, get_linked_ax, linked_canvas, new_xlim, new_ylim, lock_axes)

    def on_press(event):

        ax = get_ax()

        if ax is None or event.inaxes != ax or event.button != 1:
            return

        pan.update(
            dragging=True,
            start_pixel=(event.x, event.y),
            start_xlim=ax.get_xlim(),
            start_ylim=ax.get_ylim(),
            # frozen at press time so drag distance stays consistent
            inv=ax.transData.inverted(),
        )

    def on_motion(event):

        ax = get_ax()

        if ax is None or not pan["dragging"]:
            return

        sx, sy = pan["inv"].transform(pan["start_pixel"])
        cx, cy = pan["inv"].transform((event.x, event.y))

        dx, dy = cx - sx, cy - sy

        new_xlim = _clamp([pan["start_xlim"][0] - dx, pan["start_xlim"][1] - dx], max_limit)
        new_ylim = _clamp([pan["start_ylim"][0] - dy, pan["start_ylim"][1] - dy], max_limit)

        new_xlim, new_ylim = _restrict(ax, new_xlim, new_ylim)

        ax.set_xlim(new_xlim)
        ax.set_ylim(new_ylim)
        canvas.draw_idle()

        _mirror(lock_var, get_linked_ax, linked_canvas, new_xlim, new_ylim, lock_axes)

    def on_release(event):
        pan["dragging"] = False

    canvas.mpl_connect("scroll_event", on_scroll)
    canvas.mpl_connect("button_press_event", on_press)
    canvas.mpl_connect("motion_notify_event", on_motion)
    canvas.mpl_connect("button_release_event", on_release)


# ============================================================
# TOOLBAR
# ============================================================

def make_toolbar(parent, row=0):
    """
    A control row for a graph tab: returns (toolbar, left, right).
    Put plot toggles in `left`, view controls in `right`. When the tab is
    too narrow for both on one line, `right` wraps onto a second line
    instead of having its buttons squeezed out of sight.
    """

    toolbar = tb.Frame(parent)
    toolbar.grid(row=row, column=0, sticky="ew", padx=5, pady=(5, 10))
    toolbar.columnconfigure(0, weight=1)

    left = tb.Frame(toolbar)
    left.grid(row=0, column=0, sticky="w")

    right = tb.Frame(toolbar)
    right.grid(row=0, column=1, sticky="e")

    state = {"wrapped": False}

    def relayout(event=None):
        needed = left.winfo_reqwidth() + right.winfo_reqwidth() + 24
        wrap = toolbar.winfo_width() < needed

        if wrap == state["wrapped"]:
            return

        state["wrapped"] = wrap

        if wrap:
            right.grid_configure(row=1, column=0, sticky="w", pady=(8, 0))
        else:
            right.grid_configure(row=0, column=1, sticky="e", pady=0)

    toolbar.bind("<Configure>", relayout, add="+")

    return toolbar, left, right


def build_view_controls(right, on_reset, owner, show_lock=True):
    """
    Fills `right` (from make_toolbar) with:

        [Reset to Center]  (o) White plots  (o) Lock Zoom  Zoom step: [1.2]

    "White plots" is app-wide: ON gives graphs the plain white look,
    OFF makes them follow the app theme. The choice is saved.

    show_lock=False leaves out Lock Zoom (for tabs where it has nothing
    to link); lock_zoom_var is still returned and simply stays off.

    Returns (zoom_factor_var, lock_zoom_var).
    """

    zoom_factor_var = tk.DoubleVar(value=1.2)
    lock_zoom_var = tk.BooleanVar(value=False)
    white_var = tk.BooleanVar(value=theme_manager.plots_white())

    tb.Button(
        right, text="Reset to Center", bootstyle="secondary", command=on_reset
    ).pack(side="left", padx=(0, 16))

    tb.Checkbutton(
        right, text="White plots", variable=white_var, bootstyle="info-round-toggle"
    ).pack(side="left", padx=(0, 16))

    if show_lock:
        tb.Checkbutton(
            right, text="Lock Zoom", variable=lock_zoom_var, bootstyle="info-round-toggle"
        ).pack(side="left", padx=(0, 16))

    tb.Label(right, text="Zoom step:").pack(side="left", padx=(0, 6))

    tb.Spinbox(
        right, from_=1.05, to=2.0, increment=0.05,
        textvariable=zoom_factor_var, width=5, bootstyle="info"
    ).pack(side="left")

    def on_white_toggled(*_args):
        white = bool(white_var.get())
        if white != theme_manager.plots_white():
            app_settings.update(plots_white=white)
            theme_manager.set_plots_white(white)   # redraws every graph

    white_var.trace_add("write", on_white_toggled)

    def sync_from_global():
        # keep this tab's switch in step when another tab / Settings flips it
        if bool(white_var.get()) != theme_manager.plots_white():
            white_var.set(theme_manager.plots_white())

    theme_manager.subscribe(sync_from_global, owner=owner)

    return zoom_factor_var, lock_zoom_var
