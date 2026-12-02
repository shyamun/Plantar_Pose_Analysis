"""
theme_manager.py

Central place for the look of the Plantar Analysis Framework.

Two independent choices, both switchable live from the header:

    1. Background theme  - any ttkbootstrap theme (darkly, flatly, ...).
                            Controls window/panel/text colors.
    2. Accent color      - the color used for card borders, tabs, toggles,
                            sliders, tree selection, and the plotted lines.
                            (This is the "blue" the app used before -
                            ttkbootstrap's "info"/"primary" colors.)

How the accent works: every widget in the app is styled with the
"info" (or default "primary") bootstyle. Instead of re-styling
widgets one by one, a derived theme is registered whose "info" and
"primary" colors are replaced by the chosen accent, and ttkbootstrap
re-renders every existing widget with it.

Matplotlib figures are NOT ttk widgets, so they are themed separately
with style_figure(). Anything that draws a figure can subscribe() a
redraw callback to be told when the theme changes.

Note: this module never touches matplotlib's global rcParams. The
capture modules render the PNGs that get pressure-analysed from
default-styled figures, and those must stay byte-for-byte unaffected
by the UI theme.
"""

from contextlib import contextmanager

import ttkbootstrap as tb

try:
    from ttkbootstrap.style import ThemeDefinition
    from ttkbootstrap.themes.standard import STANDARD_THEMES
    _CUSTOM_THEMES_SUPPORTED = True
except Exception:  # very old / very new ttkbootstrap layouts
    ThemeDefinition = None
    STANDARD_THEMES = {}
    _CUSTOM_THEMES_SUPPORTED = False


# ============================================================
# CHOICES SHOWN IN THE HEADER
# ============================================================

# (theme name, label) - filtered at runtime to what's installed.
BASE_THEMES = [
    ("darkly", "Darkly (dark)"),
    ("superhero", "Superhero (dark)"),
    ("cyborg", "Cyborg (dark)"),
    ("solar", "Solar (dark)"),
    ("vapor", "Vapor (dark)"),
    ("flatly", "Flatly (light)"),
    ("litera", "Litera (light)"),
    ("cosmo", "Cosmo (light)"),
    ("minty", "Minty (light)"),
    ("lumen", "Lumen (light)"),
    ("yeti", "Yeti (light)"),
    ("sandstone", "Sandstone (light)"),
    ("journal", "Journal (light)"),
    ("pulse", "Pulse (light)"),
    ("united", "United (light)"),
    ("simplex", "Simplex (light)"),
]

# accent name -> (accent hex, contrasting hex used for a 2nd data series)
ACCENTS = {
    "Blue":   ("#3498db", "#e74c3c"),
    "Cyan":   ("#17c1e8", "#f5365c"),
    "Teal":   ("#20c997", "#e83e8c"),
    "Green":  ("#2ecc71", "#e74c3c"),
    "Purple": ("#9b59b6", "#f39c12"),
    "Pink":   ("#e83e8c", "#20c997"),
    "Orange": ("#fd7e14", "#3498db"),
    "Amber":  ("#f1c40f", "#9b59b6"),
    "Red":    ("#e74c3c", "#3498db"),
}

DEFAULT_THEME = "darkly"
DEFAULT_ACCENT = "Blue"


# ============================================================
# STATE
# ============================================================

_state = {
    "base": DEFAULT_THEME,
    "accent": DEFAULT_ACCENT,
    # True -> graphs use matplotlib's plain white look,
    # False -> graphs follow the app theme colors
    "plots_white": True,
}

# [(callback, owner_widget_or_None), ...]
_listeners = []


def available_base_themes():
    """[(name, label)] for the themes actually installed."""

    try:
        installed = set(tb.Style().theme_names())
    except Exception:
        installed = set(STANDARD_THEMES)

    installed |= set(STANDARD_THEMES)

    return [(n, l) for n, l in BASE_THEMES if n in installed]


def current_base():
    return _state["base"]


def current_accent():
    return _state["accent"]


def accent_hex(name=None):
    return ACCENTS.get(name or _state["accent"], ACCENTS[DEFAULT_ACCENT])[0]


def custom_themes_supported():
    return _CUSTOM_THEMES_SUPPORTED


def plots_white():
    return _state["plots_white"]


def set_plots_white(white, notify=True):
    """Switch every graph between plain white and app-themed colors."""

    white = bool(white)

    if white == _state["plots_white"]:
        return

    _state["plots_white"] = white

    if notify:
        _notify()


# ============================================================
# APPLY
# ============================================================

def apply(base=None, accent=None):
    """
    Switch the whole app to `base` theme with `accent` color.
    Safe to call repeatedly; derived themes are registered once.
    Notifies subscribers afterwards so figures can redraw.
    """

    base = base or _state["base"]
    accent = accent or _state["accent"]

    if accent not in ACCENTS:
        accent = DEFAULT_ACCENT

    style = tb.Style()

    if base not in style.theme_names() and base not in STANDARD_THEMES:
        base = DEFAULT_THEME

    theme_to_use = base

    if _CUSTOM_THEMES_SUPPORTED and base in STANDARD_THEMES:

        definition = STANDARD_THEMES[base]
        colors = dict(definition["colors"])
        accent_color = ACCENTS[accent][0]
        colors["info"] = accent_color
        colors["primary"] = accent_color

        theme_to_use = f"{base}__{accent.lower()}"

        if theme_to_use not in style.theme_names():
            try:
                style.register_theme(
                    ThemeDefinition(
                        theme_to_use,
                        colors,
                        definition.get("type", "light")
                    )
                )
            except Exception:
                theme_to_use = base

    try:
        style.theme_use(theme_to_use)
    except Exception:
        style.theme_use(base)

    _state["base"] = base
    _state["accent"] = accent

    _notify()


# ============================================================
# CHANGE NOTIFICATIONS
# ============================================================

def subscribe(callback, owner=None):
    """
    Call `callback()` after every theme change. If `owner` (a Tk
    widget) is given, the callback is dropped automatically once that
    widget has been destroyed - so tabs that get rebuilt don't pile up
    stale listeners.
    """

    _listeners.append((callback, owner))


def _notify():

    alive = []

    for callback, owner in list(_listeners):

        if owner is not None:
            try:
                if not owner.winfo_exists():
                    continue
            except Exception:
                continue

        try:
            callback()
            alive.append((callback, owner))
        except Exception:
            # Owner-less callbacks that start failing are dropped too.
            if owner is not None:
                alive.append((callback, owner))

    _listeners[:] = alive


# ============================================================
# PALETTE FOR MATPLOTLIB
# ============================================================

def palette():
    """Colors for drawing figures in the current theme."""

    try:
        c = tb.Style().colors
        bg = c.bg
        fg = c.fg
        plot_bg = c.inputbg
        muted = c.secondary
        is_dark = _is_dark(bg)
    except Exception:
        bg, fg, plot_bg, muted, is_dark = "#ffffff", "#000000", "#ffffff", "#888888", False

    accent, contrast = ACCENTS.get(_state["accent"], ACCENTS[DEFAULT_ACCENT])

    if _state["plots_white"]:
        bg, fg, plot_bg, muted, is_dark = "#ffffff", "#222222", "#ffffff", "#888888", False

    return {
        "bg": bg,
        "fg": fg,
        "plot_bg": plot_bg,
        "muted": muted,
        "grid": fg,
        "accent": accent,
        "contrast": contrast,
        "is_dark": is_dark,
    }


def _is_dark(hex_color):
    try:
        h = hex_color.lstrip("#")
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (0.299 * r + 0.587 * g + 0.114 * b) < 128
    except Exception:
        return False


# ============================================================
# FIGURE STYLING
# ============================================================

def style_axes(ax, pal=None):
    """Theme one matplotlib Axes (background, spines, ticks, labels, legend)."""

    p = pal or palette()

    ax.set_facecolor(p["plot_bg"])

    for spine in ax.spines.values():
        spine.set_color(p["muted"])

    ax.tick_params(colors=p["fg"], which="both")
    ax.xaxis.label.set_color(p["fg"])
    ax.yaxis.label.set_color(p["fg"])
    ax.title.set_color(p["fg"])

    legend = ax.get_legend()

    if legend is not None:
        legend.get_frame().set_facecolor(p["plot_bg"])
        legend.get_frame().set_edgecolor(p["muted"])
        for text in legend.get_texts():
            text.set_color(p["fg"])


def style_figure(fig, canvas=None, pal=None):
    """
    Theme a whole figure (every Axes, including colorbars) and, if a
    FigureCanvasTkAgg is passed, the Tk widget behind it too.
    Only colors are changed - never data or layout.
    """

    p = pal or palette()

    fig.set_facecolor(p["bg"])

    for ax in fig.axes:
        style_axes(ax, p)

    if canvas is not None:
        try:
            canvas.get_tk_widget().configure(
                background=p["bg"],
                highlightthickness=0
            )
        except Exception:
            pass


_PLAIN = {
    "bg": "white",
    "fg": "black",
    "plot_bg": "white",
    "muted": "black",
}


@contextmanager
def plain_figure(fig):
    """
    Temporarily give a themed figure matplotlib's default white look -
    use around fig.savefig(...) so files written to disk look the same
    no matter which UI theme is active.
    """

    style_figure(fig, pal=_PLAIN)

    try:
        yield fig
    finally:
        style_figure(fig)
