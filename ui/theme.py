"""
ui/theme.py

The look of the app in one place: colour themes, accent colours, the Qt
stylesheet, fonts, and the colours matplotlib figures use.

    manager = theme.manager()          # singleton (after QApplication exists)
    manager.apply(theme_key, accent, plots_white)
    manager.changed.connect(...)       # emitted after every change
    manager.plot_palette()             # colours for figures
    manager.t                          # current Theme (colour tokens)

Like the old theme_manager.py this never touches matplotlib's global
rcParams - the capture modules render the PNGs that get pressure-analysed
from default-styled figures, and those must stay byte-for-byte unaffected
by the UI theme.
"""

import os
import tempfile
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication


# ============================================================
# THEMES
# ============================================================

@dataclass(frozen=True)
class Theme:
    key: str
    name: str
    dark: bool
    bg: str          # window background
    sidebar: str     # sidebar / status bar
    card: str        # cards
    card2: str       # controls on cards (buttons, chips)
    hover: str
    pressed: str
    border: str
    border2: str     # stronger border (hover)
    input: str
    text: str
    text2: str       # secondary text
    muted: str       # captions, placeholders
    track: str       # slider / progress track
    scroll: str      # scrollbar handle


THEMES = {
    "midnight": Theme(
        "midnight", "Midnight", True,
        bg="#0d1320", sidebar="#0a0f19", card="#141c2d", card2="#1a2438", hover="#202b42",
        pressed="#263351", border="#222d43", border2="#33415f", input="#0f1626",
        text="#e7ecf5", text2="#a3aec4", muted="#6f7c95", track="#26314a", scroll="#2c3854",
    ),
    "graphite": Theme(
        "graphite", "Graphite", True,
        bg="#121314", sidebar="#0d0e0f", card="#1a1b1d", card2="#222326", hover="#2a2c30",
        pressed="#323439", border="#2a2b2f", border2="#3b3d43", input="#151618",
        text="#eeeff1", text2="#a9acb3", muted="#767a83", track="#2e3035", scroll="#3a3c42",
    ),
    "aurora": Theme(
        "aurora", "Aurora", True,
        bg="#110f1a", sidebar="#0c0b13", card="#191626", card2="#211d31", hover="#29243d",
        pressed="#322c49", border="#2a2540", border2="#3c3559", input="#141220",
        text="#ece9f6", text2="#aca6c4", muted="#7a7394", track="#2c2742", scroll="#3a3354",
    ),
    "daylight": Theme(
        "daylight", "Daylight", False,
        bg="#f2f4f8", sidebar="#e9edf4", card="#ffffff", card2="#f4f6fa", hover="#eaeef5",
        pressed="#dfe5ee", border="#dfe4ec", border2="#c9d1dd", input="#ffffff",
        text="#101828", text2="#475467", muted="#8a94a6", track="#e2e7ef", scroll="#c7cfdb",
    ),
    "paper": Theme(
        "paper", "Paper", False,
        bg="#f5f2ec", sidebar="#ede8df", card="#fffdf9", card2="#f7f3ec", hover="#efe9df",
        pressed="#e6ded1", border="#e6dfd3", border2="#d3c9b8", input="#fffdf9",
        text="#1f1a14", text2="#5c5347", muted="#958b7c", track="#e8e1d5", scroll="#d2c8b8",
    ),
}

DEFAULT_THEME = "midnight"

# old ttkbootstrap theme names (settings.json from the previous GUI)
LEGACY_THEMES = {
    "darkly": "midnight", "superhero": "midnight", "cyborg": "graphite", "solar": "graphite",
    "vapor": "aurora", "flatly": "daylight", "litera": "daylight", "cosmo": "daylight",
    "lumen": "daylight", "yeti": "daylight", "simplex": "daylight", "united": "daylight",
    "pulse": "daylight", "minty": "paper", "sandstone": "paper", "journal": "paper",
}

# accent name -> (accent, contrasting colour for a 2nd data series) - same names as before
ACCENTS = {
    "Blue":   ("#3b82f6", "#ef4444"),
    "Cyan":   ("#06b6d4", "#f43f5e"),
    "Teal":   ("#14b8a6", "#ec4899"),
    "Green":  ("#22c55e", "#ef4444"),
    "Purple": ("#8b5cf6", "#f59e0b"),
    "Pink":   ("#ec4899", "#14b8a6"),
    "Orange": ("#f97316", "#3b82f6"),
    "Amber":  ("#f59e0b", "#8b5cf6"),
    "Red":    ("#ef4444", "#3b82f6"),
}
DEFAULT_ACCENT = "Blue"

SUCCESS = "#22c55e"
WARNING = "#f59e0b"
DANGER = "#ef4444"


def normalize_theme_key(key):
    key = str(key or "").strip().lower()
    if key in THEMES:
        return key
    return LEGACY_THEMES.get(key, DEFAULT_THEME)


# ============================================================
# COLOUR HELPERS
# ============================================================

def _rgb(hex_color):
    c = QColor(hex_color)
    return c.red(), c.green(), c.blue()


def rgba(hex_color, alpha):
    r, g, b = _rgb(hex_color)
    return f"rgba({r}, {g}, {b}, {int(round(alpha * 255))})"


def mix(c1, c2, t):
    r1, g1, b1 = _rgb(c1)
    r2, g2, b2 = _rgb(c2)
    return "#{:02x}{:02x}{:02x}".format(
        int(round(r1 + (r2 - r1) * t)), int(round(g1 + (g2 - g1) * t)), int(round(b1 + (b2 - b1) * t))
    )


def luminance(hex_color):
    r, g, b = _rgb(hex_color)
    return 0.299 * r + 0.587 * g + 0.114 * b


def on_color(hex_color):
    """Readable text colour on top of hex_color."""
    return "#0b1020" if luminance(hex_color) > 165 else "#ffffff"


# ============================================================
# FONTS
# ============================================================

UI_FONT_FAMILY = None


def load_fonts(assets_dir):
    """Register the bundled Inter font; returns the family used for the UI."""

    global UI_FONT_FAMILY
    families = []
    font_dir = os.path.join(assets_dir, "fonts")
    if os.path.isdir(font_dir):
        for name in sorted(os.listdir(font_dir)):
            if name.lower().endswith(".ttf"):
                fid = QFontDatabase.addApplicationFont(os.path.join(font_dir, name))
                if fid >= 0:
                    families += QFontDatabase.applicationFontFamilies(fid)

    available = set(QFontDatabase.families())
    for candidate in ("Inter", "Segoe UI Variable Text", "Segoe UI", "Helvetica Neue", "Arial"):
        if candidate in families or candidate in available:
            UI_FONT_FAMILY = candidate
            break
    else:
        UI_FONT_FAMILY = QApplication.font().family()

    font = QFont(UI_FONT_FAMILY)
    font.setPointSizeF(9.75)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    QApplication.setFont(font)
    return UI_FONT_FAMILY


# ============================================================
# QSS ICON FILES (combo arrows, check marks...)
# ============================================================

_ICON_DIR = os.path.join(tempfile.gettempdir(), "plantar_pose_analysis_qss")


def _write_svg(name, svg):
    os.makedirs(_ICON_DIR, exist_ok=True)
    path = os.path.join(_ICON_DIR, name)
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg)
    except OSError:
        pass
    return path.replace("\\", "/")


def _qss_icons(t, accent):
    chev = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24"><path d="M6 9l6 6 6-6" fill="none" stroke="{c}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    chev_up = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24"><path d="M6 15l6-6 6 6" fill="none" stroke="{c}" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    chev_right = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24"><path d="M9 6l6 6-6 6" fill="none" stroke="{c}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    check = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24"><path d="M5 12.5l4.2 4.2L19 7" fill="none" stroke="{c}" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    dash = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24"><path d="M6.5 12h11" fill="none" stroke="{c}" stroke-width="3" stroke-linecap="round"/></svg>'
    key = f"{t.key}_{accent[1:]}"
    return {
        "down": _write_svg(f"down_{key}.svg", chev.format(c=t.text2)),
        "up": _write_svg(f"up_{key}.svg", chev_up.format(c=t.text2)),
        "branch_closed": _write_svg(f"bc_{key}.svg", chev_right.format(c=t.muted)),
        "branch_open": _write_svg(f"bo_{key}.svg", chev.format(c=t.muted)),
        "check": _write_svg(f"check_{key}.svg", check.format(c=on_color(accent))),
        "dash": _write_svg(f"dash_{key}.svg", dash.format(c=on_color(accent))),     # v38: "some selected"
    }


# ============================================================
# STYLESHEET
# ============================================================

def build_stylesheet(t, accent):
    on_accent = on_color(accent)
    accent_hover = mix(accent, "#ffffff", 0.12) if t.dark else mix(accent, "#000000", 0.08)
    accent_pressed = mix(accent, "#000000", 0.18)
    accent_text = mix(accent, "#ffffff", 0.35) if t.dark else mix(accent, "#000000", 0.25)
    icons = _qss_icons(t, accent)
    tip_bg = "#0b1220" if t.dark else "#1d2433"

    return f"""
* {{ outline: 0; }}
QWidget {{ color: {t.text}; selection-background-color: {rgba(accent, 0.35)}; selection-color: {t.text}; }}
QMainWindow, QDialog, QWidget#AppRoot {{ background: {t.bg}; }}
QWidget#Page, QWidget#Transparent, QStackedWidget, QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; }}
QScrollArea {{ border: none; }}

QToolTip {{ background: {tip_bg}; color: #eef2f8; border: 1px solid {rgba('#ffffff', 0.10)}; border-radius: 6px; padding: 5px 8px; }}

/* ---------------- sidebar ---------------- */
QFrame#Sidebar {{ background: {t.sidebar}; border: none; border-right: 1px solid {t.border}; }}
QLabel#Brand {{ font-size: 12.5pt; font-weight: 700; color: {t.text}; }}
QLabel#BrandSub {{ font-size: 8pt; color: {t.muted}; }}
QPushButton#NavButton {{
    text-align: left; padding: 10px 14px; border-radius: 10px; border: none;
    color: {t.text2}; background: transparent; font-weight: 500; font-size: 10pt;
}}
QPushButton#NavButton:hover {{ background: {t.hover}; color: {t.text}; }}
QPushButton#NavButton:checked {{ background: {rgba(accent, 0.16)}; color: {accent_text}; font-weight: 600; }}

/* ---------------- status bar ---------------- */
QFrame#StatusBar {{ background: {t.sidebar}; border: none; border-top: 1px solid {t.border}; }}
QLabel#StatusText {{ color: {t.text2}; }}
QLabel#StatusMeta {{ color: {t.muted}; font-size: 8.5pt; }}

/* ---------------- cards ---------------- */
QFrame#Card {{ background: {t.card}; border: 1px solid {t.border}; border-radius: 14px; }}
QFrame#CardFlat {{ background: {t.card2}; border: 1px solid {t.border}; border-radius: 10px; }}
QFrame#Inset {{ background: {t.bg}; border: 1px solid {t.border}; border-radius: 10px; }}
QLabel#CardTitle {{ font-size: 10.5pt; font-weight: 600; color: {t.text}; }}
QLabel#CardSubtitle {{ font-size: 8.5pt; color: {t.muted}; }}
QFrame#Divider {{ background: {t.border}; border: none; max-height: 1px; min-height: 1px; }}
QFrame#VDivider {{ background: {t.border}; border: none; max-width: 1px; min-width: 1px; }}

QLabel[role="h1"] {{ font-size: 17pt; font-weight: 700; }}
QLabel[role="h2"] {{ font-size: 13pt; font-weight: 600; }}
QLabel[role="h3"] {{ font-size: 11pt; font-weight: 600; }}
QLabel[role="secondary"] {{ color: {t.text2}; }}
QLabel[role="muted"] {{ color: {t.muted}; }}
QLabel[role="caption"] {{ color: {t.muted}; font-size: 8.5pt; }}
QLabel[role="overline"] {{ color: {t.muted}; font-size: 7.75pt; font-weight: 600; }}
QLabel[role="stat"] {{ font-size: 16pt; font-weight: 600; }}
QLabel[role="statunit"] {{ color: {t.muted}; font-size: 9pt; }}
QLabel[role="kv-key"] {{ color: {t.text2}; }}
QLabel[role="kv-value"] {{ font-weight: 600; }}
QLabel[role="accent"] {{ color: {accent_text}; font-weight: 600; }}
QLabel[role="error"] {{ color: {DANGER}; font-size: 8.5pt; }}
QLabel[role="warning"] {{ color: {WARNING}; }}
QLabel[role="big-number"] {{ font-size: 64pt; font-weight: 700; color: {accent_text}; }}

QLabel[badge="neutral"] {{ background: {t.card2}; border: 1px solid {t.border}; border-radius: 9px; padding: 2px 9px; color: {t.text2}; font-size: 8.5pt; font-weight: 600; }}
QLabel[badge="accent"] {{ background: {rgba(accent, 0.16)}; border: 1px solid {rgba(accent, 0.35)}; border-radius: 9px; padding: 2px 9px; color: {accent_text}; font-size: 8.5pt; font-weight: 600; }}
QLabel[badge="static"] {{ background: {rgba('#06b6d4', 0.14)}; border: 1px solid {rgba('#06b6d4', 0.35)}; border-radius: 9px; padding: 2px 9px; color: {'#67e8f9' if t.dark else '#0e7490'}; font-size: 8.5pt; font-weight: 600; }}
QLabel[badge="postural"] {{ background: {rgba('#8b5cf6', 0.14)}; border: 1px solid {rgba('#8b5cf6', 0.35)}; border-radius: 9px; padding: 2px 9px; color: {'#c4b5fd' if t.dark else '#6d28d9'}; font-size: 8.5pt; font-weight: 600; }}
QLabel[badge="success"] {{ background: {rgba(SUCCESS, 0.14)}; border: 1px solid {rgba(SUCCESS, 0.35)}; border-radius: 9px; padding: 2px 9px; color: {'#86efac' if t.dark else '#15803d'}; font-size: 8.5pt; font-weight: 600; }}
QLabel[badge="warning"] {{ background: {rgba(WARNING, 0.14)}; border: 1px solid {rgba(WARNING, 0.35)}; border-radius: 9px; padding: 2px 9px; color: {'#fcd34d' if t.dark else '#b45309'}; font-size: 8.5pt; font-weight: 600; }}
QLabel[badge="danger"] {{ background: {rgba(DANGER, 0.14)}; border: 1px solid {rgba(DANGER, 0.35)}; border-radius: 9px; padding: 2px 9px; color: {'#fca5a5' if t.dark else '#b91c1c'}; font-size: 8.5pt; font-weight: 600; }}

/* ---------------- buttons ---------------- */
QPushButton, QToolButton {{
    background: {t.card2}; border: 1px solid {t.border}; border-radius: 9px;
    padding: 7px 14px; color: {t.text}; font-weight: 500;
}}
QToolButton {{ padding: 6px 8px; }}
QPushButton:hover, QToolButton:hover {{ background: {t.hover}; border-color: {t.border2}; }}
QPushButton:pressed, QToolButton:pressed {{ background: {t.pressed}; }}
QPushButton:checked, QToolButton:checked {{ background: {rgba(accent, 0.18)}; border-color: {rgba(accent, 0.55)}; color: {accent_text}; }}
QPushButton:disabled, QToolButton:disabled {{ color: {t.muted}; background: {t.card2}; border-color: {t.border}; }}
QPushButton:focus {{ border-color: {rgba(accent, 0.7)}; }}

QPushButton[variant="primary"] {{ background: {accent}; border: 1px solid {accent}; color: {on_accent}; font-weight: 600; }}
QPushButton[variant="primary"]:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QPushButton[variant="primary"]:pressed {{ background: {accent_pressed}; }}
QPushButton[variant="primary"]:disabled {{ background: {rgba(accent, 0.28)}; border-color: {rgba(accent, 0.1)}; color: {rgba(on_accent, 0.55)}; }}
QPushButton[variant="success"] {{ background: {SUCCESS}; border: 1px solid {SUCCESS}; color: #052e14; font-weight: 600; }}
QPushButton[variant="success"]:hover {{ background: {mix(SUCCESS, '#ffffff', 0.12)}; }}
QPushButton[variant="success"]:pressed {{ background: {mix(SUCCESS, '#000000', 0.15)}; }}
QPushButton[variant="success"]:disabled {{ background: {rgba(SUCCESS, 0.25)}; border-color: transparent; color: {rgba('#052e14', 0.5) if not t.dark else rgba('#ffffff', 0.35)}; }}
QPushButton[variant="danger"] {{ background: {rgba(DANGER, 0.12)}; border: 1px solid {rgba(DANGER, 0.55)}; color: {'#fca5a5' if t.dark else '#b91c1c'}; font-weight: 600; }}
QPushButton[variant="danger"]:hover {{ background: {rgba(DANGER, 0.22)}; }}
QPushButton[variant="danger"]:pressed {{ background: {rgba(DANGER, 0.32)}; }}
QPushButton[variant="danger"]:disabled {{ background: transparent; border-color: {t.border}; color: {t.muted}; }}
QPushButton[variant="ghost"], QToolButton[variant="ghost"] {{ background: transparent; border: 1px solid transparent; }}
QPushButton[variant="ghost"]:hover, QToolButton[variant="ghost"]:hover {{ background: {t.hover}; border-color: {t.border}; }}
QPushButton[variant="ghost"]:checked, QToolButton[variant="ghost"]:checked {{ background: {rgba(accent, 0.18)}; color: {accent_text}; border-color: transparent; }}
QPushButton[size="lg"] {{ padding: 11px 18px; font-size: 10.5pt; border-radius: 11px; }}
QPushButton[size="sm"], QToolButton[size="sm"] {{ padding: 4px 10px; font-size: 9pt; border-radius: 7px; }}

QPushButton#Chip {{ padding: 5px 12px; border-radius: 14px; font-size: 9pt; }}
QPushButton#Segment {{ border-radius: 0px; padding: 7px 14px; background: transparent; border: none; color: {t.text2}; }}
QPushButton#Segment:hover {{ color: {t.text}; background: {t.hover}; }}
QPushButton#Segment:checked {{ background: {t.card}; color: {t.text}; font-weight: 600; border: 1px solid {t.border2}; border-radius: 7px; }}
QFrame#SegmentBar {{ background: {t.bg if t.dark else t.card2}; border: 1px solid {t.border}; border-radius: 9px; }}

/* test-type tiles */
QPushButton#Tile {{
    text-align: left; padding: 12px 14px; border-radius: 12px;
    background: {t.card2}; border: 1px solid {t.border};
}}
QPushButton#Tile:hover {{ border-color: {t.border2}; background: {t.hover}; }}
QPushButton#Tile:checked {{ border: 1.5px solid {accent}; background: {rgba(accent, 0.10)}; }}

/* ---------------- inputs ---------------- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit, QTextEdit {{
    background: {t.input}; border: 1px solid {t.border2 if not t.dark else t.border}; border-radius: 8px;
    padding: 6px 10px; color: {t.text}; selection-background-color: {rgba(accent, 0.35)};
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {t.border2}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {{ border: 1px solid {accent}; }}
QLineEdit[error="true"] {{ border: 1px solid {DANGER}; }}
QLineEdit:disabled, QComboBox:disabled {{ color: {t.muted}; }}
QLineEdit[size="lg"] {{ padding: 9px 12px; font-size: 10.5pt; }}
QComboBox {{ padding-right: 28px; }}
QComboBox::drop-down {{ border: none; width: 26px; subcontrol-origin: padding; subcontrol-position: center right; }}
QComboBox::down-arrow {{ image: url("{icons['down']}"); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{
    background: {t.card}; border: 1px solid {t.border2}; border-radius: 8px; padding: 4px;
    selection-background-color: {rgba(accent, 0.22)}; selection-color: {t.text}; outline: 0;
}}
QSpinBox, QDoubleSpinBox {{ padding-right: 22px; }}
QSpinBox::up-button, QDoubleSpinBox::up-button {{ subcontrol-origin: border; subcontrol-position: top right; width: 20px; border: none; background: transparent; margin: 2px 2px 0 0; }}
QSpinBox::down-button, QDoubleSpinBox::down-button {{ subcontrol-origin: border; subcontrol-position: bottom right; width: 20px; border: none; background: transparent; margin: 0 2px 2px 0; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{icons['up']}"); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{icons['down']}"); width: 10px; height: 10px; }}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover, QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {t.hover}; border-radius: 4px; }}

QCheckBox, QRadioButton {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: 17px; height: 17px; border-radius: 5px; border: 1px solid {t.border2}; background: {t.input}; }}
QCheckBox::indicator:hover {{ border-color: {accent}; }}
QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; image: url("{icons['check']}"); }}
QCheckBox::indicator:indeterminate {{ background: {accent}; border-color: {accent}; image: url("{icons['dash']}"); }}
QTreeView::indicator {{ width: 15px; height: 15px; border-radius: 4px; border: 1px solid {t.border2}; background: {t.input}; }}
QTreeView::indicator:hover {{ border-color: {accent}; }}
QTreeView::indicator:checked {{ background: {accent}; border-color: {accent}; image: url("{icons['check']}"); }}
QTreeView::indicator:indeterminate {{ background: {accent}; border-color: {accent}; image: url("{icons['dash']}"); }}
QRadioButton::indicator {{ width: 16px; height: 16px; border-radius: 9px; border: 1px solid {t.border2}; background: {t.input}; }}
QRadioButton::indicator:hover {{ border-color: {accent}; }}
QRadioButton::indicator:checked {{ border: 5px solid {accent}; background: {on_accent}; }}

/* ---------------- slider / progress ---------------- */
QSlider {{ background: transparent; min-height: 22px; }}
QSlider::groove:horizontal {{ height: 6px; background: {t.track}; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {accent}; border-radius: 3px; }}
QSlider::handle:horizontal {{ width: 16px; height: 16px; margin: -6px 0; border-radius: 9px; background: #ffffff; border: 3px solid {accent}; }}
QSlider::handle:horizontal:hover {{ border-width: 4px; }}
QSlider::groove:horizontal:disabled {{ background: {t.track}; }}
QSlider::sub-page:horizontal:disabled {{ background: {t.border2}; }}

QProgressBar {{ background: {t.track}; border: none; border-radius: 4px; min-height: 8px; max-height: 8px; text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {accent}; border-radius: 4px; }}

/* ---------------- tabs ---------------- */
QTabWidget::pane {{ border: none; background: transparent; top: 0px; }}
QTabWidget::tab-bar {{ left: 0px; }}
QTabBar {{ background: transparent; qproperty-drawBase: 0; }}
QTabBar::tab {{
    background: transparent; color: {t.text2}; padding: 8px 16px; margin: 0 4px 8px 0;
    border: 1px solid transparent; border-radius: 9px; font-weight: 500;
}}
QTabBar::tab:hover {{ color: {t.text}; background: {t.hover}; }}
QTabBar::tab:selected {{ color: {accent_text}; background: {rgba(accent, 0.16)}; border-color: {rgba(accent, 0.35)}; font-weight: 600; }}

/* ---------------- tree / lists ---------------- */
QTreeView, QTreeWidget, QListView, QListWidget {{ background: transparent; border: none; show-decoration-selected: 1; }}
QTreeView::item, QListView::item {{ min-height: 30px; border-radius: 7px; padding: 0 4px; color: {t.text}; }}
QTreeView::item:hover, QListView::item:hover {{ background: {t.hover}; }}
QTreeView::item:selected, QListView::item:selected {{ background: {rgba(accent, 0.20)}; color: {t.text}; }}
QTreeView#SessionTree::item, QTreeView#SessionTree::item:hover, QTreeView#SessionTree::item:selected {{ background: transparent; }}
QTreeView#SessionTree {{ show-decoration-selected: 0; }}
QTreeView::branch {{ background: transparent; }}
QTreeView::branch:has-children:!has-siblings:closed, QTreeView::branch:closed:has-children:has-siblings {{ image: url("{icons['branch_closed']}"); }}
QTreeView::branch:open:has-children:!has-siblings, QTreeView::branch:open:has-children:has-siblings {{ image: url("{icons['branch_open']}"); }}
QHeaderView::section {{ background: transparent; color: {t.muted}; border: none; padding: 4px; font-weight: 600; }}

QTableWidget, QTableView {{ background: transparent; border: none; gridline-color: {t.border}; }}

/* ---------------- scrollbars ---------------- */
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {t.scroll}; border-radius: 4px; min-height: 36px; }}
QScrollBar::handle:vertical:hover {{ background: {t.border2}; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {t.scroll}; border-radius: 4px; min-width: 36px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}

QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 8px; }}
QSplitter::handle:vertical {{ height: 8px; }}
QSplitter::handle:hover {{ background: {rgba(accent, 0.25)}; border-radius: 3px; }}

QMenu {{ background: {t.card}; border: 1px solid {t.border2}; border-radius: 10px; padding: 6px; }}
QMenu::item {{ padding: 7px 18px; border-radius: 6px; }}
QMenu::item:selected {{ background: {t.hover}; }}
QMenu::separator {{ height: 1px; background: {t.border}; margin: 4px 6px; }}

QMessageBox {{ background: {t.card}; }}
QMessageBox QLabel {{ color: {t.text}; }}
QDialog QFrame#DialogFooter {{ background: {t.sidebar}; border-top: 1px solid {t.border}; }}

/* hover read-out bubble */
QLabel#HoverTip {{
    background: {rgba('#0b1220', 0.94)}; color: #eef2f8; border: 1px solid {rgba('#ffffff', 0.10)};
    border-radius: 8px; padding: 7px 10px; font-size: 9pt;
}}
QFrame#Toast {{ background: {'#1d2638' if t.dark else '#1f2937'}; border: 1px solid {rgba('#ffffff', 0.08)}; border-radius: 12px; }}
QFrame#Toast QLabel {{ color: #eef2f8; background: transparent; }}
QFrame#Toast QPushButton {{ background: {rgba('#ffffff', 0.08)}; color: #eef2f8; border: 1px solid {rgba('#ffffff', 0.12)}; padding: 4px 10px; border-radius: 7px; }}
QFrame#Toast QPushButton:hover {{ background: {rgba('#ffffff', 0.16)}; }}
QFrame#Overlay {{ background: {rgba(t.bg, 0.78)}; border-radius: 14px; }}
"""


# ============================================================
# MANAGER
# ============================================================

class ThemeManager(QObject):

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.theme_key = DEFAULT_THEME
        self.accent_name = DEFAULT_ACCENT
        self.plots_white = True

    # ---- current values
    @property
    def t(self):
        return THEMES[self.theme_key]

    @property
    def accent(self):
        return ACCENTS.get(self.accent_name, ACCENTS[DEFAULT_ACCENT])[0]

    @property
    def contrast(self):
        return ACCENTS.get(self.accent_name, ACCENTS[DEFAULT_ACCENT])[1]

    @property
    def accent_text(self):
        t = self.t
        return mix(self.accent, "#ffffff", 0.35) if t.dark else mix(self.accent, "#000000", 0.25)

    def apply(self, theme_key=None, accent=None, plots_white=None, notify=True):
        if theme_key is not None:
            self.theme_key = normalize_theme_key(theme_key)
        if accent is not None:
            self.accent_name = accent if accent in ACCENTS else DEFAULT_ACCENT
        if plots_white is not None:
            self.plots_white = bool(plots_white)

        app = QApplication.instance()
        if app is not None:
            t = self.t
            pal = QPalette()
            pal.setColor(QPalette.ColorRole.Window, QColor(t.bg))
            pal.setColor(QPalette.ColorRole.WindowText, QColor(t.text))
            pal.setColor(QPalette.ColorRole.Base, QColor(t.input))
            pal.setColor(QPalette.ColorRole.AlternateBase, QColor(t.card2))
            pal.setColor(QPalette.ColorRole.Text, QColor(t.text))
            pal.setColor(QPalette.ColorRole.Button, QColor(t.card2))
            pal.setColor(QPalette.ColorRole.ButtonText, QColor(t.text))
            pal.setColor(QPalette.ColorRole.Highlight, QColor(self.accent))
            pal.setColor(QPalette.ColorRole.HighlightedText, QColor(on_color(self.accent)))
            pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(t.muted))
            pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#0b1220"))
            pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#eef2f8"))
            app.setPalette(pal)
            app.setStyleSheet(build_stylesheet(t, self.accent))

        if notify:
            self.changed.emit()

    def set_plots_white(self, white):
        white = bool(white)
        if white != self.plots_white:
            self.plots_white = white
            self.changed.emit()

    # ---- colours for matplotlib figures
    def plot_palette(self, force_white=None):
        t = self.t
        white = self.plots_white if force_white is None else force_white
        if white:
            return {
                "bg": "#ffffff", "plot_bg": "#ffffff", "fg": "#1f2937", "muted": "#6b7280",
                "grid": "#e5e7eb", "spine": "#9ca3af", "accent": self.accent, "contrast": self.contrast,
                "is_dark": False, "center": "#111827",
            }
        return {
            "bg": t.card, "plot_bg": t.card, "fg": t.text, "muted": t.muted,
            "grid": mix(t.card, t.text, 0.12), "spine": mix(t.card, t.text, 0.35),
            "accent": self.accent, "contrast": self.contrast, "is_dark": t.dark,
            "center": t.text,
        }

    def status_color(self, state):
        return {
            "idle": self.t.muted, "running": WARNING, "warning": WARNING,
            "success": SUCCESS, "error": DANGER,
        }.get(state, self.t.muted)


_MANAGER = None


def manager():
    global _MANAGER
    if _MANAGER is None:
        _MANAGER = ThemeManager()
    return _MANAGER
