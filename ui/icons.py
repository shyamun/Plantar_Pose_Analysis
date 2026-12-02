"""
ui/icons.py

Small line-icon set (24x24, drawn for this app) rendered from SVG with any
colour, cached, HiDPI-aware. Buttons registered with bind() are recoloured
automatically when the theme changes.

    icons.get("play", color)             -> QIcon
    icons.bind(button, "play", role="text")
"""

import os
import weakref

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap, QGuiApplication
from PySide6.QtSvg import QSvgRenderer

from ui import theme


_S = 'fill="none" stroke="currentColor" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round"'

PATHS = {
    "activity": '<path d="M3 12h4l3-8 4 16 3-8h4"/>',
    "sessions": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/><path d="M3 17.5l9 5 9-5" opacity="0.55"/>',
    "settings": '<path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"/><circle cx="15" cy="6" r="2.2"/><circle cx="9" cy="12" r="2.2"/><circle cx="17" cy="18" r="2.2"/>',
    "play": '<path d="M7.5 5.2v13.6a.8.8 0 0 0 1.2.7l11-6.8a.8.8 0 0 0 0-1.4l-11-6.8a.8.8 0 0 0-1.2.7z" fill="currentColor" stroke="none"/>',
    "pause": '<rect x="6" y="5" width="4" height="14" rx="1.2" fill="currentColor" stroke="none"/><rect x="14" y="5" width="4" height="14" rx="1.2" fill="currentColor" stroke="none"/>',
    "restart": '<path d="M3.5 12a8.5 8.5 0 1 0 2.8-6.3"/><path d="M3.5 4v5h5"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="2.5" fill="currentColor" stroke="none"/>',
    "record": '<circle cx="12" cy="12" r="6.5" fill="currentColor" stroke="none"/>',
    "camera": '<path d="M4 8.5A2.5 2.5 0 0 1 6.5 6h1.8l1.6-2.2h4.2L15.7 6h1.8A2.5 2.5 0 0 1 20 8.5v8A2.5 2.5 0 0 1 17.5 19h-11A2.5 2.5 0 0 1 4 16.5z"/><circle cx="12" cy="12.5" r="3.4"/>',
    "printer": '<path d="M7 9V3.5h10V9"/><rect x="3" y="9" width="18" height="8" rx="2"/><path d="M7 14h10v6.5H7z"/><circle cx="17.5" cy="12" r="0.4" fill="currentColor"/>',
    "folder": '<path d="M3 7.5A2.5 2.5 0 0 1 5.5 5H9l2 2.2h7.5A2.5 2.5 0 0 1 21 9.7v7.8a2.5 2.5 0 0 1-2.5 2.5h-13A2.5 2.5 0 0 1 3 17.5z"/>',
    "folder-open": '<path d="M3 17V7.5A2.5 2.5 0 0 1 5.5 5H9l2 2.2h6.5A2.5 2.5 0 0 1 20 9.7V11"/><path d="M3 17l2.6-5.2A1.5 1.5 0 0 1 7 11h13.3a1 1 0 0 1 .9 1.4L18.4 18.2a1.5 1.5 0 0 1-1.4.8H5a2 2 0 0 1-2-2z"/>',
    "refresh": '<path d="M20 11A8 8 0 0 0 5.7 6.1L4 8"/><path d="M4 3.5V8h4.5"/><path d="M4 13a8 8 0 0 0 14.3 4.9L20 16"/><path d="M20 20.5V16h-4.5"/>',
    "search": '<circle cx="11" cy="11" r="6.5"/><path d="M20 20l-4.2-4.2"/>',
    "check": '<path d="M5 12.5l4.2 4.2L19 7"/>',
    "check-circle": '<circle cx="12" cy="12" r="9"/><path d="M8 12.3l2.8 2.8L16.5 9.4"/>',
    "x": '<path d="M6 6l12 12M18 6L6 18"/>',
    "alert": '<path d="M10.3 4.2L2.6 18a2 2 0 0 0 1.7 3h15.4a2 2 0 0 0 1.7-3L13.7 4.2a2 2 0 0 0-3.4 0z"/><path d="M12 9.5v4.5"/><circle cx="12" cy="17.3" r="0.5" fill="currentColor"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6"/><circle cx="12" cy="7.6" r="0.6" fill="currentColor"/>',
    "user": '<circle cx="12" cy="8" r="4"/><path d="M4 21c.6-4 3.9-6.5 8-6.5s7.4 2.5 8 6.5"/>',
    "calendar": '<rect x="3.5" y="5" width="17" height="16" rx="2.5"/><path d="M3.5 10h17M8 3v4M16 3v4"/>',
    "weight": '<path d="M6.5 8h11l2.3 11.2a1.5 1.5 0 0 1-1.5 1.8H5.7a1.5 1.5 0 0 1-1.5-1.8z"/><circle cx="12" cy="5" r="2"/>',
    "height": '<path d="M12 3v18M8.5 6.5L12 3l3.5 3.5M8.5 17.5L12 21l3.5-3.5"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3.2 2"/>',
    "target": '<circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3"/><path d="M12 1.8v3.4M12 18.8v3.4M1.8 12h3.4M18.8 12h3.4"/>',
    "chart": '<path d="M3.5 3.5v17h17"/><path d="M7.5 15l4-4.5 3 3 5.5-6.5"/>',
    "scatter": '<path d="M3.5 3.5v17h17"/><circle cx="8.5" cy="15" r="1.4" fill="currentColor"/><circle cx="12.5" cy="10.5" r="1.4" fill="currentColor"/><circle cx="16" cy="13" r="1.4" fill="currentColor"/><circle cx="18" cy="7" r="1.4" fill="currentColor"/>',
    "grid": '<rect x="3.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.6"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2.5"/><circle cx="9" cy="10" r="2"/><path d="M21 16l-5-5-9 9"/>',
    "video": '<rect x="2.5" y="6" width="13.5" height="12" rx="2.5"/><path d="M16 10.2l5.5-3.2v10l-5.5-3.2"/>',
    "gauge": '<path d="M3.5 17.5a8.5 8.5 0 1 1 17 0"/><path d="M12 17.5l4.2-5.3"/><circle cx="12" cy="17.5" r="1.2" fill="currentColor"/>',
    "eye": '<path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "posture": '<circle cx="12" cy="4.2" r="2.2"/><path d="M12 7.5v7M7.5 10.5l4.5-1.5 4.5 1.5M12 14.5l-3 6.8M12 14.5l3 6.8"/>',
    "zap": '<path d="M13 2.5L4.5 13.5h6.5l-1 8 8.5-11h-6.5z"/>',
    "footprint": '<path d="M11 22c-2.8 0-3.8-2.2-3.4-4.6.4-2.2 1.3-3.6 1-5.6-.3-1.9-1.3-3.2-.8-4.8.5-1.6 2.4-2.4 4.5-2.2 2.6.2 4 1.8 3.9 4-.1 2.4-1.6 3.8-1.9 6.2-.3 2.6.3 7-3.3 7z"/><ellipse cx="9.3" cy="3" rx="1.3" ry="1.6" fill="currentColor" stroke="none"/><circle cx="11.9" cy="2.2" r="0.9" fill="currentColor" stroke="none"/><circle cx="13.9" cy="2.7" r="0.8" fill="currentColor" stroke="none"/><circle cx="15.4" cy="3.8" r="0.7" fill="currentColor" stroke="none"/><circle cx="16.4" cy="5.2" r="0.6" fill="currentColor" stroke="none"/>',
    "lock": '<rect x="5" y="11" width="14" height="9.5" rx="2"/><path d="M8 11V7.5a4 4 0 0 1 8 0V11"/>',
    "unlock": '<rect x="5" y="11" width="14" height="9.5" rx="2"/><path d="M8 11V7.5a4 4 0 0 1 7.6-1.7"/>',
    "center": '<circle cx="12" cy="12" r="3"/><path d="M12 2.5v4M12 17.5v4M2.5 12h4M17.5 12h4"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M9 13h6M9 17h4"/>',
    "external": '<path d="M14 4h6v6"/><path d="M20 4l-9 9"/><path d="M18 14v4.5a1.5 1.5 0 0 1-1.5 1.5h-11A1.5 1.5 0 0 1 4 18.5v-11A1.5 1.5 0 0 1 5.5 6H10"/>',
    "chevron-right": '<path d="M9 6l6 6-6 6"/>',
    "chevron-down": '<path d="M6 9l6 6 6-6"/>',
    "chevron-left": '<path d="M15 6l-6 6 6 6"/>',
    "layers": '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 13l9 5 9-5"/>',
    "trash": '<path d="M4 7h16"/><path d="M9.5 7V4.8a.8.8 0 0 1 .8-.8h3.4a.8.8 0 0 1 .8.8V7"/><path d="M6.5 7l.9 12.2A1.9 1.9 0 0 0 9.3 21h5.4a1.9 1.9 0 0 0 1.9-1.8L17.5 7"/><path d="M10.2 11v6M13.8 11v6"/>',
    "database": '<ellipse cx="12" cy="6" rx="7.5" ry="2.8"/><path d="M4.5 6v12c0 1.55 3.36 2.8 7.5 2.8s7.5-1.25 7.5-2.8V6"/><path d="M4.5 12c0 1.55 3.36 2.8 7.5 2.8s7.5-1.25 7.5-2.8"/>',
    "hull": '<path d="M5 16.5L7.8 6l9.4 2.2 2.8 7.8-8.6 4z"/><circle cx="10" cy="11" r="0.9" fill="currentColor"/><circle cx="14" cy="13" r="0.9" fill="currentColor"/>',
    "usb": '<path d="M9 2.5v3.5M15 2.5v3.5"/><rect x="6" y="6" width="12" height="7" rx="2"/><path d="M12 13v4.5a3 3 0 0 1-3 3H8"/>',
    "palette": '<path d="M12 3a9 9 0 1 0 0 18c1.2 0 1.8-.9 1.8-1.8 0-.5-.2-.9-.5-1.2-.3-.4-.5-.8-.5-1.3 0-1 .8-1.7 1.8-1.7H17a4 4 0 0 0 4-4C21 6.6 17 3 12 3z"/><circle cx="7.5" cy="11" r="1" fill="currentColor"/><circle cx="10" cy="7" r="1" fill="currentColor"/><circle cx="14.5" cy="7" r="1" fill="currentColor"/>',
    "ruler": '<path d="M3.5 16.5L16.5 3.5l4 4-13 13z"/><path d="M7 13l2 2M10 10l2 2M13 7l2 2"/>',
    "list": '<path d="M9 6h11M9 12h11M9 18h11"/><circle cx="4.5" cy="6" r="0.9" fill="currentColor"/><circle cx="4.5" cy="12" r="0.9" fill="currentColor"/><circle cx="4.5" cy="18" r="0.9" fill="currentColor"/>',
    "keyboard": '<rect x="2.5" y="6" width="19" height="12" rx="2.5"/><path d="M6.5 10h1M10.5 10h1M14.5 10h1M8 14h8"/>',
    "pdf": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/><path d="M8.5 16.5v-4h1.3a1.3 1.3 0 0 1 0 2.6H8.5M13 16.5v-4h1a2 2 0 0 1 0 4zM17.5 12.5H16v4M16 14.5h1.3"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    "wand": '<path d="M4 20L15 9"/><path d="M15 4v2M20 9h-2M18.5 5.5l-1.4 1.4M12.5 5l.7 1.3M19 11.5l-1.3-.7"/>',
    # v38.16 Predictor (these names were used before but fell back to "info")
    "brain-circuit": '<circle cx="6" cy="6" r="2.2"/><circle cx="18" cy="6" r="2.2"/><circle cx="12" cy="12" r="2.6"/>'
                     '<circle cx="6" cy="18" r="2.2"/><circle cx="18" cy="18" r="2.2"/>'
                     '<path d="M7.7 7.7l2.3 2.3M16.3 7.7L14 10M7.7 16.3l2.3-2.3M16.3 16.3L14 14"/>',
    "shield-check": '<path d="M12 3l7 3v5.5c0 4.4-3 7.7-7 9.5-4-1.8-7-5.1-7-9.5V6z"/><path d="M8.8 12.2l2.2 2.2 4.4-4.6"/>',
    "download": '<path d="M12 4v11"/><path d="M7.5 10.5L12 15l4.5-4.5"/><path d="M4.5 19.5h15"/>',
    "table": '<rect x="3.5" y="4.5" width="17" height="15" rx="2"/><path d="M3.5 9.5h17M3.5 14.5h17M9.5 9.5v10"/>',
    "save": '<path d="M5 4h11l3 3v12a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1z"/><path d="M8 4v5h7V4M8 20v-6h8v6"/>',
    "trash-2": '<path d="M4 7h16"/><path d="M9.5 7V4.8h5V7"/><path d="M6.5 7l1 13h9l1-13"/><path d="M10 11v5M14 11v5"/>',
    "user-check": '<circle cx="10" cy="8" r="3.8"/><path d="M3 20c.8-3.6 3.6-5.6 7-5.6 1.4 0 2.6.3 3.6.9"/>'
                  '<path d="M15.5 17.5l2 2 3.8-4"/>',
    "sliders-horizontal": '<path d="M4 6h9M17 6h3M4 12h3M11 12h9M4 18h11M19 18h1"/>'
                          '<circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>',
    "file-spreadsheet": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>'
                        '<path d="M8.5 12h7M8.5 16h7M12 12v6"/>',
    # Plantar Pose Analysis 1.1: Google Drive (Settings -> Cloud Storage, status bar)
    "cloud": '<path d="M7 18.5h10.5a4 4 0 0 0 .6-7.95A6 6 0 0 0 6.6 9.2 4.7 4.7 0 0 0 7 18.5z"/>',
    "cloud-upload": '<path d="M8 18.5H7a4.7 4.7 0 0 1-.4-9.3 6 6 0 0 1 11.5 1.35A4 4 0 0 1 17.5 18.5H16"/>'
                    '<path d="M12 20.5v-8M9 15.3l3-3 3 3"/>',
    "link": '<path d="M10 14a4.5 4.5 0 0 0 6.4 0l3-3a4.5 4.5 0 0 0-6.4-6.4l-1.1 1.1"/>'
            '<path d="M14 10a4.5 4.5 0 0 0-6.4 0l-3 3a4.5 4.5 0 0 0 6.4 6.4l1.1-1.1"/>',
    "log-out": '<path d="M9 20H5.5A1.5 1.5 0 0 1 4 18.5v-13A1.5 1.5 0 0 1 5.5 4H9"/><path d="M16 16.5L20.5 12 16 7.5"/>'
               '<path d="M20.5 12H9"/>',
    "chart-no-axes-combined": '<path d="M4 20V13M10 20V8M16 20v-5M21 6l-6 5-5-3-6 4"/>',
}


_cache = {}


def _svg(name, color, stroke_width=2.0):
    body = PATHS.get(name, PATHS["info"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" '
        f'{_S.format(w=stroke_width)} color="{color}">{body}</svg>'
    ).replace("currentColor", color)


def pixmap(name, color, size=18, stroke_width=2.0, dpr=None):
    if dpr is None:
        app = QGuiApplication.instance()
        dpr = app.devicePixelRatio() if app else 1.0
    key = (name, color, size, stroke_width, round(dpr, 2))
    pm = _cache.get(key)
    if pm is not None:
        return pm
    renderer = QSvgRenderer(QByteArray(_svg(name, color, stroke_width).encode()))
    px = max(1, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(painter, QRectF(0, 0, px, px))
    painter.end()
    pm.setDevicePixelRatio(dpr)
    _cache[key] = pm
    return pm


def get(name, color=None, size=18, disabled_color=None, checked_color=None, stroke_width=2.0):
    m = theme.manager()
    color = color or m.t.text
    icon = QIcon()
    icon.addPixmap(pixmap(name, color, size, stroke_width), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(pixmap(name, disabled_color or m.t.muted, size, stroke_width), QIcon.Mode.Disabled, QIcon.State.Off)
    if checked_color:
        icon.addPixmap(pixmap(name, checked_color, size, stroke_width), QIcon.Mode.Normal, QIcon.State.On)
    return icon


# ============================================================
# THEME-AWARE BINDING
# ============================================================

_bound = weakref.WeakKeyDictionary()   # widget -> (name, role, size)


def _role_color(role):
    m = theme.manager()
    t = m.t
    return {
        "text": t.text,
        "secondary": t.text2,
        "muted": t.muted,
        "accent": m.accent_text,
        "on-accent": theme.on_color(m.accent),
        "success": "#052e14",
        "danger": "#fca5a5" if t.dark else "#b91c1c",
        "white": "#ffffff",
        # v38: status icons on a card (Data Processing)
        "status-success": theme.SUCCESS,
        "status-warning": theme.WARNING,
        "status-danger": theme.DANGER,
    }.get(role, t.text)


def _apply(widget, name, role, size):
    m = theme.manager()
    checked = m.accent_text if role in ("text", "secondary") else None
    try:
        widget.setIcon(get(name, _role_color(role), size, checked_color=checked))
        widget.setIconSize(QSize(size, size))
    except RuntimeError:
        pass


def bind(widget, name, role="text", size=18):
    """Set an icon on a button and keep it in the theme's colours."""
    _bound[widget] = (name, role, size)
    _apply(widget, name, role, size)
    return widget


def refresh_all():
    for widget, (name, role, size) in list(_bound.items()):
        _apply(widget, name, role, size)


def _foot_group(transform, opacity):
    return (
        f'<g transform="{transform}" fill="#ffffff" opacity="{opacity}">'
        '<path d="M11 22c-2.8 0-3.8-2.2-3.4-4.6.4-2.2 1.3-3.6 1-5.6-.3-1.9-1.3-3.2-.8-4.8.5-1.6 2.4-2.4 4.5-2.2 '
        '2.6.2 4 1.8 3.9 4-.1 2.4-1.6 3.8-1.9 6.2-.3 2.6.3 7-3.3 7z"/>'
        '<ellipse cx="9.3" cy="3" rx="1.35" ry="1.65"/><circle cx="11.9" cy="2.2" r="0.95"/>'
        '<circle cx="13.9" cy="2.7" r="0.85"/><circle cx="15.4" cy="3.8" r="0.75"/><circle cx="16.4" cy="5.2" r="0.65"/>'
        '</g>'
    )


def logo_pixmap(size=64, accent=None):
    """Render the supplied Gati Centre logo for the splash/sidebar/app branding."""
    import os
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QPixmap
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "app.png")
    supplied = QPixmap(path)
    if not supplied.isNull():
        return supplied.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)

    accent = accent or theme.manager().accent
    top = theme.mix(accent, "#ffffff", 0.18)
    bottom = theme.mix(accent, "#000000", 0.30)
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
      <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
        <stop offset="0" stop-color="{top}"/><stop offset="1" stop-color="{bottom}"/></linearGradient></defs>
      <rect x="2" y="2" width="60" height="60" rx="15" fill="url(#g)"/>
      {_foot_group("translate(40.9 11.5) scale(-1.62 1.62)", 0.97)}
      {_foot_group("translate(23.2 16) scale(1.62 1.62)", 0.82)}
    </svg>'''
    app = QGuiApplication.instance()
    dpr = app.devicePixelRatio() if app else 1.0
    px = int(size * dpr)
    renderer = QSvgRenderer(QByteArray(svg.encode()))
    pm = QPixmap(px, px)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(p, QRectF(0, 0, px, px))
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def app_icon():
    """Load the supplied Gati logo as the application icon."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "assets", "app.ico")
    if os.path.isfile(path):
        return QIcon(path)
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(logo_pixmap(size))
    return icon

