# v18 startup/backend fix

Fixed a startup failure caused by `static_module.py` forcing Matplotlib's `TkAgg` backend inside the PySide6/Qt application.

The Static capture module now uses `capture_host.as_host()` for embedding, exactly like the Postural capture module:
- Qt GUI: `QtCaptureHost` / Qt-compatible live canvas
- Legacy Tk GUI: `TkHost` / TkAgg

The Qt application keeps Matplotlib on the non-interactive `Agg` backend for figure generation while the Qt host paints the live heatmap.
