"""
capture_host.py

What static_module / posturography_module need from the GUI they run in:

    host.add_capture_button(text, command) -> button with .config(state=...)
    host.embed_figure(fig)                  -> the figure canvas (live heatmap)
    host.plain_figure(fig)                  -> context manager: default white
                                               look while saving a snapshot

The new Qt GUI passes an object with these methods (ui/live_view.py).
Anything else (a Tk frame from the old ttkbootstrap GUI) is wrapped in
TkHost, which does exactly what the modules used to do inline.
"""

import contextlib


def as_host(parent):
    if hasattr(parent, "embed_figure"):
        return parent
    return TkHost(parent)


class TkHost:
    """Original Tk behaviour (kept for the legacy GUI)."""

    def __init__(self, frame):
        self.frame = frame

    def add_capture_button(self, text, command):
        from tkinter import ttk
        # packed FIRST, pinned to the bottom, so the canvas can't squeeze it out
        button = ttk.Button(self.frame, text=text, command=command)
        button.pack(side="bottom", pady=(6, 10), fill="x")
        return button

    def embed_figure(self, fig):
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        canvas = FigureCanvasTkAgg(fig, master=self.frame)
        canvas.draw()
        widget = canvas.get_tk_widget()
        widget.pack(side="top", fill="both", expand=True)
        widget.focus_set()   # so the 's' / space shortcut works
        return canvas

    def plain_figure(self, fig):
        try:
            import theme_manager
            return theme_manager.plain_figure(fig)
        except ImportError:
            return contextlib.nullcontext(fig)
