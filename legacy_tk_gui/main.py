"""
legacy_tk_gui/main.py
Plantar Analysis Framework - the PREVIOUS ttkbootstrap GUI, kept as a fallback.
The new app is ../main.py (PySide6).

Run:  python legacy_tk_gui/main.py

Window layout
-------------
    Header       title + Settings button (theme, accent, graph background,
                 pressure unit, serial port, data folder)
    Tabs         1. Data Collection  (data_collection_module.py)
                    - subject info, Static / Postural capture, live heatmap,
                      results shown straight after capture
                 2. Data Retrieval   (data_retrieval_module.py)
                    - browse saved patients/sessions, CG variation plots,
                      videos, frame-by-frame overview, pressure curves
    Status bar   last message + time, current serial port and data folder

Preferences are remembered in settings.json - see app_settings.py.

Keyboard shortcuts
------------------
    Ctrl+1 / Ctrl+2   switch to Data Collection / Data Retrieval
    F5                refresh the Data Retrieval tree
    Ctrl+,            open Settings
"""

import os
import sys
import json
import tkinter as tk

# The capture / analysis modules live one folder up (shared with the new GUI).
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datetime import datetime
from tkinter import filedialog

import ttkbootstrap as tb
from ttkbootstrap.dialogs import Messagebox

import app_settings
import theme_manager
from data_collection_module import DataCollectionTab
from data_retrieval_module import DataRetrievalTab


APP_TITLE = "Plantar Analysis Framework"
APP_SUBTITLE = "Static snapshot & posturography pressure-mat capture"

REPORT_WINDOW_SETTING_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "report_settings.json",
)


def load_report_window_setting():
    """Load the report specification-window preference."""
    try:
        with open(REPORT_WINDOW_SETTING_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        return bool(data.get("report_window_enabled", True))
    except Exception:
        return True


def save_report_window_setting(enabled):
    """Persist the report specification-window preference."""
    try:
        with open(REPORT_WINDOW_SETTING_FILE, "w", encoding="utf-8") as f:
            json.dump(
                {"report_window_enabled": bool(enabled)},
                f,
                indent=2,
            )
    except Exception:
        pass


def _answered_yes(answer):
    """Messagebox.yesno returns the button text; be tolerant across versions."""
    return answer in ("Yes", "yes", True)


def theme_label(name):
    return dict(theme_manager.BASE_THEMES).get(name, name)


def theme_name(label):
    for name, lab in theme_manager.BASE_THEMES:
        if lab == label:
            return name
    return theme_manager.DEFAULT_THEME


# ============================================================
# MAIN APPLICATION
# ============================================================

class PlantarAnalysisApp:

    def __init__(self, root, settings):

        self.root = root
        self.settings = settings

        self.root.title(APP_TITLE)
        self.root.geometry("1280x800")
        self.root.minsize(980, 640)

        self._build_header()
        self._build_status_bar()   # packed before tabs so it's never squeezed out
        self._build_tabs()
        self._bind_shortcuts()

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._refresh_status_info()
        self.set_status("Ready.")

    # ========================================================
    # HEADER
    # ========================================================

    def _build_header(self):

        header = tb.Frame(self.root, padding=(24, 16, 24, 8))
        header.pack(fill="x")

        row = tb.Frame(header)
        row.pack(fill="x")

        # ---------------- left: title ----------------

        tb.Label(
            row, text="\U0001F9B6", font=("Segoe UI Emoji", 28)
        ).pack(side="left", padx=(0, 12))

        text_col = tb.Frame(row)
        text_col.pack(side="left", fill="x", expand=True)

        tb.Label(
            text_col, text=APP_TITLE, font=("Segoe UI", 20, "bold")
        ).pack(anchor="w")

        tb.Label(
            text_col, text=APP_SUBTITLE, bootstyle="secondary", font=("Segoe UI", 10)
        ).pack(anchor="w")

        # ---------------- right: settings ----------------

        controls = tb.Frame(row)
        controls.pack(side="right", anchor="e")

        self.appearance_var = tk.StringVar()

        tb.Label(controls, textvariable=self.appearance_var, bootstyle="secondary").pack(
            side="left", padx=(0, 10)
        )

        # little live swatch of the current accent color
        self.accent_swatch = tk.Frame(controls, width=16, height=16, highlightthickness=1)
        self.accent_swatch.pack(side="left", padx=(0, 14))

        tb.Button(
            controls,
            text="\u2699  Settings",
            bootstyle="info-outline",
            command=self.open_settings,
        ).pack(side="left")

        self._update_appearance_info()

        tb.Separator(header, bootstyle="secondary").pack(fill="x", pady=(14, 0))

    def _update_appearance_info(self):
        color = theme_manager.accent_hex()
        self.accent_swatch.configure(background=color, highlightbackground=color)
        self.appearance_var.set(
            f"{theme_label(theme_manager.current_base())}  \u00b7  "
            f"{app_settings.pressure_unit_label()}"
        )

    # ========================================================
    # TABS
    # ========================================================

    def _build_tabs(self):

        self.notebook = tb.Notebook(self.root, bootstyle="info")
        self.notebook.pack(fill="both", expand=True, padx=24, pady=(4, 6))

        self.collection_tab = tb.Frame(self.notebook)
        self.notebook.add(self.collection_tab, text="  Data Collection  ")

        self.retrieval_tab = tb.Frame(self.notebook)
        self.notebook.add(self.retrieval_tab, text="  Data Retrieval  ")

        self.collection = DataCollectionTab(
            parent=self.collection_tab,
            root=self.root,
            serial_port=self.settings["serial_port"],
            base_directory=self.settings["base_directory"],
            status_callback=self.set_status,
        )

        self.retrieval = DataRetrievalTab(
            parent=self.retrieval_tab,
            base_directory=self.settings["base_directory"],
            status_callback=self.set_status,
            report_window_enabled=self.settings.get(
                "report_window_enabled",
                True,
            ),
        )

        # new sessions saved from Collection show up when Retrieval is opened
        self.notebook.bind("<<NotebookTabChanged>>", self._on_tab_changed)

    def _on_tab_changed(self, event=None):
        try:
            if self.notebook.select() == str(self.retrieval_tab):
                self.retrieval.refresh()
        except Exception:
            pass

    # ========================================================
    # STATUS BAR
    # ========================================================

    def _build_status_bar(self):

        bar = tb.Frame(self.root, padding=(24, 6, 24, 12))
        bar.pack(fill="x", side="bottom")

        tb.Separator(bar, bootstyle="secondary").pack(fill="x", pady=(0, 6))

        row = tb.Frame(bar)
        row.pack(fill="x")

        self.status_dot = tb.Label(row, text="●", bootstyle="secondary", font=("Segoe UI", 13))
        self.status_dot.pack(side="left", padx=(0, 10))

        self.status_var = tk.StringVar(value="Ready.")
        tb.Label(row, textvariable=self.status_var).pack(side="left", fill="x", expand=True)

        # right side: data folder, port, time of last message
        self.folder_var = tk.StringVar()
        self.port_var = tk.StringVar()
        self.time_var = tk.StringVar()

        tb.Label(row, textvariable=self.time_var, bootstyle="secondary").pack(side="right", padx=(14, 0))
        tb.Label(row, textvariable=self.port_var, bootstyle="secondary").pack(side="right", padx=(14, 0))
        tb.Label(row, textvariable=self.folder_var, bootstyle="secondary").pack(side="right", padx=(14, 0))

    def _refresh_status_info(self):
        folder = self.settings["base_directory"]
        short = folder if len(folder) <= 48 else "\u2026" + folder[-47:]
        self.folder_var.set(f"Data: {short}")
        self.port_var.set(f"Port: {self.settings['serial_port']}")

    def set_status(self, msg, state="idle"):
        """Thread-safe: capture modules may call this from worker threads."""

        def _update():
            self.status_var.set(msg)
            self.time_var.set(datetime.now().strftime("%H:%M:%S"))
            self.status_dot.configure(
                bootstyle={
                    "idle": "secondary",
                    "running": "warning",
                    "success": "success",
                    "error": "danger",
                    "warning": "warning",
                }.get(state, "secondary")
            )

        try:
            self.root.after(0, _update)
        except Exception:
            pass

    # ========================================================
    # SETTINGS
    # ========================================================

    def open_settings(self, event=None):
        SettingsDialog(self)

    def apply_settings(self, new):
        """Apply everything chosen in the Settings dialog (dict `new`)."""

        old = dict(self.settings)
        self.settings.update(new)

        # report_window_enabled is an application-level preference stored
        # separately from the existing app_settings schema.
        app_settings_changes = {
            key: value
            for key, value in new.items()
            if key != "report_window_enabled"
        }
        app_settings.update(**app_settings_changes)

        if "report_window_enabled" in new:
            save_report_window_setting(new["report_window_enabled"])
            self.retrieval.set_report_window_enabled(
                new["report_window_enabled"]
            )

        if new["theme"] != old["theme"] or new["accent"] != old["accent"]:
            try:
                theme_manager.apply(base=new["theme"], accent=new["accent"])
            except Exception as e:
                self.set_status(f"Could not apply theme: {e}", "error")

        if new["plots_white"] != old["plots_white"]:
            theme_manager.set_plots_white(new["plots_white"])

        self.collection.set_serial_port(new["serial_port"])
        self.collection.set_base_directory(new["base_directory"])

        if new["base_directory"] != old["base_directory"]:
            self.retrieval.set_base_directory(new["base_directory"])
        elif new["pressure_unit"] != old["pressure_unit"]:
            # re-show the open session in the new unit
            self.retrieval.refresh_display()

        self._update_appearance_info()
        self._refresh_status_info()
        self.set_status("Settings saved.", "success")

    # ========================================================
    # SHORTCUTS / CLOSE
    # ========================================================

    def _bind_shortcuts(self):
        self.root.bind_all("<Control-Key-1>", lambda e: self.notebook.select(self.collection_tab))
        self.root.bind_all("<Control-Key-2>", lambda e: self.notebook.select(self.retrieval_tab))
        self.root.bind_all("<F5>", lambda e: self.retrieval.refresh())
        self.root.bind_all("<Control-comma>", self.open_settings)

    def _on_close(self):

        if self.collection.is_running():

            answer = Messagebox.yesno(
                "A test is still running.\n\n"
                "Stop it and exit? Data from this run will be discarded.",
                title="Test in progress",
                parent=self.root,
            )

            if not _answered_yes(answer):
                return

            self.collection.shutdown()
            # give the capture threads a moment to release the serial port
            self.root.after(400, self.root.destroy)
            return

        self.root.destroy()


# ============================================================
# SETTINGS DIALOG
# ============================================================

class SettingsDialog:
    """
    All preferences in one place. Nothing changes until Save is pressed;
    Cancel / Esc discards the edits.
    """

    def __init__(self, app):

        self.app = app
        cur = app.settings

        self.win = tb.Toplevel(app.root)
        self.win.title("Settings")
        self.win.transient(app.root)
        self.win.resizable(False, False)

        body = tb.Frame(self.win, padding=20)
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)

        # ---------------- Appearance ----------------

        appearance = tb.Labelframe(body, text="  Appearance  ", bootstyle="info", padding=14)
        appearance.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        appearance.columnconfigure(1, weight=1)

        self._themes = theme_manager.available_base_themes()

        tb.Label(appearance, text="Theme (background)").grid(row=0, column=0, sticky="w", pady=4)
        self.theme_var = tk.StringVar(value=theme_label(cur["theme"]))
        tb.Combobox(
            appearance, textvariable=self.theme_var, state="readonly", width=24,
            values=[label for _, label in self._themes], bootstyle="info",
        ).grid(row=0, column=1, columnspan=2, sticky="ew", padx=(12, 0), pady=4)

        tb.Label(appearance, text="Accent (lines & highlights)").grid(row=1, column=0, sticky="w", pady=4)
        self.accent_var = tk.StringVar(value=cur["accent"])
        accent_box = tb.Combobox(
            appearance, textvariable=self.accent_var, state="readonly", width=20,
            values=list(theme_manager.ACCENTS), bootstyle="info",
        )
        accent_box.grid(row=1, column=1, sticky="ew", padx=(12, 0), pady=4)
        accent_box.bind("<<ComboboxSelected>>", lambda e: self._update_swatch())

        self.swatch = tk.Frame(appearance, width=22, height=22, highlightthickness=1)
        self.swatch.grid(row=1, column=2, padx=(8, 0))
        self._update_swatch()

        if not theme_manager.custom_themes_supported():
            accent_box.configure(state="disabled")

        tb.Label(appearance, text="Graph background").grid(row=2, column=0, sticky="w", pady=4)
        self.plots_white_var = tk.BooleanVar(value=bool(cur["plots_white"]))
        graph_row = tb.Frame(appearance)
        graph_row.grid(row=2, column=1, columnspan=2, sticky="w", padx=(12, 0), pady=4)
        tb.Radiobutton(graph_row, text="White", value=True, variable=self.plots_white_var,
                       bootstyle="info").pack(side="left", padx=(0, 14))
        tb.Radiobutton(graph_row, text="Follow theme", value=False, variable=self.plots_white_var,
                       bootstyle="info").pack(side="left")

        # ---------------- Units ----------------

        units = tb.Labelframe(body, text="  Units  ", bootstyle="info", padding=14)
        units.grid(row=1, column=0, sticky="ew", pady=(0, 12))

        tb.Label(units, text="Pressure").pack(side="left")
        self.unit_var = tk.StringVar(value=cur["pressure_unit"])
        for unit in app_settings.PRESSURE_UNITS:
            tb.Radiobutton(
                units, text=app_settings.pressure_unit_label(unit), value=unit,
                variable=self.unit_var, bootstyle="info",
            ).pack(side="left", padx=(16, 0))

        tb.Label(
            units, text="(pressure plots and Static Info tables)",
            bootstyle="secondary", font=("Segoe UI", 8)
        ).pack(side="left", padx=(16, 0))

        # ---------------- Hardware ----------------

        hardware = tb.Labelframe(body, text="  Pressure mat  ", bootstyle="info", padding=14)
        hardware.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        hardware.columnconfigure(1, weight=1)

        tb.Label(hardware, text="Serial port").grid(row=0, column=0, sticky="w")
        self.port_var = tk.StringVar(value=cur["serial_port"])
        self.port_box = tb.Combobox(hardware, textvariable=self.port_var, width=30, bootstyle="info")
        self.port_box.grid(row=0, column=1, sticky="ew", padx=(12, 0))
        tb.Button(hardware, text="\u21bb  Scan", bootstyle="info-outline",
                  command=self._scan_ports).grid(row=0, column=2, padx=(8, 0))

        self.port_hint = tb.Label(hardware, text="", bootstyle="secondary", font=("Segoe UI", 8))
        self.port_hint.grid(row=1, column=0, columnspan=3, sticky="w", pady=(4, 0))

        # ---------------- Data ----------------

        data = tb.Labelframe(body, text="  Data folder  ", bootstyle="info", padding=14)
        data.grid(row=3, column=0, sticky="ew", pady=(0, 12))
        data.columnconfigure(0, weight=1)

        self.dir_var = tk.StringVar(value=cur["base_directory"])
        tb.Entry(data, textvariable=self.dir_var, width=52, bootstyle="info").grid(row=0, column=0, sticky="ew")
        tb.Button(data, text="Browse\u2026", bootstyle="info-outline",
                  command=self._browse).grid(row=0, column=1, padx=(8, 0))
        tb.Label(
            data, text="New sessions are saved here, and Data Retrieval reads from here.",
            bootstyle="secondary", font=("Segoe UI", 8),
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))

        # ---------------- PDF Reports ----------------

        reports = tb.Labelframe(
            body,
            text="  PDF Reports  ",
            bootstyle="info",
            padding=14,
        )
        reports.grid(row=4, column=0, sticky="ew", pady=(0, 12))

        self.report_window_var = tk.BooleanVar(
            value=bool(cur.get("report_window_enabled", True))
        )

        tb.Checkbutton(
            reports,
            text="Print report button opens a specification window",
            variable=self.report_window_var,
            bootstyle="info-round-toggle",
        ).pack(anchor="w")

        tb.Label(
            reports,
            text=(
                "ON: choose which sections to include before creating the PDF.\n"
                "OFF: create the standard complete report directly."
            ),
            bootstyle="secondary",
            font=("Segoe UI", 8),
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        if app.collection.is_running():
            tb.Label(
                body, text="A test is running - port/folder changes apply to the next test.",
                bootstyle="warning",
            ).grid(row=5, column=0, sticky="w", pady=(0, 10))

        # ---------------- buttons ----------------

        buttons = tb.Frame(body)
        buttons.grid(row=6, column=0, sticky="e")

        tb.Button(buttons, text="Cancel", bootstyle="secondary", command=self.win.destroy).pack(side="right")
        tb.Button(buttons, text="Save", bootstyle="success", command=self._save).pack(side="right", padx=(0, 8))

        self._scan_ports()

        self.win.bind("<Escape>", lambda e: self.win.destroy())
        self.win.bind("<Return>", lambda e: self._save())

        self.win.update_idletasks()
        x = app.root.winfo_rootx() + (app.root.winfo_width() - self.win.winfo_width()) // 2
        y = app.root.winfo_rooty() + 80
        self.win.geometry(f"+{max(x, 0)}+{max(y, 0)}")

        try:
            self.win.grab_set()
        except tk.TclError:
            pass

    def _update_swatch(self):
        color = theme_manager.accent_hex(self.accent_var.get())
        self.swatch.configure(background=color, highlightbackground=color)

    def _scan_ports(self):
        ports = app_settings.list_serial_ports()
        self.port_box.configure(values=[device for device, _ in ports])

        if ports:
            self.port_hint.configure(text="Found: " + ", ".join(f"{d} ({desc})" for d, desc in ports))
        else:
            self.port_hint.configure(text="No serial ports detected - you can still type one in.")

    def _browse(self):
        start = self.dir_var.get() if os.path.isdir(self.dir_var.get()) else os.getcwd()
        chosen = filedialog.askdirectory(parent=self.win, initialdir=start, title="Choose data folder")
        if chosen:
            self.dir_var.set(os.path.normpath(chosen))

    def _save(self):
        port = self.port_var.get().strip()
        folder = self.dir_var.get().strip()

        if not port:
            Messagebox.show_error("Please choose or type a serial port.", title="Settings", parent=self.win)
            return

        if not folder:
            Messagebox.show_error("Please choose a data folder.", title="Settings", parent=self.win)
            return

        if not os.path.isdir(folder):
            answer = Messagebox.yesno(
                f"This folder doesn't exist yet:\n\n{folder}\n\nCreate it?",
                title="Settings", parent=self.win,
            )
            if not _answered_yes(answer):
                return
            try:
                os.makedirs(folder, exist_ok=True)
            except OSError as e:
                Messagebox.show_error(f"Could not create folder:\n{e}", title="Settings", parent=self.win)
                return

        new = {
            "theme": theme_name(self.theme_var.get()),
            "accent": self.accent_var.get(),
            "plots_white": bool(self.plots_white_var.get()),
            "pressure_unit": self.unit_var.get(),
            "serial_port": port,
            "base_directory": folder,
            "report_window_enabled": bool(self.report_window_var.get()),
        }

        # close first so the dialog isn't restyled mid-close by a theme change
        self.win.destroy()
        self.app.apply_settings(new)


# ============================================================
# MAIN
# ============================================================

def main():

    settings = app_settings.load()

    # Application-level PDF report preference.
    settings["report_window_enabled"] = load_report_window_setting()

    start_theme = settings["theme"]
    if start_theme not in dict(theme_manager.BASE_THEMES):
        start_theme = theme_manager.DEFAULT_THEME

    root = tb.Window(themename=start_theme)

    # graph background + base theme + accent
    theme_manager.set_plots_white(settings["plots_white"], notify=False)
    theme_manager.apply(base=start_theme, accent=settings["accent"])

    try:
        root.state("zoomed")                   # Windows
    except tk.TclError:
        try:
            root.attributes("-zoomed", True)   # Linux
        except tk.TclError:
            pass

    PlantarAnalysisApp(root, settings)

    root.mainloop()


if __name__ == "__main__":
    main()
