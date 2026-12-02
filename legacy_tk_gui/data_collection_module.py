"""
data_collection_module.py

Data Collection tab of the Plantar Analysis Framework.

Handles:
    - Subject information
    - Static test
    - Postural test
    - Dynamic placeholder
    - Live View
    - Static result display
    - Postural CG variation display
"""

import os
import threading
import numpy as np
import tkinter as tk

import ttkbootstrap as tb
from ttkbootstrap.dialogs import Messagebox

try:
    from PIL import Image, ImageTk, ImageOps
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

import posturography_module
import static_module
import static_result_module
import plot_tools
import theme_manager
from data_retrieval_module import visible_info_fields


# ============================================================
# LAYOUT SETTINGS
# ============================================================

SIDEBAR_WEIGHT = 1
DISPLAY_WEIGHT = 2
SIDEBAR_MIN_WIDTH = 300


# ============================================================
# DATA COLLECTION TAB
# ============================================================

class DataCollectionTab:

    def __init__(
        self,
        parent,
        root,
        serial_port,
        base_directory,
        status_callback=None
    ):

        self.parent = parent
        self.root = root

        self.serial_port = serial_port
        self.base_directory = base_directory

        self.set_status = (
            status_callback
            if status_callback is not None
            else lambda msg, state="idle": None
        )

        self.mode_var = tk.StringVar(
            value="Static"
        )

        self.running = False

        self._active_static_run = None
        self._active_postural_run = None

        self._cg_plot_images = []

        self._static_images = {
            "cop": None,
            "max": None,
            "cop_cg": None
        }

        self._build_body()

    # ========================================================
    # PUBLIC HELPERS (used by main.py)
    # ========================================================

    def set_serial_port(self, serial_port):
        """Takes effect from the next test that is started."""
        self.serial_port = serial_port

    def set_base_directory(self, base_directory):
        """Takes effect from the next test that is started."""
        self.base_directory = base_directory

    def is_running(self):
        return bool(self.running)

    def shutdown(self):
        """Stop any running capture without saving (used when the app closes)."""

        for active in (self._active_static_run, self._active_postural_run):

            if not active:
                continue

            for key in ("stop_capture_now", "stop_and_discard"):
                try:
                    active[key]()
                except Exception:
                    pass

    def _theme_live_view(self, run_handle):
        """
        Give the embedded live-heatmap figure the current UI theme, and
        keep it in sync if the theme changes mid-test. Only colors of the
        figure background/title/colorbar change; the heatmap itself and
        every file written to disk are unaffected.
        """

        if not run_handle:
            return

        fig = run_handle.get("figure")
        canvas = run_handle.get("canvas")

        if fig is None:
            return

        def restyle():
            theme_manager.style_figure(fig, canvas)
            if canvas is not None:
                canvas.draw_idle()

        restyle()

        if canvas is not None:
            # figure cropped by Windows display scaling otherwise
            plot_tools.fit_figure_to_widget(canvas)

        owner = canvas.get_tk_widget() if canvas is not None else None
        theme_manager.subscribe(restyle, owner=owner)

    # ========================================================
    # BODY
    # ========================================================

    def _build_body(self):

        body = tb.Frame(
            self.parent,
            padding=(20, 10, 20, 10)
        )

        body.pack(
            fill="both",
            expand=True
        )

        body.columnconfigure(
            0,
            weight=SIDEBAR_WEIGHT,
            minsize=SIDEBAR_MIN_WIDTH
        )

        body.columnconfigure(
            1,
            weight=DISPLAY_WEIGHT
        )

        body.rowconfigure(
            0,
            weight=1
        )

        # ----------------------------------------------------
        # Sidebar
        # ----------------------------------------------------

        sidebar = tb.Frame(
            body
        )

        sidebar.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=(0, 16)
        )

        self._build_input_frame(
            sidebar
        )

        self._build_mode_frame(
            sidebar
        )

        self._build_start_button(
            sidebar
        )

        # ----------------------------------------------------
        # Live View
        # ----------------------------------------------------

        self._build_display_frame(
            body
        )

        self.display_frame.grid(
            row=0,
            column=1,
            sticky="nsew"
        )

    # ========================================================
    # SUBJECT INFORMATION
    # ========================================================

    def _build_input_frame(self, parent):

        card = tb.Labelframe(
            parent,
            text="  Subject Info  ",
            bootstyle="info",
            padding=18
        )

        card.pack(
            fill="x",
            pady=(0, 12)
        )

        card.columnconfigure(
            1,
            weight=1
        )

        tb.Label(
            card,
            text="Name"
        ).grid(
            row=0,
            column=0,
            sticky="w",
            padx=(0, 14),
            pady=8
        )

        self.name_entry = tb.Entry(
            card,
            bootstyle="info"
        )

        self.name_entry.grid(
            row=0,
            column=1,
            sticky="ew",
            pady=8
        )

        '''self.name_entry.insert(
            0,
            "Shyam"
        )'''

        tb.Label(
            card,
            text="Weight (kg)"
        ).grid(
            row=1,
            column=0,
            sticky="w",
            padx=(0, 14),
            pady=8
        )

        self.weight_entry = tb.Entry(
            card,
            bootstyle="info"
        )

        self.weight_entry.grid(
            row=1,
            column=1,
            sticky="ew",
            pady=8
        )

        '''self.weight_entry.insert(
            0,
            "80"
        )'''

        tb.Label(
            card,
            text="Height (cm)"
        ).grid(
            row=2,
            column=0,
            sticky="w",
            padx=(0, 14),
            pady=8
        )

        self.height_entry = tb.Entry(
            card,
            bootstyle="info"
        )

        self.height_entry.grid(
            row=2,
            column=1,
            sticky="ew",
            pady=8
        )

        '''self.height_entry.insert(
            0,
            "172"
        )'''

    # ========================================================
    # TEST TYPE
    # ========================================================

    def _build_mode_frame(self, parent):

        card = tb.Labelframe(
            parent,
            text="  Test Type  ",
            bootstyle="info",
            padding=18
        )

        card.pack(
            fill="x",
            pady=12
        )

        card.columnconfigure(
            0,
            weight=1
        )

        modes = [
            ("Static", "\U0001F5BC"),
            ("Postural", "\U0001F9CD"),
            ("Dynamic", "⚡"),
        ]

        for row_idx, (name, icon) in enumerate(modes):

            tb.Radiobutton(
                card,
                text=f"{icon}  {name}",
                variable=self.mode_var,
                value=name,
                bootstyle="info-toolbutton",
                padding=(16, 12)
            ).grid(
                row=row_idx,
                column=0,
                sticky="ew",
                pady=(
                    0 if row_idx == 0 else 8,
                    0
                )
            )

    # ========================================================
    # START / STOP / PROGRESS
    # ========================================================

    def _build_start_button(self, parent):

        box = tb.Frame(
            parent,
            padding=(0, 4, 0, 0)
        )

        box.pack(
            fill="x"
        )

        self.start_button = tb.Button(
            box,
            text="▶  Start",
            bootstyle="success",
            padding=(0, 12),
            command=self.on_start
        )

        self.start_button.pack(
            fill="x"
        )

        self.stop_button = tb.Button(
            box,
            text="■  Stop",
            bootstyle="danger",
            padding=(0, 12),
            command=self.on_stop_click,
            state="disabled"
        )

        self.stop_button.pack(
            fill="x",
            pady=(8, 0)
        )

        self.progress = tb.Progressbar(
            box,
            mode="indeterminate",
            bootstyle="success-striped"
        )

        self.progress.pack(
            fill="x",
            pady=(12, 0)
        )

    # ========================================================
    # LIVE VIEW
    # ========================================================

    def _build_display_frame(self, parent):

        self.display_frame = tb.Labelframe(
            parent,
            text="  Live View  ",
            bootstyle="info",
            padding=12
        )

        self.placeholder_label = tb.Label(
            self.display_frame,
            text=(
                "Live heatmap will appear here during "
                "a Static or Postural test."
            ),
            anchor="center",
            bootstyle="secondary",
            font=("Segoe UI", 11)
        )

        self.placeholder_label.pack(
            fill="both",
            expand=True
        )

    # ========================================================
    # CLEAR LIVE VIEW
    # ========================================================

    def _clear_display_frame(self):

        for widget in self.display_frame.winfo_children():
            widget.destroy()

    # ========================================================
    # POSTURAL CG VARIATION
    # ========================================================

    def _show_cg_variation_plots(
        self,
        subject_name,
        directory
    ):

        self.set_status(
            "Showing CG variation plots.",
            state="success"
        )

        plots = [
            (
                "Eyes Open",
                os.path.join(
                    directory,
                    "Eyes_open_CG_variation_plot.png"
                )
            ),
            (
                "Eyes Closed",
                os.path.join(
                    directory,
                    "Eyes_close_CG_variation_plot.png"
                )
            )
        ]

        self._clear_display_frame()

        self._cg_plot_images = []

        missing = [
            path
            for _, path in plots
            if not os.path.exists(path)
        ]

        if missing:

            tb.Label(
                self.display_frame,
                text=(
                    "CG variation plot(s) not found:\n\n"
                    + "\n".join(missing)
                ),
                anchor="center",
                bootstyle="warning",
                font=("Segoe UI", 10),
                justify="center"
            ).pack(
                fill="both",
                expand=True
            )

            return

        row = tb.Frame(
            self.display_frame
        )

        row.pack(
            fill="both",
            expand=True
        )

        row.columnconfigure(
            0,
            weight=1
        )

        row.columnconfigure(
            1,
            weight=1
        )

        row.rowconfigure(
            0,
            weight=1
        )

        cells = []

        for col, (title, path) in enumerate(plots):

            cell = tb.Labelframe(
                row,
                text=f"  {title} - CG Variation  ",
                bootstyle="info",
                padding=5
            )

            cell.grid(
                row=0,
                column=col,
                sticky="nsew",
                padx=(
                    0 if col == 0 else 8,
                    0
                ),
                pady=0
            )

            cell.columnconfigure(
                0,
                weight=1
            )

            cell.rowconfigure(
                0,
                weight=1
            )

            image_label = tb.Label(
                cell,
                anchor="center"
            )

            image_label.grid(
                row=0,
                column=0,
                sticky="nsew"
            )

            original = Image.open(
                path
            ).convert(
                "RGB"
            )

            cells.append(
                (
                    cell,
                    image_label,
                    original
                )
            )

        self.display_frame.update_idletasks()
        row.update_idletasks()

        for cell, image_label, original in cells:

            cell_width = max(
                cell.winfo_width() - 12,
                100
            )

            cell_height = max(
                cell.winfo_height() - 20,
                100
            )

            image = ImageOps.contain(
                original,
                (
                    cell_width,
                    cell_height
                ),
                method=Image.Resampling.LANCZOS
            )

            tk_image = ImageTk.PhotoImage(
                image
            )

            self._cg_plot_images.append(
                tk_image
            )

            image_label.configure(
                image=tk_image
            )

    # ========================================================
    # VALIDATE INPUTS
    # ========================================================

    def _validate_inputs(self):

        name = self.name_entry.get().strip()
        weight_str = self.weight_entry.get().strip()
        height_str = self.height_entry.get().strip()

        if not name:

            Messagebox.show_error(
                "Please enter the subject's name.",
                title="Missing info"
            )

            return None

        try:

            weight = float(
                weight_str
            )

        except ValueError:

            Messagebox.show_error(
                "Please enter a valid number for weight (e.g. 65.5).",
                title="Invalid weight"
            )

            return None

        try:

            height = float(
                height_str
            )

        except ValueError:

            Messagebox.show_error(
                "Please enter a valid number for height (e.g. 170).",
                title="Invalid height"
            )

            return None

        return (
            name,
            weight,
            height
        )

    # ========================================================
    # START
    # ========================================================

    def on_start(self):

        if self.running:

            Messagebox.show_info(
                "A test is already in progress.",
                title="Already running"
            )

            return

        validated = self._validate_inputs()

        if validated is None:
            return

        name, weight, height = validated

        mode = self.mode_var.get()

        if mode == "Dynamic":

            Messagebox.show_info(
                "Dynamic analysis isn't implemented yet - "
                "this is a placeholder.",
                title="Dynamic"
            )

            return

        elif mode == "Static":

            self.running = True

            self.start_button.config(
                state="disabled"
            )

            self._clear_display_frame()

            self.progress.start(
                12
            )

            self.set_status(
                f"Starting in 3 seconds for {name}...",
                state="running"
            )

            self.root.after(
                3000,
                lambda: self._launch_static(
                    name,
                    weight,
                    height
                )
            )

        elif mode == "Postural":

            self.running = True

            self.start_button.config(
                state="disabled"
            )

            self._clear_display_frame()

            self.progress.start(
                12
            )

            self.set_status(
                f"Starting in 3 seconds for {name}...",
                state="running"
            )

            self.root.after(
                3000,
                lambda: self._launch_postural(
                    name,
                    weight,
                    height
                )
            )

        else:

            Messagebox.show_error(
                f"Unrecognized test type: {mode}",
                title="Unknown test type"
            )

    # ========================================================
    # STOP
    # ========================================================

    def on_stop_click(self):

        if self._active_static_run:

            active = self._active_static_run

            active["stop_capture_now"]()
            active["stop_and_discard"]()

            return

        active = self._active_postural_run

        if active is None:
            return

        active["stop_capture_now"]()

        choice = Messagebox.show_question(
            "Do you want to save this data?",
            title="Stop test",
            buttons=[
                "Discard:danger",
                "Yes:success"
            ]
        )

        if choice == "Discard":

            active["stop_and_discard"]()

        else:

            active["stop_and_save"]()

    # ========================================================
    # STATIC RESULTS
    # ========================================================

    def _show_static_results(self, results):

        if not results or not results.get("success"):

            self._clear_display_frame()

            tb.Label(
                self.display_frame,
                text="Static analysis failed.",
                anchor="center",
                justify="center",
                font=("Segoe UI", 16, "bold"),
                bootstyle="danger"
            ).pack(
                fill="both",
                expand=True
            )

            return

        cop_path = results.get("cop_image")
        max_path = results.get("max_image")
        cop_cg_path = results.get("cop_cg_image")
        details_file = results.get("Details_file")

        self._clear_display_frame()

        self.display_frame.grid_rowconfigure(0, weight=1)
        self.display_frame.grid_rowconfigure(1, weight=1)
        self.display_frame.grid_columnconfigure(0, weight=1)
        self.display_frame.grid_columnconfigure(1, weight=1)

        cop_card = tb.Frame(
            self.display_frame,
            bootstyle="dark"
        )

        max_card = tb.Frame(
            self.display_frame,
            bootstyle="dark"
        )

        cop_cg_card = tb.Frame(
            self.display_frame,
            bootstyle="dark"
        )

        info_card = tb.Frame(
            self.display_frame,
            bootstyle="dark"
        )

        cop_card.grid(
            row=0,
            column=0,
            sticky="nsew",
            padx=5,
            pady=5
        )

        max_card.grid(
            row=0,
            column=1,
            sticky="nsew",
            padx=5,
            pady=5
        )

        cop_cg_card.grid(
            row=1,
            column=0,
            sticky="nsew",
            padx=5,
            pady=5
        )

        info_card.grid(
            row=1,
            column=1,
            sticky="nsew",
            padx=5,
            pady=5
        )

        tb.Label(
            cop_card,
            text="COP Variation",
            font=("Segoe UI", 11, "bold"),
            bootstyle="info"
        ).pack(
            pady=(6, 2)
        )

        tb.Label(
            max_card,
            text="Maximum Pressure Variation",
            font=("Segoe UI", 11, "bold"),
            bootstyle="info"
        ).pack(
            pady=(6, 2)
        )

        tb.Label(
            cop_cg_card,
            text="COP and Combined CG",
            font=("Segoe UI", 11, "bold"),
            bootstyle="info"
        ).pack(
            pady=(6, 2)
        )

        tb.Label(
            info_card,
            text="Static Information",
            font=("Segoe UI", 11, "bold"),
            bootstyle="info"
        ).pack(
            pady=(6, 2)
        )

        cop_label = tb.Label(
            cop_card,
            anchor="center"
        )

        max_label = tb.Label(
            max_card,
            anchor="center"
        )

        cop_cg_label = tb.Label(
            cop_cg_card,
            anchor="center"
        )

        cop_label.pack(
            fill="both",
            expand=True,
            padx=5,
            pady=5
        )

        max_label.pack(
            fill="both",
            expand=True,
            padx=5,
            pady=5
        )

        cop_cg_label.pack(
            fill="both",
            expand=True,
            padx=5,
            pady=5
        )

        self._static_images = {
            "cop": None,
            "max": None,
            "cop_cg": None
        }

        if not _PIL_AVAILABLE:

            cop_label.config(
                text="PIL/Pillow is not available."
            )

            max_label.config(
                text="PIL/Pillow is not available."
            )

            cop_cg_label.config(
                text="PIL/Pillow is not available."
            )

        else:

            try:

                cop_original = Image.open(
                    cop_path
                ).convert("RGB")

                max_original = Image.open(
                    max_path
                ).convert("RGB")

                cop_cg_original = Image.open(
                    cop_cg_path
                ).convert("RGB")

            except Exception as e:

                cop_label.config(
                    text=f"Could not load images:\n{e}"
                )

                max_label.config(
                    text=f"Could not load images:\n{e}"
                )

                cop_cg_label.config(
                    text=f"Could not load images:\n{e}"
                )

                cop_original = None
                max_original = None
                cop_cg_original = None

            if (
                cop_original is not None
                and max_original is not None
                and cop_cg_original is not None
            ):

                self.display_frame.update_idletasks()

                live_width = (
                    self.display_frame.winfo_width()
                )

                live_height = (
                    self.display_frame.winfo_height()
                )

                cell_width = live_width / 2
                cell_height = live_height / 2

                available_width = max(
                    int(cell_width - 30),
                    100
                )

                available_height = max(
                    int(cell_height - 65),
                    100
                )

                common_size = min(
                    available_width,
                    available_height
                )

                cop_image = ImageOps.contain(
                    cop_original,
                    (
                        common_size,
                        common_size
                    ),
                    method=Image.Resampling.LANCZOS
                )

                max_image = ImageOps.contain(
                    max_original,
                    (
                        common_size,
                        common_size
                    ),
                    method=Image.Resampling.LANCZOS
                )

                cop_cg_image = ImageOps.contain(
                    cop_cg_original,
                    (
                        common_size,
                        common_size
                    ),
                    method=Image.Resampling.LANCZOS
                )

                cop_photo = ImageTk.PhotoImage(
                    cop_image
                )

                max_photo = ImageTk.PhotoImage(
                    max_image
                )

                cop_cg_photo = ImageTk.PhotoImage(
                    cop_cg_image
                )

                self._static_images["cop"] = cop_photo
                self._static_images["max"] = max_photo
                self._static_images["cop_cg"] = cop_cg_photo

                cop_label.configure(
                    image=cop_photo
                )

                max_label.configure(
                    image=max_photo
                )

                cop_cg_label.configure(
                    image=cop_cg_photo
                )

        self._create_static_info_table(
            info_card,
            details_file
        )

    # ========================================================
    # STATIC INFORMATION TABLE
    # ========================================================

    def _create_static_info_table(
        self,
        parent,
        details_file
    ):

        if (
            not details_file
            or not os.path.isfile(details_file)
        ):

            tb.Label(
                parent,
                text="Static information file not found.",
                anchor="center",
                justify="center",
                font=("Segoe UI", 11)
            ).pack(
                fill="both",
                expand=True
            )

            return

        try:

            import pandas as pd

            df = pd.read_excel(
                details_file
            )

        except Exception as e:

            tb.Label(
                parent,
                text=f"Could not read static information:\n{e}",
                anchor="center",
                justify="center",
                font=("Segoe UI", 11),
                bootstyle="danger"
            ).pack(
                fill="both",
                expand=True
            )

            return

        if df.empty:

            tb.Label(
                parent,
                text="No static information available.",
                anchor="center",
                justify="center",
                font=("Segoe UI", 11)
            ).pack(
                fill="both",
                expand=True
            )

            return

        row = df.iloc[-1]

        table_frame = tb.Frame(
            parent
        )

        table_frame.pack(
            fill="both",
            expand=True,
            padx=8,
            pady=8
        )

        # pressure rows only for the unit chosen in Settings
        fields = visible_info_fields()

        for row_index, (
            display_name,
            column_name
        ) in enumerate(fields):

            if column_name in df.columns:

                value = row[column_name]

            else:

                matching_columns = [
                    column
                    for column in df.columns
                    if str(column).strip().lower()
                    == column_name.lower()
                ]

                if matching_columns:
                    value = row[matching_columns[0]]
                else:
                    value = "-"

            if isinstance(value, (float, np.floating)):

                value = f"{value:.2f}"

            elif isinstance(value, (int, np.integer)):

                value = str(value)

            else:

                value = str(value)

            tb.Label(
                table_frame,
                text=display_name,
                anchor="w",
                font=("Segoe UI", 9, "bold")
            ).grid(
                row=row_index,
                column=0,
                sticky="ew",
                padx=(4, 10),
                pady=3
            )

            tb.Label(
                table_frame,
                text=value,
                anchor="e",
                font=("Segoe UI", 9)
            ).grid(
                row=row_index,
                column=1,
                sticky="ew",
                padx=(10, 4),
                pady=3
            )

        table_frame.grid_columnconfigure(
            0,
            weight=3
        )

        table_frame.grid_columnconfigure(
            1,
            weight=2
        )

    # ========================================================
    # LAUNCH STATIC
    # ========================================================

    def _launch_static(
        self,
        name,
        weight,
        height
    ):

        self.set_status(
            (
                f"Running static capture for {name}. "
                "Watch the live preview, then click Capture."
            ),
            state="running"
        )

        def on_status(msg):

            self.root.after(
                0,
                lambda: self.set_status(
                    msg,
                    state="running"
                )
            )

        def on_complete(
            file_path=None,
            Out=None
        ):

            # The pressure analysis of the captured snapshot can take a
            # few seconds, so it runs on a worker thread while the Live
            # View shows an "analysing" message - the window stays
            # responsive instead of freezing ("Not Responding").

            def reset_controls():

                self.progress.stop()

                self.running = False

                self.start_button.config(
                    state="normal"
                )

                self.stop_button.config(
                    state="disabled"
                )

                self._active_static_run = None

            def show_results(results):

                self._show_static_results(
                    results
                )

                if results.get("success"):

                    self.set_status(
                        "Snapshot and analysis saved.",
                        state="success"
                    )

                else:

                    self.set_status(
                        "Snapshot saved, but the analysis failed: "
                        + str(results.get("error", "unknown error")),
                        state="error"
                    )

                reset_controls()

            def start_analysis():

                if file_path is None:
                    reset_controls()
                    return

                self.stop_button.config(
                    state="disabled"
                )

                self._clear_display_frame()

                tb.Label(
                    self.display_frame,
                    text=(
                        "Snapshot captured\n\n"
                        "Analysing pressure distribution..."
                    ),
                    anchor="center",
                    justify="center",
                    bootstyle="info",
                    font=("Segoe UI", 16, "bold")
                ).pack(
                    fill="both",
                    expand=True
                )

                self.set_status(
                    "Snapshot captured - analysing...",
                    state="running"
                )

                job = {"results": None}

                def worker():

                    # file I/O + opencv/numpy only - never touches Tk

                    try:

                        results = (
                            static_result_module.process_static_image(
                                file_path=file_path,
                                output_folder=Out
                            )
                        )

                        if Out is not None:
                            results["Details_file"] = os.path.join(
                                Out,
                                "pressure_results_Static.xlsx"
                            )

                    except Exception as e:

                        results = {
                            "success": False,
                            "error": str(e)
                        }

                    job["results"] = results

                def poll():

                    if job["results"] is None:
                        self.root.after(100, poll)
                        return

                    show_results(job["results"])

                threading.Thread(
                    target=worker,
                    daemon=True
                ).start()

                self.root.after(100, poll)

            self.root.after(
                0,
                start_analysis
            )

        def on_abort():

            def finish_ui():

                self.progress.stop()

                self.set_status(
                    "Test stopped - no snapshot was saved.",
                    state="idle"
                )

                self.running = False

                self.start_button.config(
                    state="normal"
                )

                self.stop_button.config(
                    state="disabled"
                )

                self._active_static_run = None

            self.root.after(
                0,
                finish_ui
            )

        result = static_module.run_static_capture(
            subject_name=name,
            subject_weight=weight,
            subject_height=height,
            parent_frame=self.display_frame,
            serial_port=self.serial_port,
            on_status=on_status,
            on_complete=on_complete,
            on_abort=on_abort,
            SAVE_DIR=self.base_directory
        )

        self._theme_live_view(
            result
        )

        if self.running:

            self._active_static_run = result

            self.stop_button.config(
                state="normal"
            )

    # ========================================================
    # LAUNCH POSTURAL
    # ========================================================

    def _launch_postural(
        self,
        name,
        weight,
        height
    ):

        self.set_status(
            f"Running posturography test for {name}...",
            state="running"
        )

        def on_status(msg):

            self.root.after(
                0,
                lambda: self.set_status(
                    msg,
                    state="running"
                )
            )

        def on_test_completed():

            def update_ui():

                self._clear_display_frame()

                tb.Label(
                    self.display_frame,
                    text=(
                        "Test Completed\n\n"
                        "Please Wait for the CG Variation Graph"
                    ),
                    anchor="center",
                    justify="center",
                    bootstyle="success",
                    font=("Segoe UI", 16, "bold")
                ).pack(
                    fill="both",
                    expand=True
                )

                self.set_status(
                    "Test completed. Processing data...",
                    state="success"
                )

            self.root.after(
                0,
                update_ui
            )

        def on_complete(directory):

            def finish_ui():

                self.progress.stop()

                self.set_status(
                    "Report is ready.",
                    state="success"
                )

                self.running = False

                self.start_button.config(
                    state="normal"
                )

                self.stop_button.config(
                    state="disabled"
                )

                self._active_postural_run = None

                self.root.after(
                    100,
                    lambda: self._show_cg_variation_plots(
                        name,
                        directory
                    )
                )

            self.root.after(
                0,
                finish_ui
            )

        def on_abort():

            def finish_ui():

                self.progress.stop()

                self.set_status(
                    (
                        "Test stopped - data discarded, "
                        "nothing was saved."
                    ),
                    state="idle"
                )

                self.running = False

                self.start_button.config(
                    state="normal"
                )

                self.stop_button.config(
                    state="disabled"
                )

                self._active_postural_run = None

            self.root.after(
                0,
                finish_ui
            )

        result = posturography_module.run_posturography(
            subject_name=name,
            subject_weight=weight,
            subject_height=height,
            parent_frame=self.display_frame,
            serial_port=self.serial_port,
            on_status=on_status,
            on_complete=on_complete,
            on_abort=on_abort,
            test_completed_callback=on_test_completed,
            SAVE_DIR=self.base_directory,
            process_frames=True,        # v38: this old GUI has no Data Processing page - process right away
        )

        self._theme_live_view(
            result
        )

        if self.running:

            self._active_postural_run = result

            self.stop_button.config(
                state="normal"
            )
