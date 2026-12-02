"""
data_retrieval_module.py

Data Retrieval tab of the Plantar Analysis Framework.

Directory structure expected:

Our_Pipeline_outputs/
    Patient/
        Timestamp/
            Static/
                snapshot_Heatmap_Static_..._<ts>.png            (raw heatmap)
                snapshot_Heatmap_Static_..._<ts>_COP.png
                snapshot_Heatmap_Static_..._<ts>_MAX.png
                snapshot_Heatmap_Static_..._<ts>_COP_CG.png
                snapshot_ADC_Static_..._<ts>.csv
                snapshot_Voltage_Static_..._<ts>.csv
                session_info_Static_...csv
                ..._16x16_pressure.xlsx
                ..._pressure.png
                pressure_results_Static.xlsx

            Postural/
                Eyes_open_CG_variation_plot.png
                Eyes_close_CG_variation_plot.png
                Eyes_open_CG_variation_csv.csv
                Eyes_close_CG_variation_csv.csv
                video_EyesOpen_...mp4
                video_EyesClosed_...mp4
                continuous_EyesOpen_...csv
                continuous_EyesClosed_...csv
                session_info_...csv
                Frames_EyesOpen/            (sequential frame_XXXXX.png)
                Frames_EyesClosed/
                COP_EyesOpen_.../
                COP_EyesClosed_.../
                MAX_EyesOpen_.../
                MAX_EyesClosed_.../

The module does not perform analysis again.
It only retrieves and displays already-generated results.
"""

import csv
import os
import re
import threading
import tkinter as tk

import ttkbootstrap as tb

import app_settings
import plot_tools
import theme_manager
from video_player import VideoPlayer
from pdf_report_generator import (
    generate_postural_report,
    generate_static_report,
    report_output_directory,
    REPORT_DIR,
)

try:
    from PIL import Image, ImageTk, ImageOps
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False

try:
    import cv2
    _CV2_AVAILABLE = True
except ImportError:
    _CV2_AVAILABLE = False

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

try:
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.patches import Polygon as MplPolygon
    from scipy.spatial import ConvexHull
    _PLOTTING_AVAILABLE = _NUMPY_AVAILABLE
except ImportError:
    _PLOTTING_AVAILABLE = False


# ============================================================
# JET COLOR -> PRESSURE LEVEL
# ============================================================
#
# Heatmaps are pressure scaled 0..max, colored with a jet colormap:
#   postural frames  -> cv2.applyColorMap(..., COLORMAP_JET)   "opencv"
#   static snapshot  -> matplotlib imshow(cmap=jet, vmin=0)    "matplotlib"
# so each pixel's pressure level can be recovered by finding the nearest
# color of that colormap. (The older HSV rule "S >= 150 and V >= 150,
# strength = |120 - hue|" dropped the darkest reds - i.e. the PEAK
# pressure - and the mid-pressure greens, and ranked dark red below
# bright red.)

JET_CONTACT_LEVEL = 10       # levels below this = no contact (background)

_JET_TABLES = {}            # colormap -> 64x64x64 lookup (b>>2, g>>2, r>>2) -> level
_JET_LOCK = threading.Lock()


def _jet_lut(colormap):
    """The 256 colors (BGR, float) of the given jet colormap."""

    if colormap == "matplotlib":
        import matplotlib
        rgba = matplotlib.colormaps["jet"](np.linspace(0, 1, 256))
        return (rgba[:, :3][:, ::-1] * 255.0).astype(np.float32)

    ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    return cv2.applyColorMap(ramp, cv2.COLORMAP_JET).reshape(256, 3).astype(np.float32)


def _jet_inverse_table(colormap="opencv"):
    """Build (once per colormap, thread-safe) a lookup from quantized BGR color to level 0..255."""

    table = _JET_TABLES.get(colormap)
    if table is not None:
        return table

    with _JET_LOCK:

        if colormap not in _JET_TABLES:

            lut = _jet_lut(colormap)

            centers = np.arange(64, dtype=np.float32) * 4 + 1.5
            b, g, r = np.meshgrid(centers, centers, centers, indexing="ij")
            cells = np.stack([b.ravel(), g.ravel(), r.ravel()], axis=1)

            flat = np.empty(len(cells), dtype=np.uint8)
            chunk = 8192
            for start in range(0, len(cells), chunk):
                block = cells[start:start + chunk]
                dist = ((block[:, None, :] - lut[None, :, :]) ** 2).sum(axis=2)
                flat[start:start + chunk] = np.argmin(dist, axis=1)

            _JET_TABLES[colormap] = flat.reshape(64, 64, 64)

    return _JET_TABLES[colormap]


def jet_levels(image_bgr, colormap="opencv"):
    """Per-pixel jet level (0..255) of a BGR heatmap image."""

    q = (image_bgr[:, :, :3] >> 2).astype(np.intp)
    levels = _jet_inverse_table(colormap)[q[:, :, 0], q[:, :, 1], q[:, :, 2]]
    # white = painted background ("Remove background", v28): no contact
    white = (image_bgr[:, :, :3] >= 250).all(axis=2)
    if white.any():
        levels = levels.copy()
        levels[white] = 0
    return levels


def _warm_up_jet_tables():
    for colormap in ("opencv", "matplotlib"):
        _jet_inverse_table(colormap)


# ============================================================
# INFO FIELDS
# ============================================================
#
# (label, column/stat key, pressure unit or None). Pressure rows are
# shown only for the unit chosen in Settings.

INFO_FIELDS = [
    ("Subject", "subject", None),
    ("Weight (kg)", "weight_kg", None),
    ("Contact Area (cm\u00b2)", "contact_area_cm2", None),
    ("Total Force (N)", "total_force_N", None),
    ("Average Pressure (g/cm\u00b2)", "average_pressure(g/cm2)", "g/cm2"),
    ("Maximum Pressure (g/cm\u00b2)", "maximum_pressure(g/cm2)", "g/cm2"),
    ("Average Pressure (kPa)", "average_pressure(kpa)", "kPa"),
    ("Maximum Pressure (kPa)", "maximum_pressure(kpa)", "kPa"),
    ("CG Variation Y", "cg variation (in y direction)", None),
    ("CG Variation X", "cg variation(x direction)", None),
    ("CG \u2192 Center Distance", "distance between cg and center point", None),
]


def visible_info_fields():
    """[(label, key)] for the rows to show with the current pressure unit."""

    unit = app_settings.pressure_unit()
    return [(label, key) for label, key, u in INFO_FIELDS if u is None or u == unit]


# ============================================================
# DATA RETRIEVAL TAB
# ============================================================

class DataRetrievalTab:

    def __init__(
        self,
        parent,
        base_directory,
        status_callback=None,
        report_window_enabled=True
    ):

        self.parent = parent
        self.base_directory = base_directory
        self.report_window_enabled = bool(report_window_enabled)
        self._selected_results_path = None
        self._selected_analysis_type = None
        self._selected_subject_name = None
        self._postural_pressure_report_figures = {}
        self._postural_cg_report_figures = {}
        self._postural_static_report_stats = {}
        self._postural_report_frame_paths = {}

        self.set_status = (
            status_callback
            if status_callback is not None
            else lambda msg, state="idle": None
        )

        self._retrieval_images = {}

        # per-session pressure curves (both units), so re-opening a
        # session or switching units doesn't recompute every frame
        self._pressure_cache = {}

        # displayed size of each Mid-Frame image (for hover -> pixel mapping)
        self._cell_info = {}

        # build the JET color -> pressure lookup (~2 s, once) in the
        # background so the first Mid-Frame / Pressure view doesn't pause
        if _CV2_AVAILABLE and _NUMPY_AVAILABLE:
            threading.Thread(target=_warm_up_jet_tables, daemon=True).start()

        self._build_tab()

    # ========================================================
    # BUILD TAB
    # ========================================================

    def _build_tab(self):

        self.parent.columnconfigure(0, weight=1)
        self.parent.rowconfigure(0, weight=1)

        # ====================================================
        # DRAGGABLE SPLITTER (Existing Data | Retrieved Data)
        # ====================================================

        self._main_paned = tb.Panedwindow(self.parent, orient="horizontal")
        self._main_paned.grid(row=0, column=0, sticky="nsew")

        # ====================================================
        # LEFT - EXISTING DATA
        # ====================================================

        tree_card = tb.Labelframe(
            self._main_paned,
            text="  Existing Data  ",
            bootstyle="info",
            padding=10
        )

        tree_card.columnconfigure(0, weight=1)
        tree_card.rowconfigure(0, weight=1)
        tree_card.rowconfigure(1, weight=0)

        self.data_tree = tb.Treeview(
            tree_card,
            columns=(),
            show="tree",
            selectmode="browse",
            bootstyle="info"
        )

        self.data_tree.grid(row=0, column=0, sticky="nsew")

        tree_scroll = tb.Scrollbar(
            tree_card,
            orient="vertical",
            command=self.data_tree.yview
        )

        tree_scroll.grid(row=0, column=1, sticky="ns")

        self.data_tree.configure(yscrollcommand=tree_scroll.set)
        self.data_tree.bind("<<TreeviewSelect>>", self._on_retrieval_select)

        self.print_report_button = tb.Button(
            tree_card,
            text="Print Report",
            bootstyle="success",
            command=self._print_selected_report,
            state="disabled",
        )
        self.print_report_button.grid(
            row=1, column=0, columnspan=2,
            sticky="ew", padx=2, pady=(8, 2)
        )

        # ====================================================
        # RIGHT - RETRIEVED DATA
        # ====================================================

        self.retrieval_display_frame = tb.Labelframe(
            self._main_paned,
            text="  Retrieved Data  ",
            bootstyle="info",
            padding=12
        )

        self.retrieval_display_frame.columnconfigure(0, weight=1)
        self.retrieval_display_frame.rowconfigure(0, weight=1)

        self.retrieval_placeholder = tb.Label(
            self.retrieval_display_frame,
            text=(
                "Select a patient → analysis type → timestamp → Results\n"
                "from the Existing Data panel."
            ),
            anchor="center",
            justify="center",
            bootstyle="secondary",
            font=("Segoe UI", 12)
        )

        self.retrieval_placeholder.grid(row=0, column=0, sticky="nsew")

        # Existing Data gets a small share of space; Retrieved Data gets
        # most of it. The sash between them can be dragged by the user
        # to resize either panel at any time.
        self._main_paned.add(tree_card, weight=1)
        self._main_paned.add(self.retrieval_display_frame, weight=4)

        # Give the left panel a narrower starting width (about a quarter
        # of the available space) once the window has an actual size to
        # measure; the user can still drag the sash wider/narrower.
        # Applied the first time the tab is actually laid out (it is
        # built while hidden, when its width is still unknown).
        sash_state = {"done": False}

        def _set_initial_sash(event=None):
            if sash_state["done"]:
                return
            try:
                total_width = self._main_paned.winfo_width()
                if total_width > 200:
                    self._main_paned.sashpos(0, min(240, int(total_width * 0.18)))
                    sash_state["done"] = True
            except Exception:
                pass

        self._main_paned.bind("<Configure>", _set_initial_sash, add="+")

        self.refresh()

    # ========================================================
    # SETTINGS
    # ========================================================

    def set_report_window_enabled(self, enabled):
        """Enable/disable the report specification window."""
        self.report_window_enabled = bool(enabled)

    def set_base_directory(self, base_directory):
        """Point the Existing Data tree at a different data folder."""

        self.base_directory = base_directory
        self._pressure_cache.clear()
        self._selected_results_path = None
        self._selected_analysis_type = None
        self._selected_subject_name = None
        if hasattr(self, "print_report_button"):
            self.print_report_button.configure(state="disabled")
        self._clear_retrieval_display()

        tb.Label(
            self.retrieval_display_frame,
            text=(
                "Select a patient \u2192 analysis type \u2192 timestamp\n"
                "from the Existing Data panel."
            ),
            anchor="center",
            justify="center",
            bootstyle="secondary",
            font=("Segoe UI", 12)
        ).grid(row=0, column=0, sticky="nsew")

        self.refresh()

    def refresh_display(self):
        """Re-show the selected session (e.g. after the pressure unit changed)."""

        selection = self.data_tree.selection()
        if selection:
            self._on_retrieval_select()

    # ========================================================
    # REFRESH DIRECTORY
    # ========================================================

    def refresh(self):

        self._selected_results_path = None
        self._selected_analysis_type = None
        self._selected_subject_name = None
        if hasattr(self, "print_report_button"):
            self.print_report_button.configure(state="disabled")

        self._tree_paths = {}
        self._tree_analysis_types = {}

        for item in self.data_tree.get_children():
            self.data_tree.delete(item)

        if not os.path.isdir(self.base_directory):
            item = self.data_tree.insert("", "end", text="Base directory not found")
            self._tree_paths[item] = self.base_directory
            return

        try:
            patients = sorted(
                [
                    name for name in os.listdir(self.base_directory)
                    if os.path.isdir(os.path.join(self.base_directory, name))
                ],
                key=str.lower
            )
        except Exception as e:
            self.data_tree.insert("", "end", text=f"Error: {e}")
            return

        for patient in patients:

            patient_path = os.path.join(self.base_directory, patient)
            patient_id = self.data_tree.insert("", "end", text=patient, values=("patient",))
            self._tree_paths[patient_id] = patient_path

            try:
                analysis_types = sorted(
                    [
                        name for name in os.listdir(patient_path)
                        if os.path.isdir(os.path.join(patient_path, name))
                        and name.lower() in (
                            "static", "static_analysis",
                            "postural", "postural_analysis"
                        )
                    ],
                    key=str.lower
                )
            except Exception:
                continue

            for analysis_type in analysis_types:

                analysis_path = os.path.join(patient_path, analysis_type)
                analysis_id = self.data_tree.insert(
                    patient_id, "end", text=analysis_type, values=("analysis",)
                )
                self._tree_paths[analysis_id] = analysis_path
                self._tree_analysis_types[analysis_id] = analysis_type.lower()

                try:
                    timestamps = sorted(
                        [
                            name for name in os.listdir(analysis_path)
                            if os.path.isdir(os.path.join(analysis_path, name))
                        ],
                        reverse=True
                    )
                except Exception:
                    continue

                for timestamp in timestamps:

                    timestamp_path = os.path.join(analysis_path, timestamp)
                    timestamp_id = self.data_tree.insert(
                        analysis_id, "end", text=timestamp, values=("timestamp",)
                    )

                    self._tree_paths[timestamp_id] = timestamp_path
                    self._tree_analysis_types[timestamp_id] = analysis_type.lower()

                    self.data_tree.item(timestamp_id, values=("results",))

    # ========================================================
    # TREE SELECTION
    # ========================================================

    def _on_retrieval_select(self, event=None):

        selection = self.data_tree.selection()
        if not selection:
            return

        item_id = selection[0]
        item_values = self.data_tree.item(item_id, "values")
        if not item_values:
            return

        item_type = item_values[0]
        if item_type != "results":
            self._selected_results_path = None
            self._selected_analysis_type = None
            self._selected_subject_name = None
            self.print_report_button.configure(state="disabled")
            return

        results_path = self._tree_paths.get(item_id)
        if not results_path:
            return

        analysis_type = self._tree_analysis_types.get(item_id, "")

        if not os.path.isdir(results_path):
            return

        # Store the selected session so the Print Report button always
        # operates on exactly the timestamp currently selected.
        self._selected_results_path = results_path
        self._selected_analysis_type = analysis_type
        self._selected_subject_name = os.path.basename(
            os.path.dirname(os.path.dirname(results_path))
        )
        self.print_report_button.configure(state="normal")

        if analysis_type in ("static", "static_analysis"):
            self._show_retrieved_static(results_path)
            self.set_status("Static results retrieved.", "success")

        elif analysis_type in ("postural", "postural_analysis"):
            self._show_retrieved_postural(results_path)
            self.set_status("Postural results retrieved.", "success")

    # ========================================================
    # CLEAR DISPLAY
    # ========================================================

    def _clear_retrieval_display(self):

        for widget in self.retrieval_display_frame.winfo_children():
            widget.destroy()

        self._retrieval_images = {}

    # ========================================================
    # SHARED HELPERS
    # ========================================================

    def _find_postural_subfolder(self, postural_path, type_keyword, eye_keyword):
        """
        Finds a direct subfolder of postural_path whose name contains both
        type_keyword (e.g. 'frames', 'cop', 'max') and eye_keyword
        (e.g. 'open', 'closed'), case-insensitively. Returns None if no
        match is found.
        """

        try:
            entries = os.listdir(postural_path)
        except Exception:
            return None

        for name in entries:
            full_path = os.path.join(postural_path, name)
            if not os.path.isdir(full_path):
                continue
            lower = name.lower()
            if type_keyword in lower and eye_keyword in lower:
                return full_path

        return None

    def _list_images(self, folder_path):
        """
        Returns the sorted list of image filenames (not full paths)
        directly inside folder_path, or [] if missing/empty.
        """

        if not folder_path or not os.path.isdir(folder_path):
            return []

        try:
            return sorted([
                name for name in os.listdir(folder_path)
                if os.path.isfile(os.path.join(folder_path, name))
                and name.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))
            ])
        except Exception:
            return []

    # ========================================================
    # POSTURAL RETRIEVAL
    # ========================================================

    def _show_retrieved_postural(self, postural_path):

        self._clear_retrieval_display()
        self._postural_pressure_report_figures = {}
        self._postural_cg_report_figures = {}
        self._postural_static_report_stats = {}
        self._postural_report_frame_paths = {}

        open_csv = os.path.join(postural_path, "Eyes_open_CG_variation_csv.csv")
        close_csv = os.path.join(postural_path, "Eyes_close_CG_variation_csv.csv")

        missing = []
        if not os.path.isfile(open_csv):
            missing.append(open_csv)
        if not os.path.isfile(close_csv):
            missing.append(close_csv)

        if missing:
            tb.Label(
                self.retrieval_display_frame,
                text="Postural CG variation CSV(s) not found:\n\n" + "\n".join(missing),
                anchor="center", justify="center", bootstyle="warning", font=("Segoe UI", 10)
            ).grid(row=0, column=0, sticky="nsew")
            return

        open_video = None
        close_video = None

        try:
            files = os.listdir(postural_path)
        except Exception:
            files = []

        for filename in files:
            lower = filename.lower()
            full_path = os.path.join(postural_path, filename)

            if not os.path.isfile(full_path):
                continue

            if lower.endswith(".mp4") and "open" in lower:
                open_video = full_path
            elif lower.endswith(".mp4") and "closed" in lower:
                close_video = full_path

        self.retrieval_display_frame.grid_rowconfigure(0, weight=1)
        self.retrieval_display_frame.grid_columnconfigure(0, weight=1)

        notebook = tb.Notebook(self.retrieval_display_frame, bootstyle="info")
        notebook.grid(row=0, column=0, sticky="nsew")

        cg_tab = tb.Frame(notebook)
        video_tab = tb.Frame(notebook)
        overview_tab = tb.Frame(notebook)
        pressure_tab = tb.Frame(notebook)

        notebook.add(cg_tab, text="CG Variation")
        notebook.add(video_tab, text="Videos")
        notebook.add(overview_tab, text="Mid-Frame Overview")
        notebook.add(pressure_tab, text="Pressure")

        self._build_postural_cg_tab(cg_tab, postural_path)
        self._build_postural_videos_tab(video_tab, open_video, close_video)
        self._build_postural_overview_tab(overview_tab, postural_path)

        # Pressure curves are the heaviest retrieval view because they scan
        # every saved frame. Build that tab only when the user actually opens
        # it instead of starting the work immediately when Postural is opened.
        pressure_state = {"built": False}

        def build_pressure_on_demand(event=None):
            try:
                selected = notebook.index(notebook.select())
            except Exception:
                return
            if selected != 3 or pressure_state["built"]:
                return
            pressure_state["built"] = True
            self._build_postural_pressure_tab(pressure_tab, postural_path)

        notebook.bind("<<NotebookTabChanged>>", build_pressure_on_demand, add="+")

    def _extract_subject_weight(self, postural_path):
        """
        Parses "<Subject>_<weight>kg" out of the video filenames inside
        postural_path (matches the pipeline's naming convention, e.g.
        'video_EyesOpen_Jahnavi_39.0kg_18-09-2026_10-36.mp4' -> subject
        "Jahnavi", weight 39.0). Only .mp4 files are checked, since
        they're the ones guaranteed to carry this in a clean form.
        Returns (subject_name, weight_kg); weight_kg is None if it can't
        be parsed from either video file.
        """

        try:
            entries = os.listdir(postural_path)
        except Exception:
            entries = []

        video_entries = [name for name in entries if name.lower().endswith(".mp4")]

        pattern = re.compile(r"([A-Za-z][A-Za-z0-9]*)_(\d+(?:\.\d+)?)kg", re.IGNORECASE)

        for name in video_entries:
            match = pattern.search(name)
            if match:
                subject_name = match.group(1)
                weight_kg = float(match.group(2))
                return subject_name, weight_kg

        return None, None

    def _compute_pressure_maps(self, image_path, weight_kg, colormap="opencv"):
        """
        Per-pixel pressure maps for one raw heatmap image (colormap
        "opencv" for postural frames, "matplotlib" for static snapshots).

        Relative pressure = the pixel's JET level (0..255), recovered
        exactly by inverting the colormap; pixels at level >=
        JET_CONTACT_LEVEL are the footprint. Then, as in the static
        pressure module: body weight distributed over the footprint in
        proportion to relative pressure, 28 cm x 28 cm mat,
        1 N/cm2 = 10 kPa, 1 N ~= 101.9716 gram-force.

        Returns a dict (maps + geometry), or None if the image can't be
        read, has no footprint pixels, or the weight is unknown. Pure
        function - safe to call from a worker thread.
        """

        if not _CV2_AVAILABLE or not _NUMPY_AVAILABLE or weight_kg is None:
            return None

        if not image_path or not os.path.isfile(image_path):
            return None

        try:
            image = cv2.imread(image_path)
            if image is None:
                return None

            height, width = image.shape[:2]

            mat_width_cm = 28.0
            mat_height_cm = 28.0

            pixel_area_cm2 = (mat_width_cm * mat_height_cm) / (width * height)

            levels = jet_levels(image, colormap)

            valid_pixels = levels >= JET_CONTACT_LEVEL

            relative_pressure = levels.astype(np.float32) / 255.0
            relative_pressure[~valid_pixels] = 0.0

            total_relative_pressure = np.sum(relative_pressure)
            if total_relative_pressure <= 0:
                return None

            total_force_N = weight_kg * 9.81
            force_map_N = (relative_pressure / total_relative_pressure) * total_force_N
            pressure_N_cm2 = force_map_N / pixel_area_cm2

            return {
                "width": width,
                "height": height,
                "mat_width_cm": mat_width_cm,
                "mat_height_cm": mat_height_cm,
                "pixel_area_cm2": pixel_area_cm2,
                "total_force_N": total_force_N,
                "valid": valid_pixels,
                "relative": relative_pressure,
                "kPa": pressure_N_cm2 * 10.0,                               # 1 N/cm^2 = 10 kPa
                "g/cm2": (force_map_N * 101.9716) / pixel_area_cm2,         # 1 N ~= 101.9716 gf
            }

        except Exception:
            return None

    def _stats_from_pressure_maps(self, maps):
        """Summary numbers for the Static Info table from _compute_pressure_maps()."""

        if maps is None:
            return None

        valid_pixels = maps["valid"]
        relative_pressure = maps["relative"]
        width, height = maps["width"], maps["height"]

        contact_area_cm2 = np.sum(valid_pixels) * maps["pixel_area_cm2"]

        def _nonzero_avg_max(pressure_map):
            values = pressure_map[valid_pixels]
            values = values[values > 0]
            if len(values) > 0:
                return float(np.mean(values)), float(np.max(values))
            return 0.0, 0.0

        avg_kpa, max_kpa = _nonzero_avg_max(maps["kPa"])
        avg_g_cm2, max_g_cm2 = _nonzero_avg_max(maps["g/cm2"])

        # ---- center of pressure deviation from the geometric center ----
        row_indices, col_indices = np.indices(relative_pressure.shape)
        valid_weights = relative_pressure[valid_pixels]
        total_weight = np.sum(valid_weights)

        if total_weight > 0:
            cop_row = np.sum(row_indices[valid_pixels] * valid_weights) / total_weight
            cop_col = np.sum(col_indices[valid_pixels] * valid_weights) / total_weight

            px_per_cm_x = width / maps["mat_width_cm"]
            px_per_cm_y = height / maps["mat_height_cm"]

            cg_variation_x_cm = float((cop_col - width / 2.0) / px_per_cm_x)
            cg_variation_y_cm = float((cop_row - height / 2.0) / px_per_cm_y)
            cg_distance_cm = float(np.sqrt(cg_variation_x_cm ** 2 + cg_variation_y_cm ** 2))
        else:
            cg_variation_x_cm = cg_variation_y_cm = cg_distance_cm = 0.0

        return {
            "contact_area_cm2": contact_area_cm2,
            "total_force_N": maps["total_force_N"],
            "average_pressure(g/cm2)": avg_g_cm2,
            "maximum_pressure(g/cm2)": max_g_cm2,
            "average_pressure(kpa)": avg_kpa,
            "maximum_pressure(kpa)": max_kpa,
            "cg variation (in y direction)": cg_variation_y_cm,
            "cg variation(x direction)": cg_variation_x_cm,
            "distance between cg and center point": cg_distance_cm,
        }

    def _compute_live_pressure_stats(self, image_path, weight_kg):
        """Static Info numbers for one raw frame (used by the Pressure tab's worker)."""

        return self._stats_from_pressure_maps(
            self._compute_pressure_maps(image_path, weight_kg)
        )

    def _lookup_field_value(self, row_dict, column_key):
        """
        Looks up column_key in row_dict, falling back to a case/whitespace
        -insensitive match against the row's actual column names (CSV
        headers vary in casing/spacing between pipeline versions).
        """

        if not row_dict:
            return None

        if column_key in row_dict:
            return row_dict[column_key]

        for key in row_dict:
            if str(key).strip().lower() == column_key.lower():
                return row_dict[key]

        return None

    def _build_frame_info_table(self, parent, pairs_per_row=2):
        """
        Compact Static Info table: label/value pairs laid out
        `pairs_per_row` across, so it takes little height. Only pressure
        rows for the unit chosen in Settings. Returns {key: value_label}.
        """

        table_frame = tb.Frame(parent)
        table_frame.pack(fill="both", expand=True, padx=2, pady=2)

        value_labels = {}

        for index, (display_name, column_key) in enumerate(visible_info_fields()):
            row, pair = divmod(index, pairs_per_row)
            col = pair * 2

            tb.Label(
                table_frame, text=display_name, anchor="w", font=("Segoe UI", 9, "bold")
            ).grid(row=row, column=col, sticky="ew", padx=(4, 6), pady=1)

            value_label = tb.Label(table_frame, text="-", anchor="e", font=("Segoe UI", 9))
            value_label.grid(row=row, column=col + 1, sticky="ew", padx=(6, 14), pady=1)

            value_labels[column_key] = value_label

        for c in range(pairs_per_row * 2):
            table_frame.grid_columnconfigure(c, weight=3 if c % 2 == 0 else 2)

        return value_labels

    def _update_frame_info_table(self, value_labels, row_dict):
        """Fills a table built by _build_frame_info_table from one stats row."""

        for column_key, label in value_labels.items():
            raw_value = self._lookup_field_value(row_dict, column_key)

            if raw_value is None or raw_value == "":
                label.configure(text="-")
                continue

            try:
                label.configure(text=f"{float(raw_value):.2f}")
            except (TypeError, ValueError):
                label.configure(text=str(raw_value))

    # ========================================================
    # HOVER: PRESSURE UNDER THE POINTER (shared)
    # ========================================================

    def _create_hover_tip(self, parent):
        """A small borderless tooltip window, destroyed with `parent`."""

        tip = tk.Toplevel(parent)
        tip.withdraw()
        tip.overrideredirect(True)
        try:
            tip.attributes("-topmost", True)
        except tk.TclError:
            pass

        tip.text = tb.Label(tip, text="", bootstyle="inverse-dark", padding=(8, 4),
                            font=("Segoe UI", 9), justify="left")
        tip.text.pack()
        return tip

    def _bind_pressure_hover(self, label, tip, get_maps, describe):
        """
        Show the pressure at the pointer while hovering `label` (an image
        shown with _show_fitted_image). get_maps() returns the pressure
        maps of the RAW heatmap behind that image; describe() the first
        tooltip line. Annotated images (COP, MAX...) have the same
        geometry as their raw heatmap, so the same position is looked up.
        """

        def on_motion(event):
            info = self._cell_info.get(str(label))

            if not info:
                tip.withdraw()
                return

            disp_w, disp_h = info["disp"]
            fx = (event.x - (label.winfo_width() - disp_w) / 2.0) / disp_w
            fy = (event.y - (label.winfo_height() - disp_h) / 2.0) / disp_h

            if not (0 <= fx < 1 and 0 <= fy < 1):
                tip.withdraw()
                return

            maps = get_maps()
            unit = app_settings.pressure_unit()
            unit_label = app_settings.pressure_unit_label(unit)

            if maps is None:
                text = f"{describe()}\nno pressure data"
            else:
                px = min(int(fx * maps["width"]), maps["width"] - 1)
                py = min(int(fy * maps["height"]), maps["height"] - 1)
                reading = (
                    f"{float(maps[unit][py, px]):.2f} {unit_label}"
                    if maps["valid"][py, px] else f"0 {unit_label} (no contact)"
                )
                text = (
                    f"{describe()}\n{reading}\n"
                    f"at ({fx * maps['mat_width_cm']:.1f}, {fy * maps['mat_height_cm']:.1f}) cm on the mat"
                )

            tip.text.configure(text=text)
            tip.geometry(f"+{event.x_root + 16}+{event.y_root + 12}")
            tip.deiconify()
            tip.lift()

        label.configure(cursor="crosshair")
        label.bind("<Motion>", on_motion, add="+")
        label.bind("<Leave>", lambda e: tip.withdraw(), add="+")

    # ========================================================
    # POSTURAL - MID-FRAME OVERVIEW
    # ========================================================

    def _build_postural_overview_tab(self, parent, postural_path):
        """
        Mid-Frame Overview.

        The three image types (Frame / COP / MAX) use the same square size.
        Each image is fitted to the available width of its eye column, so
        width == height and all six images are identical in size.

        Static information remains above the image area.  The image area is
        vertically scrollable because three full-width square rows cannot
        always fit inside the available window height.
        """

        row_definitions = [
            ("Frame", "frames"),
            ("COP", "cop"),
            ("MAX", "max"),
        ]
        eyes = ("open", "closed")

        folders = {}
        file_lists = {}

        for row_label, keyword in row_definitions:
            for eye in eyes:
                folder = self._find_postural_subfolder(postural_path, keyword, eye)
                folders[(row_label, eye)] = folder
                file_lists[(row_label, eye)] = self._list_images(folder)

        open_count = min(len(file_lists[(rl, "open")]) for rl, _ in row_definitions)
        closed_count = min(len(file_lists[(rl, "closed")]) for rl, _ in row_definitions)

        slider_max = max(min(open_count, closed_count) - 1, 0)
        has_frames = min(open_count, closed_count) > 0

        subject_name, weight_kg = self._extract_subject_weight(postural_path)

        parent.columnconfigure(0, weight=1)
        for r in range(4):
            parent.rowconfigure(r, weight=0)
        parent.rowconfigure(4, weight=1)

        # ---------------- row 0: slider ----------------

        slider_frame = tb.Frame(parent)
        slider_frame.grid(row=0, column=0, sticky="ew", padx=5, pady=(5, 2))
        slider_frame.columnconfigure(1, weight=1)

        tb.Label(slider_frame, text="Frame index:").grid(
            row=0, column=0, padx=(0, 8)
        )
        frame_value_label = tb.Label(
            slider_frame, text="0", width=10, anchor="center"
        )

        # ---------------- row 1: show toggles ----------------

        toggles = tb.Frame(parent)
        toggles.grid(row=1, column=0, sticky="ew", padx=5, pady=(2, 6))

        tb.Label(
            toggles, text="Show:", bootstyle="secondary"
        ).pack(side="left", padx=(0, 10))

        show_vars = {}
        for name in ("Frame", "COP", "MAX", "Static Info"):
            show_vars[name] = tk.BooleanVar(value=True)
            tb.Checkbutton(
                toggles,
                text=name,
                variable=show_vars[name],
                bootstyle="info-round-toggle",
            ).pack(side="left", padx=(0, 16))

        tb.Label(
            toggles,
            text="Hover an image to read the pressure at that point.",
            bootstyle="secondary",
            font=("Segoe UI", 8),
        ).pack(side="right")

        # ---------------- row 2: static info ----------------

        info_area = tb.Frame(parent)
        info_area.grid(row=2, column=0, sticky="ew", padx=0, pady=(0, 4))
        info_area.columnconfigure(0, weight=1, uniform="eye")
        info_area.columnconfigure(1, weight=1, uniform="eye")

        info_labels = {}
        for column, eye in enumerate(eyes):
            card = tb.Labelframe(
                info_area,
                text=f"  Static Info - Eyes {'Open' if eye == 'open' else 'Closed'}  ",
                bootstyle="info",
                padding=(6, 2),
            )
            card.grid(row=0, column=column, sticky="nsew", padx=5)
            info_labels[eye] = self._build_frame_info_table(card)

        # ---------------- row 3: column headers ----------------

        headers = tb.Frame(parent)
        headers.grid(row=3, column=0, sticky="ew")
        headers.columnconfigure(0, weight=1, uniform="eye")
        headers.columnconfigure(1, weight=1, uniform="eye")

        for column, text in enumerate(("Eyes Open", "Eyes Closed")):
            tb.Label(
                headers,
                text=text,
                font=("Segoe UI", 11, "bold"),
                bootstyle="info",
                anchor="center",
            ).grid(row=0, column=column, sticky="ew")

        # ---------------- row 4: square images + vertical scroll ----------------

        image_container = tb.Frame(parent)
        image_container.grid(row=4, column=0, sticky="nsew")
        image_container.columnconfigure(0, weight=1)
        image_container.rowconfigure(0, weight=1)

        image_canvas = tk.Canvas(
            image_container,
            highlightthickness=0,
            borderwidth=0,
            background=theme_manager.palette().get("bg", "#222222"),
            yscrollincrement=20,
        )
        image_canvas.grid(row=0, column=0, sticky="nsew")

        image_scrollbar = tb.Scrollbar(
            image_container,
            orient="vertical",
            command=image_canvas.yview,
            bootstyle="info-round",
        )
        image_scrollbar.grid(row=0, column=1, sticky="ns")

        image_canvas.configure(yscrollcommand=image_scrollbar.set)

        images_area = tb.Frame(image_canvas)
        images_window = image_canvas.create_window(
            (0, 0),
            window=images_area,
            anchor="nw",
        )

        # The inner frame always has the exact width of the canvas.
        # This makes each eye column width predictable.
        def sync_canvas_width(event=None):
            try:
                image_canvas.itemconfigure(
                    images_window,
                    width=image_canvas.winfo_width(),
                )
            except tk.TclError:
                pass

        image_canvas.bind("<Configure>", sync_canvas_width, add="+")
        images_area.bind(
            "<Configure>",
            lambda e: image_canvas.configure(
                scrollregion=image_canvas.bbox("all")
            ),
            add="+",
        )

        images_area.columnconfigure(0, weight=1, uniform="eye")
        images_area.columnconfigure(1, weight=1, uniform="eye")

        cards = {}
        image_labels = {}

        for row_index, (row_label, _keyword) in enumerate(row_definitions):
            for column, eye in enumerate(eyes):
                card = tb.Labelframe(
                    images_area,
                    text=f"  {row_label}  ",
                    bootstyle="info",
                    padding=4,
                )
                card.grid(
                    row=row_index,
                    column=column,
                    sticky="nsew",
                    padx=5,
                    pady=5,
                )

                # This label will be resized to a square whose side equals
                # the available width of the card.
                label = tb.Label(
                    card,
                    anchor="center",
                    cursor="crosshair",
                )
                label.pack(fill="both", expand=True)

                cards[(row_label, eye)] = card
                image_labels[(row_label, eye)] = label

        state = {
            "index": slider_max // 2,
            "stats_for": None,
            "resize_job": None,
        }

        # small cache of full pressure maps for the frames on screen
        map_cache = {}

        def pressure_maps(eye, idx):
            files = file_lists[("Frame", eye)]
            if not files:
                return None

            path = os.path.join(
                folders[("Frame", eye)],
                files[min(idx, len(files) - 1)],
            )

            if path not in map_cache:
                if len(map_cache) >= 12:
                    map_cache.pop(next(iter(map_cache)))
                map_cache[path] = self._compute_pressure_maps(
                    path, weight_kg
                )

            return map_cache[path]

        # ---------------- layout + rendering ----------------

        def visible_rows():
            return [
                rl for rl, _ in row_definitions
                if show_vars[rl].get()
            ]

        def image_box():
            """
            Return one common square size for every visible image.

            The size is based ONLY on the available width of one eye column.
            Therefore every image is square and every image has exactly the
            same width and height.
            """
            images_area.update_idletasks()
            image_canvas.update_idletasks()

            canvas_width = image_canvas.winfo_width()

            if canvas_width < 100:
                return None

            # Two equal eye columns.
            # Account for both card padx values, border and inner padding.
            cell_width = (canvas_width / 2.0) - 16

            square_size = max(int(cell_width), 80)

            return square_size, square_size

        def apply_layout():
            rows = visible_rows()

            for row_index, (row_label, _k) in enumerate(row_definitions):
                shown = row_label in rows

                # Rows themselves are sized by the square image renderer.
                images_area.rowconfigure(
                    row_index,
                    weight=0,
                    minsize=20 if shown else 0,
                )

                for eye in eyes:
                    if shown:
                        cards[(row_label, eye)].grid()
                    else:
                        cards[(row_label, eye)].grid_remove()

            if show_vars["Static Info"].get():
                info_area.grid()
            else:
                info_area.grid_remove()

            images_area.update_idletasks()
            image_canvas.configure(
                scrollregion=image_canvas.bbox("all")
            )

        def render_images():
            box = image_box()
            idx = state["index"]

            if box is None:
                return

            square_size = box[0]

            # Give every visible row exactly enough height for the square
            # image. Do this at the GRID row level rather than configuring
            # the Labelframe height; otherwise Tkinter's geometry propagation
            # can ignore the requested card height.
            for row_index, (row_label, _k) in enumerate(row_definitions):
                if row_label in visible_rows():
                    # square image + title/padding/border
                    images_area.rowconfigure(
                        row_index,
                        weight=0,
                        minsize=square_size + 42,
                    )
                else:
                    images_area.rowconfigure(
                        row_index,
                        weight=0,
                        minsize=0,
                    )

            images_area.update_idletasks()

            for row_label in visible_rows():
                for eye in eyes:
                    files = file_lists[(row_label, eye)]

                    path = (
                        os.path.join(
                            folders[(row_label, eye)],
                            files[min(idx, len(files) - 1)],
                        )
                        if files
                        else None
                    )

                    self._show_fitted_image(
                        image_labels[(row_label, eye)],
                        path,
                        box,
                    )

                    # Keep exactly the frame currently displayed in the
                    # overview so PDF export uses the user's selected frame.
                    report_key = {
                        "Frame": "normal",
                        "COP": "cop",
                        "MAX": "max",
                    }.get(row_label, row_label.lower())

                    self._postural_report_frame_paths[
                        (report_key, eye)
                    ] = path

            images_area.update_idletasks()
            image_canvas.configure(
                scrollregion=image_canvas.bbox("all")
            )

        def render_stats():
            if not show_vars["Static Info"].get():
                return

            idx = state["index"]

            if state["stats_for"] == idx:
                return

            state["stats_for"] = idx

            for eye in eyes:
                stats = self._stats_from_pressure_maps(
                    pressure_maps(eye, idx)
                )

                if stats is not None:
                    stats["subject"] = subject_name
                    stats["weight_kg"] = weight_kg

                self._update_frame_info_table(
                    info_labels[eye],
                    stats,
                )

                self._postural_static_report_stats[eye] = (
                    stats.copy() if stats else None
                )

        def show_frame(idx):
            state["index"] = idx
            frame_value_label.configure(
                text=f"{idx} / {slider_max}"
            )
            render_images()
            render_stats()

        def on_toggle(*_args):
            apply_layout()

            if has_frames:
                parent.after_idle(
                    lambda: (
                        render_images(),
                        render_stats(),
                    )
                )

        for var in show_vars.values():
            var.trace_add("write", on_toggle)

        def on_area_resize(event=None):
            if state["resize_job"] is not None:
                try:
                    parent.after_cancel(state["resize_job"])
                except Exception:
                    pass

            state["resize_job"] = parent.after(
                120,
                lambda: has_frames and render_images(),
            )

        image_canvas.bind(
            "<Configure>",
            on_area_resize,
            add="+",
        )

        # ---------------- mouse wheel scrolling ----------------
        #
        # The mouse is normally over a Label/Labelframe containing the image,
        # not directly over the Canvas. A Canvas-only <MouseWheel> binding
        # therefore does not fire. Keep a small "mouse is inside image area"
        # state and bind the wheel at the toplevel level while it is active.
        scroll_state = {"inside": False}

        def set_scroll_inside(_event=None):
            scroll_state["inside"] = True

        def set_scroll_outside(_event=None):
            scroll_state["inside"] = False

        def on_mousewheel(event):
            if not scroll_state["inside"]:
                return

            # Windows: event.delta is normally +/-120 per wheel notch.
            # Linux/X11 is handled by Button-4 / Button-5 below.
            try:
                delta = int(event.delta)
                if delta:
                    steps = max(1, min(5, abs(delta) // 120))
                    image_canvas.yview_scroll(
                        -steps if delta > 0 else steps,
                        "units",
                    )
            except Exception:
                pass

        def on_scroll_up(event):
            if scroll_state["inside"]:
                image_canvas.yview_scroll(-3, "units")

        def on_scroll_down(event):
            if scroll_state["inside"]:
                image_canvas.yview_scroll(3, "units")

        # Enter/Leave is installed on the image-area widgets too, so moving
        # over an image keeps scrolling active.
        image_scroll_widgets = [
            image_canvas,
            images_area,
            *cards.values(),
            *image_labels.values(),
        ]

        for widget in image_scroll_widgets:
            widget.bind("<Enter>", set_scroll_inside, add="+")
            widget.bind("<Leave>", set_scroll_outside, add="+")
            widget.bind("<MouseWheel>", on_mousewheel, add="+")
            widget.bind("<Button-4>", on_scroll_up, add="+")
            widget.bind("<Button-5>", on_scroll_down, add="+")

        # Also bind the containing toplevel. The active-state check prevents
        # the wheel from affecting other parts of the application.
        overview_toplevel = parent.winfo_toplevel()
        overview_toplevel.bind("<MouseWheel>", on_mousewheel, add="+")
        overview_toplevel.bind("<Button-4>", on_scroll_up, add="+")
        overview_toplevel.bind("<Button-5>", on_scroll_down, add="+")

        # ---------------- hover: pressure at the pointer ----------------

        tip = self._create_hover_tip(parent)

        for (row_label, eye), label in image_labels.items():
            self._bind_pressure_hover(
                label,
                tip,
                get_maps=lambda ey=eye: pressure_maps(
                    ey,
                    state["index"],
                ),
                describe=lambda r=row_label, ey=eye: (
                    f"Eyes {'Open' if ey == 'open' else 'Closed'} "
                    f"· {r} · frame {state['index']}"
                ),
            )

        # ---------------- start ----------------

        apply_layout()

        if not has_frames:
            tb.Label(
                slider_frame,
                text="No frame images found for this timestamp.",
                bootstyle="warning",
            ).grid(
                row=0,
                column=1,
                sticky="w",
            )
            return

        slider = tb.Scale(
            slider_frame,
            from_=0,
            to=max(slider_max, 1),
            orient="horizontal",
            command=lambda value: show_frame(
                min(round(float(value)), slider_max)
            ),
            bootstyle="info",
        )
        slider.grid(
            row=0,
            column=1,
            sticky="ew",
        )

        frame_value_label.grid(
            row=0,
            column=2,
            padx=(8, 0),
        )

        slider.set(state["index"])

        parent.after_idle(
            lambda: show_frame(state["index"])
        )

    def _show_fitted_image(self, label, image_path, box):
        """
        Show image_path in `label`, scaled (aspect kept) to fit box=(w, h);
        remembers the displayed size so hover can map the pointer back to
        image pixels. box=None -> a default size until the layout exists.
        """

        key = str(label)

        if not image_path or not os.path.isfile(image_path):
            label.configure(image="", text="Image not found.")
            self._cell_info.pop(key, None)
            return

        if not _PIL_AVAILABLE:
            label.configure(image="", text="PIL/Pillow is not available.")
            return

        try:
            original = Image.open(image_path).convert("RGB")
            fitted = ImageOps.contain(original, box or (280, 280), method=Image.Resampling.LANCZOS)
            photo = ImageTk.PhotoImage(fitted)
            self._retrieval_images[f"cell_{key}"] = photo
            label.configure(image=photo, text="")
            self._cell_info[key] = {"disp": fitted.size, "orig": original.size}
        except Exception as e:
            label.configure(image="", text=f"Could not load image:\n{e}")
            self._cell_info.pop(key, None)

    # ========================================================
    # POSTURAL - PRESSURE
    # ========================================================

    def _draw_pressure_curve(
        self, ax, x_values, open_y, closed_y, show_lines, show_points, title, unit_label
    ):
        """
        Clears and redraws one pressure-vs-frame-index axis with two
        series (Eyes Open in the accent color, Eyes Closed in a
        contrasting color). Lines and Points toggle independently.
        """

        ax.clear()

        pal = theme_manager.palette()

        if x_values is None or len(x_values) == 0:
            ax.text(0.5, 0.5, "No data available.", ha="center", va="center", transform=ax.transAxes)
            theme_manager.style_axes(ax, pal)
            return

        # one legend entry per series even when Lines and Points are both on
        line_label = show_lines
        point_label = show_points and not show_lines

        open_color = pal["accent"]
        closed_color = pal["contrast"]

        if show_lines:
            ax.plot(x_values, open_y, color=open_color, linewidth=1, label="Eyes Open" if line_label else None)
            ax.plot(x_values, closed_y, color=closed_color, linewidth=1, label="Eyes Closed" if line_label else None)

        if show_points:
            ax.scatter(x_values, open_y, color=open_color, s=10, label="Eyes Open" if point_label else None)
            ax.scatter(x_values, closed_y, color=closed_color, s=10, label="Eyes Closed" if point_label else None)

        ax.set_xlabel("Frame index")
        ax.set_ylabel(f"Pressure ({unit_label})")
        ax.set_title(title)

        if show_lines or show_points:
            ax.legend(loc="upper right", fontsize=8)

        ax.grid(True, linestyle="--", alpha=0.25, color=pal["grid"])
        theme_manager.style_axes(ax, pal)

    def _build_postural_pressure_tab(self, parent, postural_path):
        """
        Maximum and Average pressure per frame (Eyes Open vs Eyes Closed),
        computed from every raw heatmap frame with the same math as the
        Static Info table. The computation runs on a worker thread with a
        progress bar; results (both units) are cached per session so
        re-opening the session or switching units is instant.
        """

        if not _PLOTTING_AVAILABLE:
            tb.Label(
                parent,
                text="matplotlib/scipy are not installed.\n(pip install matplotlib scipy)",
                bootstyle="warning", anchor="center", justify="center"
            ).pack(fill="both", expand=True, pady=20)
            return

        if not _CV2_AVAILABLE or not _NUMPY_AVAILABLE:
            tb.Label(
                parent,
                text="opencv-python/numpy are not installed.\n(pip install opencv-python numpy)",
                bootstyle="warning", anchor="center", justify="center"
            ).pack(fill="both", expand=True, pady=20)
            return

        subject_name, weight_kg = self._extract_subject_weight(postural_path)

        open_folder = self._find_postural_subfolder(postural_path, "frames", "open")
        closed_folder = self._find_postural_subfolder(postural_path, "frames", "closed")

        open_files = self._list_images(open_folder)
        closed_files = self._list_images(closed_folder)

        frame_count = min(len(open_files), len(closed_files))

        if frame_count == 0 or weight_kg is None:
            tb.Label(
                parent,
                text=(
                    "Not enough data to compute pressure curves\n"
                    "(missing frame images or subject weight)."
                ),
                anchor="center", justify="center", bootstyle="warning", font=("Segoe UI", 10)
            ).pack(fill="both", expand=True, pady=20)
            return

        cache_key = (os.path.abspath(postural_path), frame_count, weight_kg)

        if cache_key in self._pressure_cache:
            self._build_postural_pressure_plots(parent, self._pressure_cache[cache_key])
            return

        # ---------------- "please wait" placeholder ----------------

        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)

        loading_frame = tb.Frame(parent)
        loading_frame.grid(row=0, column=0, sticky="nsew")
        loading_frame.columnconfigure(0, weight=1)
        loading_frame.rowconfigure(0, weight=1)
        loading_frame.rowconfigure(5, weight=1)

        tb.Label(
            loading_frame,
            text=f"Computing pressure curves for {frame_count} frames per eye...",
            anchor="center", justify="center", bootstyle="info", font=("Segoe UI", 11, "bold")
        ).grid(row=1, column=0)

        tb.Label(
            loading_frame,
            text="Please wait - the rest of the app stays usable meanwhile.",
            anchor="center", justify="center", bootstyle="secondary", font=("Segoe UI", 9)
        ).grid(row=2, column=0, pady=(4, 12))

        progress = tb.Progressbar(
            loading_frame, mode="determinate", maximum=frame_count,
            length=320, bootstyle="info-striped"
        )
        progress.grid(row=3, column=0, pady=(0, 6))

        progress_text = tb.Label(
            loading_frame, text=f"0 / {frame_count}", bootstyle="secondary", font=("Segoe UI", 9)
        )
        progress_text.grid(row=4, column=0, sticky="n")

        # ---------------- background computation ----------------
        #
        # The worker ONLY reads files and does numpy/opencv math, writing
        # into `job`. It never touches Tk; the main thread polls `job`.

        job = {"done": 0, "result": None, "error": None, "cancel": False}

        def compute_in_background():
            try:
                series = {
                    eye: {
                        stat: {unit: np.full(frame_count, np.nan) for unit in app_settings.PRESSURE_UNITS}
                        for stat in ("avg", "max")
                    }
                    for eye in ("open", "closed")
                }

                keys = {
                    ("avg", "kPa"): "average_pressure(kpa)",
                    ("max", "kPa"): "maximum_pressure(kpa)",
                    ("avg", "g/cm2"): "average_pressure(g/cm2)",
                    ("max", "g/cm2"): "maximum_pressure(g/cm2)",
                }

                for i in range(frame_count):

                    if job["cancel"]:
                        return

                    for eye, folder, files in (
                        ("open", open_folder, open_files),
                        ("closed", closed_folder, closed_files),
                    ):
                        stats = self._compute_live_pressure_stats(
                            os.path.join(folder, files[i]), weight_kg
                        )
                        if stats is None:
                            continue
                        for (stat, unit), key in keys.items():
                            series[eye][stat][unit][i] = stats[key]

                    job["done"] = i + 1

                job["result"] = {"x": np.arange(frame_count), "series": series}

            except Exception as e:
                job["error"] = str(e)

        def poll():
            try:
                if not loading_frame.winfo_exists():
                    job["cancel"] = True
                    return
            except Exception:
                job["cancel"] = True
                return

            progress.configure(value=job["done"])
            progress_text.configure(text=f"{job['done']} / {frame_count}")

            if job["error"] is not None:
                loading_frame.destroy()
                tb.Label(
                    parent, text=f"Could not compute pressure curves:\n{job['error']}",
                    anchor="center", justify="center", bootstyle="danger"
                ).grid(row=0, column=0, sticky="nsew")
                return

            if job["result"] is None:
                parent.after(100, poll)
                return

            self._pressure_cache[cache_key] = job["result"]
            loading_frame.destroy()
            self._build_postural_pressure_plots(parent, job["result"])

        threading.Thread(target=compute_in_background, daemon=True).start()
        parent.after(100, poll)

    def _build_postural_pressure_plots(self, parent, data):
        """
        Controls row + the Maximum and Average pressure plots, in the
        pressure unit chosen in Settings. Default view: x from 0 to the
        last frame, y from 0 to 1.5 x the largest value in that plot.
        """

        unit = app_settings.pressure_unit()
        unit_label = app_settings.pressure_unit_label(unit)

        x_values = data["x"]
        series = data["series"]

        plots = {
            "max": {
                "open": series["open"]["max"][unit],
                "closed": series["closed"]["max"][unit],
                "title": f"Maximum Pressure ({unit_label})",
            },
            "avg": {
                "open": series["open"]["avg"][unit],
                "closed": series["closed"]["avg"][unit],
                "title": f"Average Pressure ({unit_label})",
            },
        }

        def default_limits(open_y, closed_y):
            x_hi = max(len(x_values), 1)          # 0 .. number of images
            both = np.concatenate([np.asarray(open_y, float), np.asarray(closed_y, float)])
            y_max = np.nanmax(both) if np.any(np.isfinite(both)) else 0.0
            if not np.isfinite(y_max) or y_max <= 0:
                y_max = 1.0
            return (0, x_hi), (0, 1.5 * y_max)

        for plot in plots.values():
            plot["limits"] = default_limits(plot["open"], plot["closed"])

        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=0)
        parent.rowconfigure(1, weight=1)

        # ---------------- controls row ----------------

        _toolbar, controls, view_controls = plot_tools.make_toolbar(parent)

        show_lines = tk.BooleanVar(value=False)
        show_points = tk.BooleanVar(value=True)

        tb.Checkbutton(
            controls, text="Lines", variable=show_lines, bootstyle="info-round-toggle"
        ).pack(side="left", padx=(0, 16))

        tb.Checkbutton(
            controls, text="Points", variable=show_points, bootstyle="info-round-toggle"
        ).pack(side="left", padx=(0, 16))

        # ---------------- plots ----------------

        plots_frame = tb.Frame(parent)
        plots_frame.grid(row=1, column=0, sticky="nsew")
        plots_frame.columnconfigure(0, weight=1)
        plots_frame.columnconfigure(1, weight=1)
        plots_frame.rowconfigure(0, weight=1)

        for column, key in enumerate(("max", "avg")):
            plot = plots[key]

            card = tb.Labelframe(plots_frame, text=f"  {plot['title']}  ", bootstyle="info", padding=8)
            card.grid(row=0, column=column, sticky="nsew", padx=(0, 5) if column == 0 else (5, 0))

            # small requested size: the canvas grows/shrinks to fit its
            # panel instead of being cropped by it
            figure = Figure(figsize=(3, 3), dpi=100)
            plot["figure"] = figure
            plot["ax"] = figure.add_subplot(111)
            plot["canvas"] = plot_tools.embed_figure(figure, card)
            plot["view_ready"] = False
            # Reuse the exact figures already plotted in the Pressure tab
            # when the user exports a PDF. Do not calculate pressure again.
            self._postural_pressure_report_figures[key] = figure

        hover_state = {"frame": None}

        def redraw(*_args):
            # keeps the user's zoom/pan across toggles and theme changes;
            # the very first draw uses the default limits
            for plot in plots.values():
                ax = plot["ax"]
                old_ylim = ax.get_ylim()

                self._draw_pressure_curve(
                    ax, x_values, plot["open"], plot["closed"],
                    show_lines.get(), show_points.get(), plot["title"], unit_label
                )

                if plot["view_ready"]:
                    ax.set_xlim(plot["limits"][0])      # frame axis never moves
                    ax.set_ylim(old_ylim)
                else:
                    ax.set_xlim(plot["limits"][0])
                    ax.set_ylim(plot["limits"][1])
                    plot["view_ready"] = True

                # frame cursor line (hidden until hovered)
                plot["cursor"] = ax.axvline(
                    hover_state["frame"] if hover_state["frame"] is not None else 0,
                    color=theme_manager.palette()["fg"], alpha=0.55, linewidth=1.2, linestyle="--",
                    visible=hover_state["frame"] is not None,
                )

                theme_manager.style_figure(plot["figure"], plot["canvas"])
                plot["canvas"].draw_idle()

        def reset_view():
            for plot in plots.values():
                plot["ax"].set_xlim(plot["limits"][0])
                plot["ax"].set_ylim(plot["limits"][1])
                plot["canvas"].draw_idle()

        # x (frame) axis is fixed at 0 .. number of images, so Lock Zoom
        # would have nothing to link here and is left out.
        zoom_factor_var, _lock_unused = plot_tools.build_view_controls(
            view_controls, reset_view, owner=plots_frame, show_lock=False
        )

        # scroll-zoom / drag-pan ONLY the pressure (y) axis; never wider
        # than the default 0 .. 1.5 x max range
        for key in ("max", "avg"):
            plot_tools.attach_zoom_pan(
                plots[key]["canvas"],
                lambda k=key: plots[k]["ax"],
                zoom_factor_var,
                axes="y",
                get_bounds=lambda k=key: {"y": plots[k]["limits"][1]},
            )

        # ---------------- hover: values at the frame under the pointer ----------------
        #
        # Snaps to the nearest frame; the tooltip shows that frame's max and
        # avg pressure for both eyes, and a dotted line marks the frame on
        # BOTH plots so they can be compared at the same moment.

        tip = self._create_hover_tip(parent)
        frame_count = len(x_values)

        def fmt(value):
            return "n/a" if value is None or not np.isfinite(value) else f"{value:.2f}"

        def set_cursor(frame):
            hover_state["frame"] = frame
            for plot in plots.values():
                line = plot.get("cursor")
                if line is None:
                    continue
                if frame is None:
                    line.set_visible(False)
                else:
                    line.set_xdata([frame, frame])
                    line.set_visible(True)
                plot["canvas"].draw_idle()

        def hide(event=None):
            tip.withdraw()
            if hover_state["frame"] is not None:
                set_cursor(None)

        def on_motion(event, plot):
            if event.inaxes is not plot["ax"] or event.xdata is None or frame_count == 0:
                hide()
                return

            frame = int(round(event.xdata))
            if frame < 0 or frame >= frame_count:
                hide()
                return

            if frame != hover_state["frame"]:
                set_cursor(frame)

            eyes_open = (plots["max"]["open"][frame], plots["avg"]["open"][frame])
            eyes_closed = (plots["max"]["closed"][frame], plots["avg"]["closed"][frame])

            tip.text.configure(text=(
                f"Frame {frame}\n"
                f"Eyes Open     max {fmt(eyes_open[0])}   avg {fmt(eyes_open[1])} {unit_label}\n"
                f"Eyes Closed   max {fmt(eyes_closed[0])}   avg {fmt(eyes_closed[1])} {unit_label}"
            ))

            widget = plot["canvas"].get_tk_widget()
            # matplotlib's y is measured from the bottom of the canvas
            x_root = widget.winfo_rootx() + int(event.x)
            y_root = widget.winfo_rooty() + widget.winfo_height() - int(event.y)
            tip.geometry(f"+{x_root + 16}+{y_root + 12}")
            tip.deiconify()
            tip.lift()

        for plot in plots.values():
            plot["canvas"].mpl_connect("motion_notify_event", lambda e, p=plot: on_motion(e, p))
            plot["canvas"].mpl_connect("figure_leave_event", hide)
            plot["canvas"].get_tk_widget().bind("<Leave>", hide, add="+")

        show_lines.trace_add("write", redraw)
        show_points.trace_add("write", redraw)

        # redraw in the new colors when the theme / white-plots switch changes
        theme_manager.subscribe(redraw, owner=plots_frame)

        redraw()

    # ========================================================
    # POSTURAL - CG VARIATION
    # ========================================================

    def _read_deviation_csv(self, csv_path):
        """
        Reads the Deviation_x_mm / Deviation_y_mm columns from a CG
        variation CSV. Returns {"x": np.array, "y": np.array}, or None if
        the file is missing or unreadable.
        """

        if not os.path.isfile(csv_path):
            return None

        dev_x_values = []
        dev_y_values = []

        try:
            with open(csv_path, mode="r", newline="") as csv_file:
                for row in csv.DictReader(csv_file):
                    try:
                        dev_x_values.append(float(row["Deviation_x_mm"]))
                        dev_y_values.append(float(row["Deviation_y_mm"]))
                    except (KeyError, ValueError, TypeError):
                        continue
        except Exception:
            return None

        return {
            "x": np.array(dev_x_values),
            "y": np.array(dev_y_values)
        }

    def _trim_deviation(self, dev_x, dev_y):
        """
        Drops the first/last 2 samples (startup/settling frames) when
        there's enough data. Shared by the main trace and the Advanced
        View panels so they all show exactly the same samples.
        """

        if dev_x is None or dev_y is None:
            return np.array([]), np.array([])

        if len(dev_x) > 4:
            return dev_x[2:-2], dev_y[2:-2]

        return dev_x, dev_y

    def _draw_cg_variation(
        self, ax, dev_x, dev_y, show_convex, show_lines, show_points, Open=True,
        show_title=True, show_legend=True
    ):
        """
        Clears and redraws one CG-deviation axis with any combination of
        Convex Hull / Lines / Points. Title and legend are hidden in
        Advanced View where space is tight.
        """

        ax.clear()

        pal = theme_manager.palette()

        if dev_x is None or len(dev_x) == 0:
            ax.text(0.5, 0.5, "No data available.", ha="center", va="center", transform=ax.transAxes)
            theme_manager.style_axes(ax, pal)
            return

        trimmed_x, trimmed_y = self._trim_deviation(dev_x, dev_y)

        if len(trimmed_x) == 0:
            ax.text(0.5, 0.5, "Not enough data points.", ha="center", va="center", transform=ax.transAxes)
            theme_manager.style_axes(ax, pal)
            return

        trace_color = pal["accent"]

        if show_convex:

            hull_points = np.column_stack((trimmed_x, trimmed_y))

            if len(hull_points) >= 3:
                try:
                    hull = ConvexHull(hull_points)
                    ax.add_patch(
                        MplPolygon(
                            hull_points[hull.vertices],
                            closed=True,
                            facecolor=trace_color,
                            edgecolor=trace_color,
                            alpha=0.15,
                            linewidth=1,
                            label="Sway area (convex hull)"
                        )
                    )
                except Exception:
                    pass

        if show_lines:
            ax.plot(trimmed_x, trimmed_y, color=trace_color, linewidth=1, label="CG deviation path")

        if show_points:
            ax.scatter(trimmed_x, trimmed_y, color=trace_color, s=10, label="CG deviation")

        ax.scatter([0], [0], color=pal["fg"], marker="x", s=100, label="Frame center")

        max_deviation = max(np.max(np.abs(trimmed_x)), np.max(np.abs(trimmed_y)))

        if max_deviation == 0:
            max_deviation = 10  # keep the window from being zero-sized

        plot_limit = max_deviation * 1.15

        ax.set_xlim(-plot_limit, plot_limit)
        ax.set_ylim(-plot_limit, plot_limit)
        ax.invert_yaxis()  # image y-axis grows downward

        ax.axhline(0, color=pal["muted"], linewidth=0.7)
        ax.axvline(0, color=pal["muted"], linewidth=0.7)

        ax.set_xlabel("Deviation X (mm)")
        ax.set_ylabel("Deviation Y (mm)")

        if show_title:
            ax.set_title("Open Eyes CG Deviation Locus" if Open else "Closed Eyes CG Deviation Locus")

        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle="--", alpha=0.25, color=pal["grid"])

        if show_legend:
            ax.legend(loc="upper right", fontsize=8)

        theme_manager.style_axes(ax, pal)

    def _draw_advanced_side_panels(self, right_ax, bottom_ax, dev_x, dev_y):
        """
        Advanced View side panels:
          right  - time vs Antero-Posterior (Y) deviation
          bottom - Medio-Lateral (X) deviation vs time
        "Time" is the sample (frame) index; same trimmed samples as the
        main plot.
        """

        trimmed_x, trimmed_y = self._trim_deviation(dev_x, dev_y)
        sample_index = np.arange(len(trimmed_x))

        pal = theme_manager.palette()

        right_ax.clear()
        if len(trimmed_y) > 0:
            right_ax.plot(sample_index, trimmed_y, color=pal["accent"], linewidth=1)
            right_ax.invert_yaxis()  # same sense as the main plot's inverted y
        else:
            right_ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=right_ax.transAxes, fontsize=7)
        right_ax.axhline(0, color=pal["muted"], linewidth=0.7)
        right_ax.set_xlabel("Time (samples)", fontsize=8)
        right_ax.set_ylabel("Antero-Posterior (mm)", fontsize=8)
        right_ax.set_title("A-P vs Time", fontsize=9)
        right_ax.tick_params(labelsize=7)

        bottom_ax.clear()
        if len(trimmed_x) > 0:
            bottom_ax.plot(trimmed_x, sample_index, color=pal["accent"], linewidth=1)
            bottom_ax.invert_yaxis()
        else:
            bottom_ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=bottom_ax.transAxes, fontsize=7)
        bottom_ax.axvline(0, color=pal["muted"], linewidth=0.7)
        bottom_ax.set_xlabel("Medio-Lateral (mm)", fontsize=8)
        bottom_ax.set_ylabel("Time (samples)", fontsize=8)
        bottom_ax.set_title("M-L vs Time", fontsize=9)
        bottom_ax.tick_params(labelsize=7)

        theme_manager.style_axes(right_ax, pal)
        theme_manager.style_axes(bottom_ax, pal)

    def _build_postural_cg_tab(self, parent, postural_path):
        """
        Interactive CG-deviation plots (Eyes Open / Eyes Closed) from the
        Deviation_x_mm / Deviation_y_mm columns of the CG variation CSVs.
        Convex Hull / Lines / Points combine freely. Scroll to zoom, drag
        to pan, Lock Zoom, Reset, White plots.
        """

        if not _PLOTTING_AVAILABLE:
            tb.Label(
                parent,
                text="matplotlib/scipy are not installed.\n(pip install matplotlib scipy)",
                bootstyle="warning", anchor="center", justify="center"
            ).pack(fill="both", expand=True, pady=20)
            return

        open_csv = os.path.join(postural_path, "Eyes_open_CG_variation_csv.csv")
        close_csv = os.path.join(postural_path, "Eyes_close_CG_variation_csv.csv")

        open_dev = self._read_deviation_csv(open_csv)
        close_dev = self._read_deviation_csv(close_csv)

        missing = [p for p, d in ((open_csv, open_dev), (close_csv, close_dev)) if d is None]

        if missing:
            tb.Label(
                parent,
                text="CG variation CSV(s) not found:\n\n" + "\n".join(missing),
                anchor="center", justify="center", bootstyle="warning", font=("Segoe UI", 10)
            ).pack(fill="both", expand=True, pady=20)
            return

        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=0)
        parent.rowconfigure(1, weight=1)

        # ---------------- controls row ----------------

        _toolbar, controls, view_controls = plot_tools.make_toolbar(parent)

        show_convex = tk.BooleanVar(value=True)
        show_lines = tk.BooleanVar(value=False)
        show_points = tk.BooleanVar(value=True)
        advanced_view = tk.BooleanVar(value=False)

        for text, var, style in (
            ("Convex Hull", show_convex, "info-round-toggle"),
            ("Lines", show_lines, "info-round-toggle"),
            ("Points", show_points, "info-round-toggle"),
            ("Advanced View", advanced_view, "info-round-toggle"),
        ):
            tb.Checkbutton(controls, text=text, variable=var, bootstyle=style).pack(
                side="left", padx=(0, 16)
            )

        # ---------------- plots ----------------

        plots_frame = tb.Frame(parent)
        plots_frame.grid(row=1, column=0, sticky="nsew")
        plots_frame.columnconfigure(0, weight=1)
        plots_frame.columnconfigure(1, weight=1)
        plots_frame.rowconfigure(0, weight=1)
        plots_frame.rowconfigure(1, weight=1)

        sides = {}

        for column, (side, title, dev, is_open) in enumerate((
            ("open", "Eyes Open - CG Variation", open_dev, True),
            ("close", "Eyes Closed - CG Variation", close_dev, False),
        )):
            card = tb.Labelframe(
                plots_frame,
                text=f"  {title}  ",
                bootstyle="info",
                padding=8,
            )
            card.grid(
                row=0,
                column=column,
                rowspan=2,
                sticky="nsew",
                padx=(0, 5) if column == 0 else (5, 0),
            )

            figure = Figure(figsize=(3, 3), dpi=100)
            canvas = plot_tools.embed_figure(figure, card)

            # The PDF exporter references these exact figures.  Therefore
            # Advanced View and all Convex Hull / Lines / Points settings
            # are reflected automatically in the printed report.
            self._postural_cg_report_figures[side] = figure

            sides[side] = {
                "figure": figure,
                "canvas": canvas,
                "dev": dev,
                "is_open": is_open,
                "ax": None,
                "advanced_ax_right": None,
                "advanced_ax_bottom": None,
                "view_ready": False,
            }

        def redraw(*_args):
            is_advanced = advanced_view.get()

            for side in sides.values():
                old_ax = side["ax"]
                old_xlim = old_ax.get_xlim() if old_ax is not None else None
                old_ylim = old_ax.get_ylim() if old_ax is not None else None

                figure = side["figure"]
                figure.clf()

                if is_advanced:
                    # Advanced layout:
                    #   +----------------+----------------+
                    #   |                | A-P vs Time    |
                    #   |  CG locus      |                |
                    #   |                +----------------+
                    #   |                | M-L vs Time    |
                    #   +----------------+----------------+
                    #
                    # The large left panel remains the actual CG locus.
                    gs = figure.add_gridspec(
                        2, 2,
                        width_ratios=(2.0, 1.0),
                        height_ratios=(1.0, 1.0),
                        wspace=0.32,
                        hspace=0.38,
                    )

                    main_ax = figure.add_subplot(gs[:, 0])
                    right_ax = figure.add_subplot(gs[0, 1])
                    bottom_ax = figure.add_subplot(gs[1, 1])

                    side["ax"] = main_ax
                    side["advanced_ax_right"] = right_ax
                    side["advanced_ax_bottom"] = bottom_ax

                    self._draw_cg_variation(
                        main_ax,
                        side["dev"]["x"],
                        side["dev"]["y"],
                        show_convex.get(),
                        show_lines.get(),
                        show_points.get(),
                        side["is_open"],
                        show_title=False,
                        show_legend=False,
                    )

                    self._draw_advanced_side_panels(
                        right_ax,
                        bottom_ax,
                        side["dev"]["x"],
                        side["dev"]["y"],
                    )

                else:
                    main_ax = figure.add_subplot(111)
                    side["ax"] = main_ax
                    side["advanced_ax_right"] = None
                    side["advanced_ax_bottom"] = None

                    self._draw_cg_variation(
                        main_ax,
                        side["dev"]["x"],
                        side["dev"]["y"],
                        show_convex.get(),
                        show_lines.get(),
                        show_points.get(),
                        side["is_open"],
                        show_title=True,
                        show_legend=True,
                    )

                if side["view_ready"] and old_xlim is not None:
                    main_ax.set_xlim(old_xlim)
                    main_ax.set_ylim(old_ylim)
                else:
                    side["view_ready"] = True

                theme_manager.style_figure(figure, side["canvas"])
                side["canvas"].draw_idle()

        def reset_view_to_center():
            for side in sides.values():
                ax = side["ax"]
                if ax is None:
                    continue

                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                half_x = (x1 - x0) / 2.0
                half_y = (y1 - y0) / 2.0

                ax.set_xlim(-half_x, half_x)
                ax.set_ylim(-half_y, half_y)

                side["canvas"].draw_idle()

        zoom_factor_var, lock_zoom_var = plot_tools.build_view_controls(
            view_controls,
            reset_view_to_center,
            owner=plots_frame,
        )

        # Rebuild the exact same figure whenever the user changes the view.
        for var in (
            show_convex,
            show_lines,
            show_points,
            advanced_view,
        ):
            var.trace_add("write", redraw)

        theme_manager.subscribe(redraw, owner=plots_frame)

        redraw()

        # main trace: zoom/pan both axes, never beyond +/-300 mm
        MAX_ZOOM_OUT_MM = 300.0

        for key, other in (("open", "close"), ("close", "open")):
            plot_tools.attach_zoom_pan(
                sides[key]["canvas"],
                lambda k=key: sides[k]["ax"],
                zoom_factor_var,
                max_limit=MAX_ZOOM_OUT_MM,
                lock_var=lock_zoom_var,
                get_linked_ax=lambda o=other: sides[o]["ax"],
                linked_canvas=sides[other]["canvas"],
            )

        def sync_lock_toggle(*_args):
            open_ax, close_ax = sides["open"]["ax"], sides["close"]["ax"]
            if lock_zoom_var.get() and open_ax is not None and close_ax is not None:
                close_ax.set_xlim(open_ax.get_xlim())
                close_ax.set_ylim(open_ax.get_ylim())
                sides["close"]["canvas"].draw_idle()

        lock_zoom_var.trace_add("write", sync_lock_toggle)

        for var in (show_convex, show_lines, show_points):
            var.trace_add("write", redraw)

        # redraw in new colors on theme / white-plots changes (zoom kept)
        theme_manager.subscribe(redraw, owner=plots_frame)

        redraw()

    # ========================================================
    # POSTURAL - VIDEOS
    # ========================================================

    def _build_postural_videos_tab(self, parent, open_video, close_video):
        """
        Both session videos side by side. Each has its own Play/Pause and
        seek bar; the bar on top plays/pauses BOTH together (each from its
        own current seek position) or restarts both from the beginning.
        """

        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(0, weight=0)
        parent.rowconfigure(1, weight=1)

        bar = tb.Frame(parent)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", padx=5, pady=(5, 6))

        both_button = tb.Button(bar, text="\u25b6  Play both", bootstyle="success", width=14)
        both_button.pack(side="left")

        restart_button = tb.Button(bar, text="\u23ee  Restart both", bootstyle="info-outline")
        restart_button.pack(side="left", padx=(8, 0))

        tb.Label(
            bar,
            text="Play both continues each video from its own seek position.",
            bootstyle="secondary",
        ).pack(side="left", padx=(14, 0))

        open_card = tb.Labelframe(parent, text="  Eyes Open  ", bootstyle="info", padding=8)
        close_card = tb.Labelframe(parent, text="  Eyes Closed  ", bootstyle="info", padding=8)

        open_card.grid(row=1, column=0, sticky="nsew", padx=(0, 5), pady=(0, 5))
        close_card.grid(row=1, column=1, sticky="nsew", padx=(5, 0), pady=(0, 5))

        players = []

        def sync_both_button():
            playing = any(p.is_playing for p in players)
            both_button.configure(
                text="\u23f8  Pause both" if playing else "\u25b6  Play both",
                bootstyle="warning" if playing else "success",
            )

        for card, path in ((open_card, open_video), (close_card, close_video)):
            players.append(
                VideoPlayer(card, path, image_store=self._retrieval_images,
                            on_state_change=sync_both_button)
            )

        usable = [p for p in players if p.ok]

        def toggle_both():
            if any(p.is_playing for p in usable):
                for p in usable:
                    p.pause()
            else:
                for p in usable:
                    p.play()

        def restart_both():
            for p in usable:
                p.pause()
                p.restart()
            for p in usable:
                p.play()

        both_button.configure(command=toggle_both)
        restart_button.configure(command=restart_both)

        if not usable:
            both_button.configure(state="disabled")
            restart_button.configure(state="disabled")


    def _report_output_directory(self):
        """Return <reports>/<patient>/<analysis report>/<timestamp>."""
        analysis = self._selected_analysis_type or ""
        return report_output_directory(
            self._selected_results_path,
            self._selected_subject_name,
            analysis,
            base_dir=REPORT_DIR,
        )

    # ========================================================
    # PDF REPORT
    # ========================================================

    def _print_selected_report(self):
        """Open report specifications or generate the default report."""
        if not self._selected_results_path or not self._selected_analysis_type:
            return

        if self.report_window_enabled:
            self._open_report_options_window()
        else:
            # When the setting is OFF, use the standard complete report.
            try:
                report_dir = self._report_output_directory()
                if self._selected_analysis_type in ("postural", "postural_analysis"):
                    path = generate_postural_report(
                        self._selected_results_path,
                        subject_name=self._selected_subject_name,
                        output_dir=report_dir,
                        pressure_figures=self._postural_pressure_report_figures,
                        cg_figures=self._postural_cg_report_figures,
                        frame_paths=self._postural_report_frame_paths,
                        static_stats=self._postural_static_report_stats,
                    )
                else:
                    path = generate_static_report(
                        self._selected_results_path,
                        subject_name=self._selected_subject_name,
                        output_dir=report_dir,
                    )

                from ttkbootstrap.dialogs import Messagebox
                Messagebox.show_info(
                    f"PDF report saved successfully.\n\n{path}",
                    title="Report Created",
                    parent=self.parent.winfo_toplevel(),
                )
                self.set_status("PDF report created.", "success")
            except Exception as e:
                from ttkbootstrap.dialogs import Messagebox
                Messagebox.show_error(
                    f"Could not create PDF report:\n\n{e}",
                    title="PDF Report",
                    parent=self.parent.winfo_toplevel(),
                )
                self.set_status("PDF report failed.", "error")

    def _open_report_options_window(self):
        """Small specification window shown before PDF generation."""
        win = tb.Toplevel(self.parent.winfo_toplevel())
        win.title("Print PDF Report")
        win.transient(self.parent.winfo_toplevel())
        win.resizable(False, False)

        body = tb.Frame(win, padding=16)
        body.pack(fill="both", expand=True)

        analysis = self._selected_analysis_type
        subject = self._selected_subject_name or "Subject"

        tb.Label(
            body,
            text="PDF Report Specifications",
            font=("Segoe UI", 14, "bold"),
            bootstyle="info",
        ).pack(anchor="w")

        tb.Label(
            body,
            text=f"Subject: {subject}\n"
                 f"Analysis: {'Postural' if analysis in ('postural', 'postural_analysis') else 'Static'}",
            bootstyle="secondary",
            justify="left",
        ).pack(anchor="w", pady=(4, 12))

        vars_ = {}

        if analysis in ("postural", "postural_analysis"):
            options = [
                ("normal_frame", "Normal Frame", True),
                ("cop_frame", "COP Frame", True),
                ("max_frame", "Max Frame", True),
                ("static_info", "Static Info", True),
                ("cg_variation", "CG variation", True),
                ("pressure_variation", "Pressure variation", True),
            ]
        else:
            options = [
                ("heatmap", "Pressure heatmap", True),
                ("max", "Maximum pressure variation image", True),
                ("cop_cg", "COP + Combined CG image", True),
                ("static_info", "Static information", True),
            ]

        card = tb.Labelframe(
            body,
            text="  Include in report  ",
            bootstyle="info",
            padding=10,
        )
        card.pack(fill="x")

        for key, label, default in options:
            var = tk.BooleanVar(value=default)
            vars_[key] = var
            tb.Checkbutton(
                card,
                text=label,
                variable=var,
                bootstyle="info-round-toggle",
            ).pack(anchor="w", pady=3)

        report_dir_preview = self._report_output_directory()
        tb.Label(
            body,
            text=f"Save location:\n{report_dir_preview}\\{subject}_report.pdf",
            bootstyle="secondary",
            font=("Segoe UI", 8),
            justify="left",
        ).pack(anchor="w", pady=(12, 8))

        buttons = tb.Frame(body)
        buttons.pack(fill="x")

        def create():
            if not any(v.get() for v in vars_.values()):
                from ttkbootstrap.dialogs import Messagebox
                Messagebox.show_warning(
                    "Select at least one item for the report.",
                    title="PDF Report",
                    parent=win,
                )
                return

            try:
                report_dir = self._report_output_directory()
                if analysis in ("postural", "postural_analysis"):
                    path = generate_postural_report(
                        self._selected_results_path,
                        subject_name=subject,
                        output_dir=report_dir,
                        include_normal_frame=vars_["normal_frame"].get(),
                        include_cop_frame=vars_["cop_frame"].get(),
                        include_max_frame=vars_["max_frame"].get(),
                        include_static_info=vars_["static_info"].get(),
                        include_cg_variation=vars_["cg_variation"].get(),
                        include_pressure_variation=vars_["pressure_variation"].get(),
                        pressure_figures=self._postural_pressure_report_figures,
                        cg_figures=self._postural_cg_report_figures,
                        frame_paths=self._postural_report_frame_paths,
                        static_stats=self._postural_static_report_stats,
                    )
                else:
                    path = generate_static_report(
                        self._selected_results_path,
                        subject_name=subject,
                        output_dir=report_dir,
                        include_heatmap=vars_["heatmap"].get(),
                        include_max=vars_["max"].get(),
                        include_cop_cg=vars_["cop_cg"].get(),
                        include_static_info=vars_["static_info"].get(),
                    )

                win.destroy()

                from ttkbootstrap.dialogs import Messagebox
                Messagebox.show_info(
                    f"PDF report saved successfully.\n\n{path}",
                    title="Report Created",
                    parent=self.parent.winfo_toplevel(),
                )
                self.set_status("PDF report created.", "success")

            except Exception as e:
                from ttkbootstrap.dialogs import Messagebox
                Messagebox.show_error(
                    f"Could not create PDF report:\n\n{e}",
                    title="PDF Report",
                    parent=win,
                )
                self.set_status("PDF report failed.", "error")

        tb.Button(
            buttons,
            text="Cancel",
            bootstyle="secondary",
            command=win.destroy,
        ).pack(side="right")

        tb.Button(
            buttons,
            text="Create PDF",
            bootstyle="success",
            command=create,
        ).pack(side="right", padx=(0, 8))

        win.bind("<Escape>", lambda e: win.destroy())

        win.update_idletasks()
        parent_win = self.parent.winfo_toplevel()
        x = parent_win.winfo_rootx() + (
            parent_win.winfo_width() - win.winfo_width()
        ) // 2
        y = parent_win.winfo_rooty() + 120
        win.geometry(f"+{max(x, 0)}+{max(y, 0)}")

        try:
            win.grab_set()
        except tk.TclError:
            pass

    # ========================================================
    # STATIC RETRIEVAL
    # ========================================================

    def _show_retrieved_static(self, static_path):

        self._clear_retrieval_display()

        frame_path = None       # raw heatmap: snapshot_Heatmap_Static_..._<ts>.png
        max_path = None
        cop_cg_path = None
        details_file = None

        try:
            files = os.listdir(static_path)
        except Exception as e:
            tb.Label(
                self.retrieval_display_frame,
                text=f"Could not read folder:\n{e}",
                anchor="center",
                bootstyle="danger"
            ).grid(row=0, column=0, sticky="nsew")
            return

        for filename in files:

            lower = filename.lower()
            full_path = os.path.join(static_path, filename)

            if not os.path.isfile(full_path):
                continue

            if "cop" in lower and "cg" not in lower and lower.endswith(".png"):
                continue    # COP-only image is not shown

            elif "max" in lower and lower.endswith(".png"):
                max_path = full_path

            elif "cop" in lower and "cg" in lower and lower.endswith(".png"):
                cop_cg_path = full_path

            elif lower.endswith(".png") and "snap" in lower and "cop" not in lower:
                frame_path = full_path

            elif lower == "pressure_results_static.xlsx":
                details_file = full_path

        missing = []
        print(frame_path)
        if frame_path is None:
            missing.append("Heatmap image")
        if max_path is None:
            missing.append("MAX image")
        if cop_cg_path is None:
            missing.append("COP + CG image")
        if details_file is None:
            missing.append("pressure_results_Static.xlsx")

        if missing:
            tb.Label(
                self.retrieval_display_frame,
                text="Static result files not found:\n\n" + "\n".join(missing),
                anchor="center", justify="center", bootstyle="warning", font=("Segoe UI", 10)
            ).grid(row=0, column=0, sticky="nsew")
            return

        self.retrieval_display_frame.grid_rowconfigure(0, weight=1)
        self.retrieval_display_frame.grid_columnconfigure(0, weight=1)

        self._build_static_overview_tab(
            self.retrieval_display_frame, frame_path, max_path, cop_cg_path, details_file
        )

    def _static_weight_kg(self, details_file, image_path):
        """
        Subject weight for a static session: the weight_kg column of
        pressure_results_Static.xlsx, else parsed from the file name
        (static names use "..._80_0kg_...", postural "..._39.0kg_...").
        """

        try:
            import pandas as pd
            df = pd.read_excel(details_file)
            for column in df.columns:
                if str(column).strip().lower() == "weight_kg":
                    value = float(df[column].dropna().iloc[-1])
                    if value > 0:
                        return value
        except Exception:
            pass

        match = re.search(r"_(\d+)[_.](\d+)kg", os.path.basename(image_path or ""), re.IGNORECASE)
        if match:
            return float(f"{match.group(1)}.{match.group(2)}")

        return None

    def _static_subject(self, details_file, image_path):
        """Subject name from pressure_results_Static.xlsx, else from the file name."""

        try:
            import pandas as pd
            df = pd.read_excel(details_file)
            for column in df.columns:
                if str(column).strip().lower() == "subject":
                    value = df[column].dropna()
                    if len(value):
                        return str(value.iloc[-1])
        except Exception:
            pass

        match = re.search(r"Static_([A-Za-z][A-Za-z0-9]*)_\d+[_.]\d+kg", os.path.basename(image_path or ""))
        return match.group(1) if match else "-"

    # ========================================================
    # STATIC - OVERVIEW (2x2 grid)
    # ========================================================

    def _build_static_overview_tab(self, parent, frame_path, max_path, cop_cg_path, details_file):
        """
        2x2 grid: Pressure Heatmap | Maximum Pressure / COP and Combined CG
        | Static Information.

        Same approach as the postural Mid-Frame Overview: the raw heatmap
        is decoded once into a per-pixel pressure map, and BOTH the hover
        readout and the Static Information table come from that one map,
        so they always agree. (The MAX and COP+CG images are annotated
        copies of the heatmap with the same geometry, so hovering them
        reads the same map.) The saved pressure_results_Static.xlsx is
        only used as a fallback if the heatmap can't be decoded.
        """

        parent.grid_rowconfigure(0, weight=1)
        parent.grid_rowconfigure(1, weight=1)
        parent.grid_columnconfigure(0, weight=1)
        parent.grid_columnconfigure(1, weight=1)

        cells = [
            ("heatmap", "Pressure Heatmap", frame_path, 0, 0),
            ("max", "Maximum Pressure Variation", max_path, 0, 1),
            ("cop_cg", "COP and Combined CG", cop_cg_path, 1, 0),
        ]

        info_card = tb.Frame(parent, bootstyle="dark")
        info_card.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)
        tb.Label(info_card, text="Static Information", font=("Segoe UI", 11, "bold"),
                 bootstyle="info").pack(pady=(6, 2))

        labels = {}

        for key, title, _path, row, column in cells:
            card = tb.Frame(parent, bootstyle="dark")
            card.grid(row=row, column=column, sticky="nsew", padx=5, pady=5)
            tb.Label(card, text=title, font=("Segoe UI", 11, "bold"), bootstyle="info").pack(pady=(6, 2))
            label = tb.Label(card, anchor="center")
            label.pack(fill="both", expand=True, padx=5, pady=5)
            labels[key] = label

        # one common size so the three images line up
        parent.update_idletasks()
        live_width = parent.winfo_width() or 700
        live_height = parent.winfo_height() or 500
        common_size = min(max(int(live_width / 2 - 30), 100), max(int(live_height / 2 - 65), 100))

        for key, _title, path, _row, _col in cells:
            self._show_fitted_image(labels[key], path, (common_size, common_size))

        # ---------------- one pressure map for hover + table ----------------

        weight_kg = self._static_weight_kg(details_file, frame_path)
        maps = self._compute_pressure_maps(frame_path, weight_kg, colormap="matplotlib")

        tip = self._create_hover_tip(parent)

        for key, title, _path, _row, _col in cells:
            self._bind_pressure_hover(
                labels[key], tip,
                get_maps=lambda: maps,
                describe=lambda t=title: f"Static \u00b7 {t}",
            )

        stats = self._stats_from_pressure_maps(maps)

        if stats is None:
            # heatmap couldn't be decoded -> show the saved values instead
            self._create_static_info_table(info_card, details_file)
            tb.Label(
                info_card, text="(saved values - heatmap could not be decoded)",
                bootstyle="warning", font=("Segoe UI", 8)
            ).pack(anchor="w", padx=8, pady=(0, 6))
            return

        stats["subject"] = self._static_subject(details_file, frame_path)
        stats["weight_kg"] = weight_kg

        table_frame = tb.Frame(info_card)
        table_frame.pack(fill="both", expand=True, padx=8, pady=8)
        table_frame.grid_columnconfigure(0, weight=3)
        table_frame.grid_columnconfigure(1, weight=2)

        for row_index, (display_name, column_key) in enumerate(visible_info_fields()):
            value = stats.get(column_key)
            if value is None:
                text = "-"
            elif isinstance(value, str):
                text = value
            else:
                text = f"{float(value):.2f}"

            tb.Label(
                table_frame, text=display_name, anchor="w", font=("Segoe UI", 9, "bold")
            ).grid(row=row_index, column=0, sticky="ew", padx=(4, 10), pady=3)

            tb.Label(
                table_frame, text=text, anchor="e", font=("Segoe UI", 9)
            ).grid(row=row_index, column=1, sticky="ew", padx=(10, 4), pady=3)

        tb.Label(
            info_card,
            text="Computed from the heatmap - same values as the hover readout.",
            bootstyle="secondary", font=("Segoe UI", 8)
        ).pack(anchor="w", padx=8, pady=(0, 6))

    # ========================================================
    # STATIC INFORMATION
    # ========================================================

    def _create_static_info_table(self, parent, details_file):

        if not details_file or not os.path.isfile(details_file):
            tb.Label(
                parent, text="Static information file not found.",
                anchor="center", justify="center", font=("Segoe UI", 11)
            ).pack(fill="both", expand=True)
            return

        try:
            import pandas as pd
            df = pd.read_excel(details_file)
        except Exception as e:
            tb.Label(
                parent, text=f"Could not read static information:\n{e}",
                anchor="center", justify="center", font=("Segoe UI", 11), bootstyle="danger"
            ).pack(fill="both", expand=True)
            return

        if df.empty:
            tb.Label(
                parent, text="No static information available.",
                anchor="center", justify="center", font=("Segoe UI", 11)
            ).pack(fill="both", expand=True)
            return

        row = df.iloc[-1]

        table_frame = tb.Frame(parent)
        table_frame.pack(fill="both", expand=True, padx=8, pady=8)

        fields = visible_info_fields()

        for row_index, (display_name, column_name) in enumerate(fields):

            if column_name in df.columns:
                value = row[column_name]
            else:
                matching_columns = [
                    column for column in df.columns
                    if str(column).strip().lower() == column_name.lower()
                ]
                value = row[matching_columns[0]] if matching_columns else "-"

            if value is None:
                value = "-"
            elif isinstance(value, float):
                value = f"{value:.2f}"
            else:
                value = str(value)

            tb.Label(
                table_frame, text=display_name, anchor="w", font=("Segoe UI", 9, "bold")
            ).grid(row=row_index, column=0, sticky="ew", padx=(4, 10), pady=3)

            tb.Label(
                table_frame, text=value, anchor="e", font=("Segoe UI", 9)
            ).grid(row=row_index, column=1, sticky="ew", padx=(10, 4), pady=3)

        table_frame.grid_columnconfigure(0, weight=3)
        table_frame.grid_columnconfigure(1, weight=2)