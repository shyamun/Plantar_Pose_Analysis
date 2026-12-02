"""
Snapshot pressure-analysis module - single-image, callable version
=======================================================================

Adapted from your "Pressure Grid Analyzer" batch script (the version
with per-person crop_coordinates + a single PRESSURE_UNIT toggle),
so it can be called ONCE per captured snapshot from static_module.py
instead of scanning a folder of many images.

Per your call: this keeps the SAME color-decoding approach as your
pasted script (HSV hue -> relative pressure -> force distribution),
not a raw-ADC-based rewrite, and reuses your 28cm x 28cm mat size.

WHAT WAS KEPT AS-IS (same formulas, not silently changed):
  - calculate_pressure_from_image(): identical HSV valid-pixel mask
    (S >= 150, V >= 150), identical pressure_strength = |120 - hue|
    math, identical force-distribution / kPa / g_cm2 conversion, same
    "1 N ~= 101.9716 gram-force" constant
  - create_pressure_grid(): identical cell-averaging downsample logic
  - save_pressure_visualization(): identical JET colormap rendering
  - save_grid_to_excel(): identical Pressure + Information sheet
    layout

WHAT WAS REMOVED, and why (these only make sense for the batch/folder
version, not a single just-captured snapshot):
  - os.listdir(IMAGE_FOLDER) batch loop, VALID_EXTENSIONS scanning
  - get_person_from_filename() / weights{} lookup by filename - the
    GUI already knows exactly who the subject is and what they weigh,
    passed straight in as arguments, no filename guessing needed
  - crop_image() / crop_coordinates{} - those pixel coordinates
    (30, 213, 1632, 1815) were calibrated for a totally different,
    unrelated image (a photographed pressure-mat report). They do
    NOT apply to the image this module actually receives.

IMPORTANT - what image this module expects:
  static_module.py's Capture Snapshot button does not hand this
  module the "pretty" snapshot PNG (the one with a colorbar, title,
  and status-text box baked in) - a colorbar rendered in the same JET
  colormap as the pressure data would get picked up by the S/V>=150
  valid-pixel mask as if it were real footprint pressure, which would
  corrupt contact-area/force statistics. Instead it renders and passes
  a second, minimal image containing ONLY the colored heatmap (no
  axis, no colorbar, no text) - see clean_heatmap_path in
  static_module.py's capture(). That is why there is no crop step
  here either: that plain heatmap image already IS just the pressure
  content, nothing to crop away.

NOTE ON PRECISION: because this re-derives pressure from a rendered
image's pixel colors rather than from the raw 16x16 ADC values that
were actually available at capture time, there is an unavoidable
render -> re-read round trip (the 16x16 data is drawn with bicubic
interpolation into a much larger image, then averaged back down to
16x16 cells in create_pressure_grid()). That softens/blurs values
slightly versus working from the ADC matrix directly. This is exactly
the tradeoff of the approach you chose to keep, so it hasn't been
"fixed" here - flagging it in case it matters later.
"""

import os
from datetime import datetime

import cv2
import numpy as np
import pandas as pd


# ============================================================
# PHYSICAL MAT SIZE
# ============================================================
#
# Reused from the pasted batch script's value. Confirm this
# actually matches the velostat mat/sensor array used with this
# GUI - a wrong size here silently produces wrong kPa / g/cm2
# numbers even though nothing looks broken.
# ============================================================

MAT_WIDTH_CM = 28.0
MAT_HEIGHT_CM = 28.0


# ============================================================
# GRID SIZE
# ============================================================
#
# Matches the sensor's native 16 x 16 resolution.
# ============================================================

GRID_SIZE = 16


# ============================================================
# PRESSURE UNIT
# ============================================================
#
# "kPa"
# "g/cm2"
#
# ============================================================

PRESSURE_UNIT = "kPa"


# ============================================================
# PRESSURE ANALYZER
# ============================================================
#
# Identical math to the pasted script's calculate_pressure(), just
# renamed for clarity now that there's no crop step feeding it.
# ============================================================

def calculate_pressure_from_image(

    image_path,

    weight_kg

):

    # --------------------------------------------------------
    # READ IMAGE
    # --------------------------------------------------------

    image = cv2.imread(
        image_path
    )

    if image is None:

        raise ValueError(
            f"Could not read image: {image_path}"
        )


    height, width = image.shape[:2]


    # ========================================================
    # PHYSICAL AREA
    # ========================================================

    total_mat_area_cm2 = (

        MAT_WIDTH_CM *
        MAT_HEIGHT_CM

    )


    total_image_pixels = (

        width *
        height

    )


    # Physical area represented by ONE image pixel

    pixel_area_cm2 = (

        total_mat_area_cm2 /
        total_image_pixels

    )


    # ========================================================
    # HSV CONVERSION
    # ========================================================

    hsv = cv2.cvtColor(

        image,

        cv2.COLOR_BGR2HSV

    )


    hue = hsv[:, :, 0].astype(

        np.float32

    )


    saturation = hsv[:, :, 1].astype(

        np.float32

    )


    value = hsv[:, :, 2].astype(

        np.float32

    )


    # ========================================================
    # VALID FOOTPRINT PIXELS
    # ========================================================

    valid_pixels = (

        (saturation >= 150) &
        (value >= 150)

    )


    # ========================================================
    # RELATIVE PRESSURE MAP
    # ========================================================

    pressure_strength = np.zeros_like(

        hue,

        dtype=np.float32

    )


    pressure_strength[

        valid_pixels

    ] = np.abs(

        120.0 -
        hue[valid_pixels]

    )


    s_norm = (

        saturation /
        255.0

    )


    v_norm = (

        value /
        255.0

    )


    relative_pressure = (

        pressure_strength *
        s_norm *
        v_norm

    )


    relative_pressure[

        ~valid_pixels

    ] = 0.0


    # ========================================================
    # TOTAL BODY FORCE
    # ========================================================

    total_force_N = (

        weight_kg *
        9.81

    )


    # ========================================================
    # DISTRIBUTE FORCE USING HEATMAP
    # ========================================================

    total_relative_pressure = np.sum(

        relative_pressure

    )


    if total_relative_pressure <= 0:

        raise ValueError(

            "No valid heatmap pressure "
            "pixels detected."

        )


    # Force carried by each image pixel

    force_map_N = (

        relative_pressure /
        total_relative_pressure

    ) * total_force_N


    # ========================================================
    # PRESSURE PER PIXEL
    # ========================================================

    pressure_N_cm2 = (

        force_map_N /
        pixel_area_cm2

    )


    # ========================================================
    # CONVERT TO BOTH UNITS
    # ========================================================
    #
    # CHANGED: this used to branch on PRESSURE_UNIT and compute only
    # ONE of these two maps, because only one was ever needed. Now
    # that the summary row wants average/maximum pressure in BOTH
    # kPa and g/cm2 at once, both are always computed here - same
    # formulas as before (1 N/cm2 = 10 kPa, 1 N ~= 101.9716
    # gram-force), just no longer gated behind an if/elif. PRESSURE_UNIT
    # still exists below, but now only picks which ONE of these two
    # maps gets saved as the per-cell grid Excel/visualization PNG.
    # ========================================================

    # 1 N/cm² = 10 kPa

    pressure_kPa = (

        pressure_N_cm2 *
        10.0

    )


    # 1 N ≈ 101.9716 gram-force

    force_g = (

        force_map_N *
        101.9716

    )


    pressure_g_cm2 = (

        force_g /
        pixel_area_cm2

    )


    if PRESSURE_UNIT == "kPa":

        pressure_map = pressure_kPa
        unit = "kPa"

    elif PRESSURE_UNIT == "g/cm2":

        pressure_map = pressure_g_cm2
        unit = "g/cm2"

    else:

        raise ValueError(

            "PRESSURE_UNIT must be "
            "'kPa' or 'g/cm2'"

        )


    # ========================================================
    # STATISTICS
    # ========================================================

    active_pixels = np.sum(

        valid_pixels

    )


    contact_area_cm2 = (

        active_pixels *
        pixel_area_cm2

    )


    valid_pressure = pressure_map[

        valid_pixels

    ]


    avg_pressure = np.mean(

        valid_pressure

    )


    max_pressure = np.max(

        valid_pressure

    )


    # ========================================================
    # VALIDATION
    # ========================================================

    reconstructed_force = np.sum(

        pressure_N_cm2 *
        pixel_area_cm2

    )


    # ========================================================
    # RETURN
    # ========================================================

    return {

        "weight_kg":
            weight_kg,

        "image_width_px":
            width,

        "image_height_px":
            height,

        "pixel_area_cm2":
            pixel_area_cm2,

        "active_pixels":
            int(active_pixels),

        "contact_area_cm2":
            contact_area_cm2,

        "total_force_N":
            total_force_N,

        "reconstructed_force_N":
            reconstructed_force,

        "avg_pressure":
            avg_pressure,

        "max_pressure":
            max_pressure,

        "pressure_map":
            pressure_map,

        # NEW: both unit maps, always populated, so the caller can
        # build grids/stats for both regardless of PRESSURE_UNIT.
        "pressure_kPa":
            pressure_kPa,

        "pressure_g_cm2":
            pressure_g_cm2,

        # NEW: needed for the center-of-pressure deviation calc below
        # (weighting by raw intensity - unit-independent, since kPa
        # and g/cm2 are just constant rescalings of the same map and
        # so give the exact same weighted centroid location).
        "relative_pressure":
            relative_pressure,

        "valid_pixels":
            valid_pixels,

        "unit":
            unit

    }


# ============================================================
# CENTER-OF-PRESSURE DEVIATION FROM THE GEOMETRIC CENTER
# ============================================================
#
# NEW - this didn't exist in the pasted script. Computes the
# intensity-weighted centroid ("center of pressure" / CG) of the
# valid footprint pixels, compares it to the geometric center of the
# image (width/2, height/2), and converts the (row, col) pixel offset
# into cm using the same MAT_WIDTH_CM/MAT_HEIGHT_CM constants used
# for pixel_area_cm2 above.
#
# Sign convention: this works directly in image-array coordinates as
# cv2/numpy store them - row 0 is the TOP of the saved PNG, column 0
# is the LEFT edge. So "y direction" here means top(-)/bottom(+) of
# the image as saved, and "x direction" means left(-)/right(+). Note
# the heatmap was rendered with imshow(..., origin="lower") in
# static_module.py, which flips the array vertically at render time -
# so row 0 of the PNG corresponds to the LAST row of the original
# 16x16 sensor matrix, not the first. Keep that inversion in mind
# when relating "y direction" here back to a physical toe/heel axis
# on the mat.
# ============================================================

def compute_cop_deviation(

    weight_map,

    valid_pixels,

    width_px,

    height_px

):

    row_indices, col_indices = np.indices(
        weight_map.shape
    )


    valid_weights = weight_map[valid_pixels]
    valid_rows = row_indices[valid_pixels]
    valid_cols = col_indices[valid_pixels]


    total_weight = np.sum(valid_weights)

    if total_weight <= 0:

        raise ValueError(

            "No valid pressure pixels available "
            "to compute center of pressure."

        )


    # ------------------------------------------------------------
    # WEIGHTED CENTROID (center of pressure)
    # ------------------------------------------------------------

    cop_row = np.sum(valid_rows * valid_weights) / total_weight
    cop_col = np.sum(valid_cols * valid_weights) / total_weight


    # ------------------------------------------------------------
    # GEOMETRIC CENTER OF THE IMAGE
    # ------------------------------------------------------------

    center_row = height_px / 2.0
    center_col = width_px / 2.0


    # ------------------------------------------------------------
    # PIXEL -> CM CONVERSION (separate x/y scale, same mat-size
    # constants used for pixel_area_cm2 above)
    # ------------------------------------------------------------

    px_per_cm_x = width_px / MAT_WIDTH_CM
    px_per_cm_y = height_px / MAT_HEIGHT_CM


    cg_variation_x_cm = (cop_col - center_col) / px_per_cm_x
    cg_variation_y_cm = (cop_row - center_row) / px_per_cm_y


    distance_cm = float(

        np.sqrt(
            cg_variation_x_cm ** 2 +
            cg_variation_y_cm ** 2
        )

    )


    return (

        float(cg_variation_x_cm),
        float(cg_variation_y_cm),
        distance_cm

    )


# ============================================================
# SAVE PRESSURE VISUALIZATION
# ============================================================

def save_pressure_visualization(

    pressure_map,

    output_path

):

    normalized = cv2.normalize(

        pressure_map,

        None,

        0,
        255,

        cv2.NORM_MINMAX

    ).astype(

        np.uint8

    )


    heatmap = cv2.applyColorMap(

        normalized,

        cv2.COLORMAP_JET

    )


    # Settings -> Remove background (v28): no-contact cells (pressure 0) white
    try:
        from core import render as RND
        if RND.white_background_enabled():
            heatmap[np.asarray(pressure_map) <= 0] = 255
    except Exception:
        pass

    cv2.imwrite(

        output_path,

        heatmap

    )


# ============================================================
# CONVERT PRESSURE MAP TO GRID
# ============================================================

def create_pressure_grid(

    pressure_map,

    valid_pixels,

    grid_size

):

    height, width = (

        pressure_map.shape

    )


    # ========================================================
    # CREATE EMPTY GRID
    # ========================================================

    pressure_grid = np.zeros(

        (
            grid_size,
            grid_size
        ),

        dtype=np.float64

    )


    # ========================================================
    # GRID CELL SIZE
    # ========================================================

    cell_width_px = (

        width /
        grid_size

    )


    cell_height_px = (

        height /
        grid_size

    )


    # ========================================================
    # LOOP
    # ========================================================

    for row in range(

        grid_size

    ):

        row_y1 = int(

            row *
            cell_height_px

        )


        row_y2 = int(

            (row + 1) *
            cell_height_px

        )


        for col in range(

            grid_size

        ):

            col_x1 = int(

                col *
                cell_width_px

            )


            col_x2 = int(

                (col + 1) *
                cell_width_px

            )


            # ------------------------------------------------
            # CELL
            # ------------------------------------------------

            cell_pressure = pressure_map[

                row_y1:row_y2,
                col_x1:col_x2

            ]


            cell_valid = valid_pixels[

                row_y1:row_y2,
                col_x1:col_x2

            ]


            # ------------------------------------------------
            # VALID VALUES
            # ------------------------------------------------

            valid_values = cell_pressure[

                cell_valid

            ]


            if len(valid_values) > 0:

                pressure_grid[

                    row,
                    col

                ] = np.mean(

                    valid_values

                )

            else:

                pressure_grid[

                    row,
                    col

                ] = 0.0


    return pressure_grid


# ============================================================
# SAVE GRID TO EXCEL
# ============================================================
#
# Same Pressure + Information sheet layout as the pasted script,
# just parameterized on output_folder/base_name instead of the
# batch script's module-level EXCEL_FOLDER/filename-from-loop.
#
# CHANGED: excel_path is derived from base_name, so calling this
# again with the SAME base_name used to silently overwrite the
# previous call's file (ExcelWriter default mode is "w"). Now, if
# that file already exists, the new grid is APPENDED below whatever
# is already in the "Pressure" sheet instead of replacing it - each
# block is tagged "Capture<N>_Row_..." with a labeled separator row
# above it, and a matching "Capture" column is added to the
# "Information" sheet so it grows into a log of every call for this
# base_name rather than just the last one. A first-time base_name
# (no existing file) behaves exactly as before, just with a
# "Capture" column of 1 added to Information.
# ============================================================

def save_grid_to_excel(

    pressure_grid,

    base_name,

    weight_kg,

    unit,

    output_folder

):

    row_labels = [

        f"Row_{i + 1}"

        for i in range(

            GRID_SIZE

        )

    ]


    column_labels = [

        f"Col_{i + 1}"

        for i in range(

            GRID_SIZE

        )

    ]


    new_grid_df = pd.DataFrame(

        pressure_grid,

        index=row_labels,

        columns=column_labels

    )


    new_grid_df = new_grid_df.round(

        4

    )


    excel_path = os.path.join(

        output_folder,

        f"{base_name}_"
        f"{GRID_SIZE}x{GRID_SIZE}_"
        f"pressure.xlsx"

    )


    new_info_df = pd.DataFrame({

        "Parameter": [

            "Image",
            "Weight (kg)",
            "Mat Width (cm)",
            "Mat Height (cm)",
            "Grid Size",
            "Pressure Unit",
            "Saved At"

        ],

        "Value": [

            base_name,
            weight_kg,
            MAT_WIDTH_CM,
            MAT_HEIGHT_CM,
            f"{GRID_SIZE} x {GRID_SIZE}",
            unit,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        ]

    })


    if os.path.exists(excel_path):

        # --------------------------------------------------------
        # APPEND MODE: this base_name has been saved before - read
        # what's already there and stack the new block underneath it
        # instead of overwriting.
        # --------------------------------------------------------

        existing_pressure_df = pd.read_excel(

            excel_path,

            sheet_name="Pressure",

            index_col=0

        )


        existing_info_df = pd.read_excel(

            excel_path,

            sheet_name="Information"

        )


        # How many capture blocks are already in the sheet, so this
        # one gets the next number instead of colliding with an
        # earlier block. Only every block AFTER the first gets a
        # "--- Capture N ---" separator row (the very first block's
        # rows stay plain "Row_1".."Row_16" for backward compatibility),
        # so counting separator rows and adding 2 gives the correct
        # next number: 0 separators seen -> this is capture #2, 1
        # separator seen -> capture #3, and so on.

        existing_separator_count = sum(

            1

            for label in existing_pressure_df.index

            if str(label).startswith("--- Capture")

        )


        capture_number = existing_separator_count + 2


        new_grid_df.index = [

            f"Capture{capture_number}_{label}"

            for label in row_labels

        ]


        separator_df = pd.DataFrame(

            [[np.nan] * GRID_SIZE],

            index=[f"--- Capture {capture_number} ---"],

            columns=column_labels

        )


        pressure_df = pd.concat(

            [existing_pressure_df, separator_df, new_grid_df]

        )


        if "Capture" not in existing_info_df.columns:

            # backfill the very first block, saved before this
            # "Capture" column existed
            existing_info_df.insert(0, "Capture", 1)


        new_info_df.insert(0, "Capture", capture_number)


        info_df = pd.concat(

            [existing_info_df, new_info_df],

            ignore_index=True

        )


    else:

        # --------------------------------------------------------
        # FIRST CALL for this base_name - same output as before.
        # --------------------------------------------------------

        pressure_df = new_grid_df

        new_info_df.insert(0, "Capture", 1)

        info_df = new_info_df


    with pd.ExcelWriter(

        excel_path,

        engine="openpyxl"

    ) as writer:

        pressure_df.to_excel(

            writer,

            sheet_name="Pressure"

        )


        info_df.to_excel(

            writer,

            sheet_name="Information",

            index=False

        )


    return excel_path


# ============================================================
# APPEND ONE ROW TO THE RUNNING SUMMARY WORKBOOK
# ============================================================
#
# The pasted batch script builds one summary DataFrame across a
# whole folder in a single script run. Here, each snapshot is its
# own separate function call (a separate "Capture Snapshot" click,
# possibly minutes apart), so instead this reads whatever summary
# workbook already exists in this subject's folder, appends the new
# row, and rewrites it - same end result (one running table of every
# capture for this subject), just accumulated call-by-call.
# ============================================================

def append_summary_row(

    row_dict,

    output_folder

):

    summary_path = os.path.join(

        output_folder,

        "pressure_results_Static.xlsx"

    )


    new_row_df = pd.DataFrame(
        [row_dict]
    )


    if os.path.exists(summary_path):

        existing_df = pd.read_excel(
            summary_path
        )

        summary_df = pd.concat(
            [existing_df, new_row_df],
            ignore_index=True
        )

    else:

        summary_df = new_row_df


    summary_df.to_excel(

        summary_path,

        index=False

    )


    return summary_path


# ============================================================
# ANALYZE ONE STATIC SNAPSHOT (called from static_module.py)
# ============================================================

def analyze_static_snapshot(

    image_path,

    base_name,

    weight_kg,

    output_folder,

    subject_name=None

):
    """
    Runs the full pasted-script pressure pipeline (minus crop, minus
    the folder loop) on ONE already-saved heatmap image.

    image_path      - path to the clean (no colorbar/title/text)
                       heatmap PNG static_module.py just rendered
    base_name        - filename stem to tag this capture's outputs
                       with (static_module.py passes something like
                       "Static_<Name>_<weight>kg_<timestamp>")
    weight_kg        - subject's weight, for the force distribution
    output_folder    - folder to write the pressure Excel/PNG/summary
                        into (static_module.py passes a PressureAnalysis
                        subfolder of the subject's own SAVE_DIR)
    subject_name     - optional, only used for the summary row

    Returns the same result dict as calculate_pressure_from_image(),
    plus the paths of everything this function wrote.
    """

    os.makedirs(
        output_folder,
        exist_ok=True
    )


    # ========================================================
    # STEP 1
    # PRESSURE CALCULATION
    # ========================================================

    result = calculate_pressure_from_image(

        image_path,

        weight_kg

    )


    # ========================================================
    # STEP 2
    # CREATE GRID
    # ========================================================

    pressure_grid = create_pressure_grid(

        result["pressure_map"],

        result["valid_pixels"],

        GRID_SIZE

    )


    # ========================================================
    # STEP 3
    # SAVE PRESSURE VISUALIZATION
    # ========================================================

    pressure_image_path = os.path.join(

        output_folder,

        f"{base_name}_pressure.png"

    )


    save_pressure_visualization(

        result["pressure_map"],

        pressure_image_path

    )


    # ========================================================
    # STEP 4
    # SAVE EXCEL
    # ========================================================

    excel_path = save_grid_to_excel(

        pressure_grid,

        base_name,

        weight_kg,

        result["unit"],

        output_folder

    )


    # ========================================================
    # STATISTICS (same non-zero-cell convention as the pasted
    # script's batch summary) - now computed for BOTH units, since
    # the summary row needs average/maximum pressure in kPa AND
    # g/cm2 at the same time, not just whichever PRESSURE_UNIT
    # picked for the primary grid/Excel/visualization above.
    # ========================================================

    kpa_grid = create_pressure_grid(

        result["pressure_kPa"],

        result["valid_pixels"],

        GRID_SIZE

    )


    g_cm2_grid = create_pressure_grid(

        result["pressure_g_cm2"],

        result["valid_pixels"],

        GRID_SIZE

    )


    def _nonzero_avg_max(grid):

        non_zero = grid[grid > 0]

        if len(non_zero) > 0:
            return np.mean(non_zero), np.max(non_zero)

        return 0.0, 0.0


    avg_kpa, max_kpa = _nonzero_avg_max(kpa_grid)
    avg_g_cm2, max_g_cm2 = _nonzero_avg_max(g_cm2_grid)


    # ========================================================
    # STEP 4b
    # CENTER-OF-PRESSURE DEVIATION FROM THE GEOMETRIC CENTER
    # ========================================================

    cg_variation_x_cm, cg_variation_y_cm, cg_distance_cm = compute_cop_deviation(

        result["relative_pressure"],

        result["valid_pixels"],

        result["image_width_px"],

        result["image_height_px"]

    )


    # ========================================================
    # STEP 5
    # APPEND SUMMARY ROW
    # ========================================================
    #
    # Exactly the columns asked for, nothing more:
    # subject, weight_kg, contact_area_cm2, total_force_N,
    # average_pressure(g/cm2), maximum_pressure(g/cm2),
    # average_pressure(kpa), maximum_pressure(kpa),
    # cg variation (in y direction), cg variation(x direction),
    # distance between cg and center point
    #
    # (This drops the earlier capture/grid/pressure_unit/
    # reconstructed_force_N/timestamp columns this function used to
    # write - fine for the row itself, but it does mean a given row
    # in this workbook can no longer be traced back to which specific
    # capture/file it came from. Worth keeping in mind if you ever
    # need to cross-reference a row against the actual PNG/ADC files.)
    # ========================================================

    summary_path = append_summary_row(

        {

            "subject": subject_name,

            "weight_kg": weight_kg,

            "contact_area_cm2": round(result["contact_area_cm2"], 2),

            "total_force_N": round(result["total_force_N"], 2),

            "average_pressure(g/cm2)": round(avg_g_cm2, 4),

            "maximum_pressure(g/cm2)": round(max_g_cm2, 4),

            "average_pressure(kpa)": round(avg_kpa, 4),

            "maximum_pressure(kpa)": round(max_kpa, 4),

            "cg variation (in y direction)": round(cg_variation_y_cm, 4),

            "cg variation(x direction)": round(cg_variation_x_cm, 4),

            "distance between cg and center point": round(cg_distance_cm, 4),

        },

        output_folder

    )


    # "average_pressure"/"maximum_pressure" stay as the PRESSURE_UNIT-
    # selected primary values (same meaning as before this change);
    # use average_pressure_kPa/_g_cm2 below for the other unit.
    if result["unit"] == "kPa":
        result["average_pressure"] = avg_kpa
        result["maximum_pressure"] = max_kpa
    else:
        result["average_pressure"] = avg_g_cm2
        result["maximum_pressure"] = max_g_cm2

    result["pressure_grid"] = pressure_grid
    result["kpa_grid"] = kpa_grid
    result["g_cm2_grid"] = g_cm2_grid
    result["average_pressure_kPa"] = avg_kpa
    result["maximum_pressure_kPa"] = max_kpa
    result["average_pressure_g_cm2"] = avg_g_cm2
    result["maximum_pressure_g_cm2"] = max_g_cm2
    result["cg_variation_x_cm"] = cg_variation_x_cm
    result["cg_variation_y_cm"] = cg_variation_y_cm
    result["cg_distance_cm"] = cg_distance_cm
    result["pressure_image_path"] = pressure_image_path
    result["excel_path"] = excel_path
    result["summary_path"] = summary_path

    return result
if __name__=="__main__":
    analyze_static_snapshot(

        r"research internship\gdrive_things\Dataset_valid\invalid\normal\Abhinav Karaba\0.595.png",

        "Static",

        39,

        r"research internship\Dept Data\Our_Pipeline_outputs\k",

        subject_name="Jahnavi"

    )
