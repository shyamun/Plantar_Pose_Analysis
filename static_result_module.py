import os
import cv2
import numpy as np


# =========================================================
# SETTINGS
# =========================================================

THICKNESS = 3

BAND = 5
STEP = 3

THRESHOLD_RATIO = 0.90


# =========================================================
# BUILD PRESSURE MAP
# Same pressure calculation as your existing module
# =========================================================

def build_pressure_map(image):

    # -----------------------------------------------------
    # Convert BGR -> HSV
    # -----------------------------------------------------

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    hue = hsv[:, :, 0].astype(
        np.float32
    )

    saturation = hsv[:, :, 1]

    value = hsv[:, :, 2]

    # -----------------------------------------------------
    # VALID FOOTPRINT MASK
    #
    # Saturation >= 150
    # Value      >= 150
    # -----------------------------------------------------

    lower = np.array([
        0,
        150,
        150
    ])

    upper = np.array([
        180,
        255,
        255
    ])

    mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    # -----------------------------------------------------
    # MORPHOLOGICAL CLEANING
    # -----------------------------------------------------

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 5)
    )

    clean_mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    clean_mask = cv2.morphologyEx(
        clean_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    valid_pixels = (
        clean_mask > 0
    )

    # -----------------------------------------------------
    # PRESSURE STRENGTH FROM HUE
    # -----------------------------------------------------

    pressure_strength = np.zeros_like(
        hue
    )

    pressure_strength[valid_pixels] = np.abs(
        120.0 -
        hue[valid_pixels]
    )

    # -----------------------------------------------------
    # NORMALIZATION
    # -----------------------------------------------------

    s_norm = (
        saturation.astype(np.float32)
        / 255.0
    )

    v_norm = (
        value.astype(np.float32)
        / 255.0
    )

    # -----------------------------------------------------
    # FINAL PRESSURE MAP
    # -----------------------------------------------------

    pressure_map = (
        pressure_strength *
        s_norm *
        v_norm
    )

    pressure_map[
        ~valid_pixels
    ] = 0

    return pressure_map, valid_pixels


# =========================================================
# CALCULATE ROW-WISE COP AND MAX
# =========================================================

def calculate_row_points(
    pressure_map,
    mask_side,
    band=BAND,
    step=STEP,
    threshold_ratio=THRESHOLD_RATIO
):

    height, width = pressure_map.shape

    cop_points = []
    max_points = []

    # -----------------------------------------------------
    # Scan horizontal bands
    # -----------------------------------------------------

    for y in range(
        0,
        height - band,
        step
    ):

        band_pressure = pressure_map[
            y:y + band
        ]

        band_mask = mask_side[
            y:y + band
        ]

        # -------------------------------------------------
        # Valid pixels
        # -------------------------------------------------

        valid = (
            band_mask &
            (band_pressure > 0)
        )

        if np.count_nonzero(valid) < 10:
            continue

        # -------------------------------------------------
        # Coordinates
        # -------------------------------------------------

        ys, xs = np.where(valid)

        # -------------------------------------------------
        # Pressure values
        # -------------------------------------------------

        pressures = band_pressure[
            ys,
            xs
        ]

        total_pressure = pressures.sum()

        if total_pressure <= 0:
            continue

        # =================================================
        # ROW COP
        # =================================================

        cop_x = int(
            np.sum(
                xs * pressures
            ) / total_pressure
        )

        cop_y = int(
            np.sum(
                ys * pressures
            ) / total_pressure
        ) + y

        cop_points.append(
            (
                cop_x,
                cop_y
            )
        )

        # =================================================
        # ROW MAXIMUM PRESSURE
        # =================================================

        max_pressure = pressures.max()

        keep = (
            pressures >=
            threshold_ratio * max_pressure
        )

        if np.count_nonzero(keep) == 0:
            continue

        max_x = int(
            np.average(
                xs[keep],
                weights=pressures[keep]
            )
        )

        max_y = int(
            np.average(
                ys[keep],
                weights=pressures[keep]
            )
        ) + y

        max_points.append(
            (
                max_x,
                max_y
            )
        )

    return cop_points, max_points


# =========================================================
# CALCULATE SINGLE FOOT COP
#
# This is different from row-wise COP.
#
# One final COP point is calculated for the entire foot.
# =========================================================

def calculate_foot_cop(
    pressure_map,
    foot_mask
):

    valid = (
        foot_mask &
        (pressure_map > 0)
    )

    if np.count_nonzero(valid) == 0:
        return None

    ys, xs = np.where(valid)

    pressures = pressure_map[
        ys,
        xs
    ]

    total_pressure = pressures.sum()

    if total_pressure <= 0:
        return None

    cop_x = (
        np.sum(
            xs * pressures
        ) /
        total_pressure
    )

    cop_y = (
        np.sum(
            ys * pressures
        ) /
        total_pressure
    )

    return (
        int(round(cop_x)),
        int(round(cop_y))
    )


# =========================================================
# CALCULATE COMBINED CG
#
# Pressure-weighted centroid of both feet together.
# =========================================================

def calculate_combined_cg(
    pressure_map,
    left_mask,
    right_mask
):

    whole_mask = (
        left_mask |
        right_mask
    )

    valid = (
        whole_mask &
        (pressure_map > 0)
    )

    if np.count_nonzero(valid) == 0:
        return None

    ys, xs = np.where(valid)

    pressures = pressure_map[
        ys,
        xs
    ]

    total_pressure = pressures.sum()

    if total_pressure <= 0:
        return None

    cg_x = (
        np.sum(
            xs * pressures
        ) /
        total_pressure
    )

    cg_y = (
        np.sum(
            ys * pressures
        ) /
        total_pressure
    )

    return (
        int(round(cg_x)),
        int(round(cg_y))
    )


# =========================================================
# DRAW LINE BETWEEN POINTS
# =========================================================

def draw_point_line(image, points, thickness=THICKNESS):
    """Draw a COP / MAX trace with the user-configured colour. Every point is drawn (no line-count limit).

    The thickness follows the image size (see overlay_scale) so the trace stays visible when the
    image is shown scaled down in the app.
    """
    try:
        import app_settings
        color_hex = app_settings.get("cop_line_color", "#00d4ff")
        color_rgb = tuple(int(color_hex.lstrip("#")[i:i+2], 16) for i in (0,2,4))
        color = (color_rgb[2], color_rgb[1], color_rgb[0])
    except Exception:
        color = (255, 0, 255)
    thickness = max(int(thickness), int(round(overlay_scale(image) * 3)))
    for i in range(1, len(points)):
        cv2.line(image, points[i - 1], points[i], color, thickness, cv2.LINE_AA)


def overlay_scale(image):
    """Size factor for annotations: 1.0 at 480 px, so markers / labels / traces look the same at any image size."""
    h, w = image.shape[:2]
    return max(1.0, min(h, w) / 480.0)


# =========================================================
# DRAW SINGLE POINT
# =========================================================

def draw_labeled_point(
    image,
    point,
    label,
    point_color,
    radius=8,
    label_position="above",
    configured_colour=True,
):
    """Round marker with a black ring and a readable label on a dark pill.

    Sizes follow the image size (overlay_scale), so the marker and its text are as easy to see on a
    480 px frame as on any other size. label_position: "above" | "below" (centred on the marker);
    the label is kept inside the image. configured_colour=False keeps `point_color` (used for the
    Combined CG marker so it never looks like a foot COP).
    """

    if point is None:
        return

    x, y = int(point[0]), int(point[1])
    s = overlay_scale(image)
    h, w = image.shape[:2]

    if configured_colour:
        try:
            import app_settings
            hex_color = app_settings.get("cop_point_color", "#ff4b4b")
            rgb = tuple(int(hex_color.lstrip("#")[i:i+2], 16) for i in (0, 2, 4))
            point_color = (rgb[2], rgb[1], rgb[0])
        except Exception:
            pass

    r = max(5, int(round(radius * s)))
    ring = max(2, int(round(2 * s)))
    cv2.circle(image, (x, y), r + ring, (0, 0, 0), -1, cv2.LINE_AA)       # black ring
    cv2.circle(image, (x, y), r, point_color, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), max(1, r // 4), (255, 255, 255), -1, cv2.LINE_AA)   # centre dot

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55 * s
    thick = max(1, int(round(1.4 * s)))
    (tw, th), base = cv2.getTextSize(label, font, scale, thick)
    pad = max(3, int(round(3 * s)))
    gap = r + ring + max(3, int(round(3 * s)))
    tx = min(max(x - tw // 2, pad), max(w - tw - pad, pad))
    if label_position == "below":
        ty = y + gap + th
    else:
        ty = y - gap - base
    ty = min(max(ty, th + pad), h - base - pad)
    overlay = image.copy()
    cv2.rectangle(overlay, (tx - pad, ty - th - pad), (tx + tw + pad, ty + base + pad), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, image, 0.28, 0, image)
    cv2.putText(image, label, (tx, ty), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


# =========================================================
# PROCESS ONE STATIC IMAGE
#
# THIS IS THE MAIN FUNCTION YOU WILL CALL FROM GUI
# =========================================================

def process_static_image(
    file_path,
    output_folder
):

    # =====================================================
    # CHECK INPUT
    # =====================================================

    if not file_path:

        return {
            "success": False,
            "error": "No image path supplied."
        }

    if not os.path.isfile(file_path):

        return {
            "success": False,
            "error": f"Image does not exist:\n{file_path}"
        }

    # =====================================================
    # READ IMAGE
    # =====================================================

    image = cv2.imread(
        file_path
    )

    if image is None:

        return {
            "success": False,
            "error": f"Could not read image:\n{file_path}"
        }

    # =====================================================
    # CREATE OUTPUT DIRECTORY
    # =====================================================

    os.makedirs(
        output_folder,
        exist_ok=True
    )

    # =====================================================
    # FILE NAME
    # =====================================================

    base_name = os.path.splitext(
        os.path.basename(file_path)
    )[0]

    # =====================================================
    # OUTPUT PATHS
    # =====================================================

    cop_output_path = os.path.join(
        output_folder,
        f"{base_name}_COP.png"
    )

    max_output_path = os.path.join(
        output_folder,
        f"{base_name}_MAX.png"
    )

    cop_cg_output_path = os.path.join(
        output_folder,
        f"{base_name}_COP_CG.png"
    )

    # =====================================================
    # BUILD PRESSURE MAP
    # =====================================================

    pressure_map, valid_pixels = (
        build_pressure_map(
            image
        )
    )

    # =====================================================
    # IMAGE SIZE
    # =====================================================

    height, width = image.shape[:2]

    # =====================================================
    # COORDINATES
    # =====================================================

    y_indices, x_indices = np.indices(
        (
            height,
            width
        )
    )

    # =====================================================
    # LEFT / RIGHT FOOT
    # =====================================================

    mid_x = width // 2

    left_mask = (
        (x_indices < mid_x) &
        valid_pixels
    )

    right_mask = (
        (x_indices >= mid_x) &
        valid_pixels
    )

    # =====================================================
    # CALCULATE ROW-WISE COP/MAX
    # =====================================================

    left_cop_points, left_max_points = (
        calculate_row_points(
            pressure_map,
            left_mask
        )
    )

    right_cop_points, right_max_points = (
        calculate_row_points(
            pressure_map,
            right_mask
        )
    )

    # =====================================================
    # CALCULATE SINGLE COP FOR EACH FOOT
    # =====================================================

    left_cop = calculate_foot_cop(
        pressure_map,
        left_mask
    )

    right_cop = calculate_foot_cop(
        pressure_map,
        right_mask
    )

    # =====================================================
    # CALCULATE COMBINED CG
    # =====================================================

    combined_cg = calculate_combined_cg(
        pressure_map,
        left_mask,
        right_mask
    )

    

    # =====================================================
    # IMAGE 2
    #
    # ROW-WISE MAX
    # =====================================================

    max_image = image.copy()

    draw_point_line(
        max_image,
        left_max_points
    )

    draw_point_line(
        max_image,
        right_max_points
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    cv2.imwrite(
        max_output_path,
        max_image
    )

    # =====================================================
    # IMAGE 1
    #
    # ROW-WISE COP
    # =====================================================

    cop_image = image.copy()

    draw_point_line(
        cop_image,
        left_cop_points
    )

    draw_point_line(
        cop_image,
        right_cop_points
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    cv2.imwrite(
        cop_output_path,
        cop_image
    )    
    # =====================================================
    # IMAGE 3
    #
    # LEFT COP
    # RIGHT COP
    # COMBINED CG
    #
    # THREE POINTS
    # =====================================================

    cop_cg_image = cop_image.copy()      # (v35: was an alias of cop_image)

    # -----------------------------------------------------
    # Left COP
    # -----------------------------------------------------

    draw_labeled_point(
        cop_cg_image,
        left_cop,
        "Left COP",
        (255, 0, 0)
    )

    # -----------------------------------------------------
    # Right COP
    # -----------------------------------------------------

    draw_labeled_point(
        cop_cg_image,
        right_cop,
        "Right COP",
        (0, 255, 0)
    )

    # -----------------------------------------------------
    # Combined CG
    # -----------------------------------------------------

    draw_labeled_point(
        cop_cg_image,
        combined_cg,
        "Combined CG",
        (0, 215, 255),
        label_position="below",
        configured_colour=False
    )

    # -----------------------------------------------------
    # Save
    # -----------------------------------------------------

    cv2.imwrite(
        cop_cg_output_path,
        cop_cg_image
    )

    # =====================================================
    # DEVIATION OF COMBINED CG FROM IMAGE CENTER
    # =====================================================

    center_x = width / 2.0
    center_y = height / 2.0

    if combined_cg is not None:

        cg_x, cg_y = combined_cg

        dev_x = cg_x - center_x
        dev_y = cg_y - center_y

    else:

        dev_x = None
        dev_y = None

    # =====================================================
    # RETURN EVERYTHING
    # =====================================================

    return {

        "success": True,

        # ---------------------------------------------
        # Three output images
        # ---------------------------------------------

        "cop_image": cop_output_path,

        "max_image": max_output_path,

        "cop_cg_image": cop_cg_output_path,

        "frame_image": file_path,

    }
# ---------------------------------------------
        # Three important points
        # ---------------------------------------------

'''"left_cop": left_cop,

        "right_cop": right_cop,

        "combined_cg": combined_cg,

        # ---------------------------------------------
        # CG coordinates
        # ---------------------------------------------

        "cg_x": (
            combined_cg[0]
            if combined_cg is not None
            else None
        ),

        "cg_y": (
            combined_cg[1]
            if combined_cg is not None
            else None
        ),

        # ---------------------------------------------
        # Image center
        # ---------------------------------------------

        "center_x": center_x,

        "center_y": center_y,

        # ---------------------------------------------
        # CG deviation
        # ---------------------------------------------

        "dev_x": dev_x,

        "dev_y": dev_y,

        # ---------------------------------------------
        # Row-wise data
        # ---------------------------------------------

        "left_cop_points": left_cop_points,

        "right_cop_points": right_cop_points,

        "left_max_points": left_max_points,

        "right_max_points": right_max_points'''


# =========================================================
# SIMPLE TEST
# =========================================================

if __name__ == "__main__":

    INPUT_IMAGE = (
        r"research internship\example.png"
    )

    OUTPUT_FOLDER = (
        r"research internship\Static_Test_Output"
    )

    result = process_static_image(
        file_path=INPUT_IMAGE,
        output_folder=OUTPUT_FOLDER
    )

    if result["success"]:

        print()
        print("=" * 60)
        print("STATIC IMAGE PROCESSING COMPLETE")
        print("=" * 60)

        print(
            "COP image:"
        )
        print(
            result["cop_image"]
        )

        print(
            "\nMAX image:"
        )
        print(
            result["max_image"]
        )

        print(
            "\nCOP + CG image:"
        )
        print(
            result["cop_cg_image"]
        )

        print(
            "\nLeft COP:"
        )
        print(
            result["left_cop"]
        )

        print(
            "\nRight COP:"
        )
        print(
            result["right_cop"]
        )

        print(
            "\nCombined CG:"
        )
        print(
            result["combined_cg"]
        )

    else:

        print(
            "ERROR:"
        )
        print(
            result["error"]
        )