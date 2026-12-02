import os
import cv2
import numpy as np
import csv
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull


# =========================================================
# SETTINGS
# =========================================================

convex = True
highlight_points = False
thickness = 3


# =========================================================
# COP + MAX PRESSURE FUNCTION
# =========================================================

def max_cop(
    pressure_map,
    left_mask,
    right_mask,
    cop_annotated,
    max_annotated,
    cop_output_path,
    max_output_path,
    band=5,
    step=3,
    threshold_ratio=0.90
):

    height, width = pressure_map.shape

    # =====================================================
    # PROCESS ONE FOOT
    # =====================================================

    def process(mask_side):

        # -------------------------------------------------
        # Store COP points for this foot
        # -------------------------------------------------

        cop_points = []

        # -------------------------------------------------
        # Store MAX points for this foot
        # -------------------------------------------------

        max_points = []

        # =================================================
        # SCAN HORIZONTAL BANDS
        # =================================================

        for y in range(
            0,
            height - band,
            step
        ):

            # --------------------------------------------
            # Extract horizontal band
            # --------------------------------------------

            band_pressure = pressure_map[
                y:y + band
            ]

            band_mask = mask_side[
                y:y + band
            ]

            # --------------------------------------------
            # Valid pixels
            # --------------------------------------------

            valid = (
                band_mask &
                (band_pressure > 0)
            )

            if np.count_nonzero(valid) < 10:
                continue

            # --------------------------------------------
            # Coordinates
            # --------------------------------------------

            ys, xs = np.where(valid)

            # --------------------------------------------
            # Pressure values
            # --------------------------------------------

            pressures = band_pressure[
                ys,
                xs
            ]

            total_pressure = pressures.sum()

            if total_pressure <= 0:
                continue

            # ============================================
            # ROW COP
            # ============================================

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

            # --------------------------------------------
            # Save COP point
            # --------------------------------------------

            cop_points.append(
                (
                    cop_x,
                    cop_y
                )
            )

            # ============================================
            # MAXIMUM PRESSURE REGION
            # ============================================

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

            # --------------------------------------------
            # Save MAX point
            # --------------------------------------------

            max_points.append(
                (
                    max_x,
                    max_y
                )
            )

        # =================================================
        # DRAW COP POINTS
        # =================================================
        try:
            import app_settings
            def _bgr(key, fallback):
                value = str(app_settings.get(key, "")).strip().lstrip("#")
                if len(value) == 6:
                    rgb = tuple(int(value[j:j+2], 16) for j in (0, 2, 4))
                    return (rgb[2], rgb[1], rgb[0])
                return fallback
            cop_line_color = _bgr("spot_line_color", (255, 0, 255))
            cop_point_color = _bgr("spot_point_color", (255, 0, 255))
        except Exception:
            cop_line_color, cop_point_color = (255, 0, 255), (255, 0, 255)
        # every row-wise COP / MAX point is drawn - the number of plotted lines is no longer limited

        # Uncomment if individual COP points are required.
        #
        for point in cop_points:
            cv2.circle(cop_annotated, point, 2, cop_point_color, -1)

        # =================================================
        # DRAW LINES BETWEEN ADJACENT COP POINTS
        # =================================================

        for i in range(
            1,
            len(cop_points)
        ):

            previous_point = cop_points[
                i - 1
            ]

            current_point = cop_points[
                i
            ]

            cv2.line(
                cop_annotated,
                previous_point,
                current_point,
                cop_line_color,
                thickness
            )

        # =================================================
        # DRAW MAX POINTS
        # =================================================

        # Uncomment if individual MAX points are required.
        #
        # for point in max_points:
        #     cv2.circle(
        #         max_annotated,
        #         point,
        #         2,
        #         (0, 255, 0),
        #         -1
        #     )

        # =================================================
        # DRAW LINES BETWEEN ADJACENT MAX POINTS
        # =================================================

        for i in range(
            1,
            len(max_points)
        ):

            previous_point = max_points[
                i - 1
            ]

            current_point = max_points[
                i
            ]

            cv2.line(
                max_annotated,
                previous_point,
                current_point,
                cop_line_color,
                thickness
            )

    # =====================================================
    # PROCESS LEFT FOOT
    # =====================================================

    process(
        left_mask
    )

    # =====================================================
    # PROCESS RIGHT FOOT
    # =====================================================

    process(
        right_mask
    )

    # =====================================================
    # OVERALL CENTER OF GRAVITY
    #
    # Weighted centroid of pressure across the WHOLE image
    # (both feet combined).
    # =====================================================

    cg_x = None
    cg_y = None

    # v26: per-foot COPs are also returned (they were only drawn before)
    left_cop = None
    right_cop = None

    # =====================================================
    # LEFT FOOT COP
    # =====================================================

    left_valid = (
        left_mask &
        (pressure_map > 0)
    )

    if np.count_nonzero(left_valid) > 0:

        left_ys, left_xs = np.where(
            left_valid
        )

        left_pressures = pressure_map[
            left_ys,
            left_xs
        ]

        left_total_pressure = left_pressures.sum()

        if left_total_pressure > 0:

            left_cop_x = int(
                np.sum(
                    left_xs * left_pressures
                ) / left_total_pressure
            )

            left_cop_y = int(
                np.sum(
                    left_ys * left_pressures
                ) / left_total_pressure
            )

            left_cop = (left_cop_x, left_cop_y)

            cv2.circle(
                cop_annotated,
                (left_cop_x, left_cop_y),
                6,
                (255, 0, 0),          # Blue (BGR)
                -1
            )

    # =====================================================
    # RIGHT FOOT COP
    # =====================================================

    right_valid = (
        right_mask &
        (pressure_map > 0)
    )

    if np.count_nonzero(right_valid) > 0:

        right_ys, right_xs = np.where(
            right_valid
        )

        right_pressures = pressure_map[
            right_ys,
            right_xs
        ]

        right_total_pressure = right_pressures.sum()

        if right_total_pressure > 0:

            right_cop_x = int(
                np.sum(
                    right_xs * right_pressures
                ) / right_total_pressure
            )

            right_cop_y = int(
                np.sum(
                    right_ys * right_pressures
                ) / right_total_pressure
            )

            right_cop = (right_cop_x, right_cop_y)

            cv2.circle(
                cop_annotated,
                (right_cop_x, right_cop_y),
                6,
                (255, 0, 0),          # Blue (BGR)
                -1
            )

    # =====================================================
    # COMBINED CG
    # =====================================================

    whole_image_mask = (
        left_mask |
        right_mask
    )

    cg_valid = (
        whole_image_mask &
        (pressure_map > 0)
    )

    if np.count_nonzero(cg_valid) > 0:

        cg_ys, cg_xs = np.where(
            cg_valid
        )

        cg_pressures = pressure_map[
            cg_ys,
            cg_xs
        ]

        cg_total_pressure = cg_pressures.sum()

        if cg_total_pressure > 0:

            # Preserve sub-pixel precision for CG variation calculations.
            # Round stored/returned values to 3 decimal places; only convert
            # to integer coordinates when drawing on the OpenCV image.
            cg_x = round(float(
                np.sum(
                    cg_xs * cg_pressures
                ) / cg_total_pressure
            ), 3)

            cg_y = round(float(
                np.sum(
                    cg_ys * cg_pressures
                ) / cg_total_pressure
            ), 3)

            cv2.circle(
                cop_annotated,
                (int(round(cg_x)), int(round(cg_y))),
                6,
                (0, 0, 255),          # Red (BGR)
                -1
            )

    # =====================================================
    # LEFT FOOT MAX
    # Individual maximum-pressure point
    # =====================================================

    if np.count_nonzero(left_valid) > 0:

        left_max_pressures = pressure_map[
            left_valid
        ]

        left_peak_pressure = left_max_pressures.max()

        left_keep = (
            left_max_pressures >=
            threshold_ratio * left_peak_pressure
        )

        if np.count_nonzero(left_keep) > 0:

            left_max_x = int(
                np.average(
                    left_xs[left_keep],
                    weights=left_max_pressures[left_keep]
                )
            )

            left_max_y = int(
                np.average(
                    left_ys[left_keep],
                    weights=left_max_pressures[left_keep]
                )
            )

            cv2.circle(
                max_annotated,
                (left_max_x, left_max_y),
                6,
                (255, 0, 0),          # Blue (BGR)
                -1
            )

    # =====================================================
    # RIGHT FOOT MAX
    # Individual maximum-pressure point
    # =====================================================

    if np.count_nonzero(right_valid) > 0:

        right_max_pressures = pressure_map[
            right_valid
        ]

        right_peak_pressure = right_max_pressures.max()

        right_keep = (
            right_max_pressures >=
            threshold_ratio * right_peak_pressure
        )

        if np.count_nonzero(right_keep) > 0:

            right_max_x = int(
                np.average(
                    right_xs[right_keep],
                    weights=right_max_pressures[right_keep]
                )
            )

            right_max_y = int(
                np.average(
                    right_ys[right_keep],
                    weights=right_max_pressures[right_keep]
                )
            )

            cv2.circle(
                max_annotated,
                (right_max_x, right_max_y),
                6,
                (255, 0, 0),          # Blue (BGR)
                -1
            )

    # =====================================================
    # COMBINED MAX
    # Both feet combined
    # =====================================================

    if np.count_nonzero(cg_valid) > 0:

        combined_max_pressures = pressure_map[
            cg_valid
        ]

        combined_peak_pressure = combined_max_pressures.max()

        combined_keep = (
            combined_max_pressures >=
            threshold_ratio * combined_peak_pressure
        )

        if np.count_nonzero(combined_keep) > 0:

            combined_max_x = int(
                np.average(
                    cg_xs[combined_keep],
                    weights=combined_max_pressures[combined_keep]
                )
            )

            combined_max_y = int(
                np.average(
                    cg_ys[combined_keep],
                    weights=combined_max_pressures[combined_keep]
                )
            )

            cv2.circle(
                max_annotated,
                (combined_max_x, combined_max_y),
                6,
                (0, 0, 255),          # Red (BGR)
                -1
            )

    # =====================================================
    # SAVE OUTPUTS
    # =====================================================

    cv2.imwrite(
        cop_output_path,
        cop_annotated
    )

    cv2.imwrite(
        max_output_path,
        max_annotated
    )

    # =====================================================
    # RETURN CG COORDINATES
    # =====================================================

    return (
        cg_x,
        cg_y,
        left_cop,
        right_cop
    )


# =========================================================
# BUILD PRESSURE MAP
# =========================================================

def build_pressure_map(
    image
):

    # -----------------------------------------------------
    # HSV
    # -----------------------------------------------------

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    hue = hsv[
        :, :, 0
    ].astype(
        np.float32
    )

    saturation = hsv[
        :, :, 1
    ]

    value = hsv[
        :, :, 2
    ]

    # =====================================================
    # FOOTPRINT MASK
    # =====================================================

    # Require:
    # Saturation >= 150
    # Value      >= 150
    #
    # This removes the dark-blue background.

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

    # =====================================================
    # PRESSURE STRENGTH
    # =====================================================

    pressure_strength = np.zeros_like(
        hue
    )

    pressure_strength[
        valid_pixels
    ] = np.abs(
        120.0 -
        hue[
            valid_pixels
        ]
    )

    # =====================================================
    # NORMALIZATION
    # =====================================================

    s_norm = (
        saturation.astype(
            np.float32
        ) / 255.0
    )

    v_norm = (
        value.astype(
            np.float32
        ) / 255.0
    )

    # =====================================================
    # PRESSURE MAP
    # =====================================================

    pressure_map = (
        pressure_strength *
        s_norm *
        v_norm
    )

    pressure_map[
        ~valid_pixels
    ] = 0

    return (
        pressure_map,
        valid_pixels
    )


# =========================================================
# PROCESS ONE IMAGE
# =========================================================

def process_image(
    input_path,
    cop_output_path,
    max_output_path
):

    # =====================================================
    # READ IMAGE
    # =====================================================

    image = cv2.imread(
        input_path
    )

    if image is None:

        print(
            f"[SKIPPED] Could not read:\n"
            f"{input_path}"
        )

        return {
            "success": False,
            "cg_x": None,
            "cg_y": None,
            "center_x": None,
            "center_y": None,
            "dev_x": None,
            "dev_y": None
        }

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

    height, width = (
        image.shape[:2]
    )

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
    # LEFT / RIGHT SPLIT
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
    # CREATE SEPARATE OUTPUT IMAGES
    # =====================================================

    cop_annotated = image.copy()

    max_annotated = image.copy()

    # =====================================================
    # CREATE OUTPUT DIRECTORIES
    # =====================================================

    cop_output_dir = os.path.dirname(
        cop_output_path
    )

    if cop_output_dir:
        os.makedirs(
            cop_output_dir,
            exist_ok=True
        )

    max_output_dir = os.path.dirname(
        max_output_path
    )

    if max_output_dir:
        os.makedirs(
            max_output_dir,
            exist_ok=True
        )

    # =====================================================
    # RUN COP + MAX ANALYSIS
    # =====================================================

    cg_x, cg_y, left_cop, right_cop = max_cop(
        pressure_map=pressure_map,

        left_mask=left_mask,

        right_mask=right_mask,

        cop_annotated=cop_annotated,

        max_annotated=max_annotated,

        cop_output_path=cop_output_path,

        max_output_path=max_output_path,

        band=5,

        step=3,

        threshold_ratio=0.90
    )

    # =====================================================
    # DEVIATION OF CG FROM FRAME CENTER
    # =====================================================

    center_x = width / 2.0

    center_y = height / 2.0

    if cg_x is not None and cg_y is not None:

        dev_x = cg_x - center_x

        dev_y = cg_y - center_y

    else:

        dev_x = None

        dev_y = None

    def _dev(point):
        if point is None:
            return None, None
        return point[0] - center_x, point[1] - center_y

    left_dev_x, left_dev_y = _dev(left_cop)
    right_dev_x, right_dev_y = _dev(right_cop)

    return {
        "success": True,
        "cg_x": cg_x,
        "cg_y": cg_y,
        "center_x": center_x,
        "center_y": center_y,
        "dev_x": dev_x,
        "dev_y": dev_y,
        "left_dev_x": left_dev_x,
        "left_dev_y": left_dev_y,
        "right_dev_x": right_dev_x,
        "right_dev_y": right_dev_y,
    }


def _process_image_job(job):
    """One image -> process_image() result (module level so a worker process can run it)."""
    input_path, cop_output_path, max_output_path = job[0], job[1], job[2]
    return process_image(
        input_path=input_path,
        cop_output_path=cop_output_path,
        max_output_path=max_output_path
    )


# =========================================================
# PROCESS COMPLETE DATASET
# =========================================================

def process_dataset(
    input_root,
    cop_output_root,
    max_output_root,
    image_path=None,
    csv_path=None
):

    # =====================================================
    # SUPPORTED IMAGE TYPES
    # =====================================================

    image_extensions = (
        ".png",
        ".jpg",
        ".jpeg",
        ".bmp",
        ".tif",
        ".tiff"
    )

    total = 0

    successful = 0

    skipped = 0

    # =====================================================
    # COLLECT CG COORDINATES
    # =====================================================

    cg_records = []

    # =====================================================
    # WALK THROUGH DATASET
    #
    # 1. collect every image (folders are created here, in order)
    # 2. process the images on a pool of worker processes - process_image() is
    #    independent per image and its output files are named per image
    # 3. build the CG records IN THE SAME ORDER as the images (below), so the
    #    CSV and the plot are identical to a serial run
    # =====================================================

    jobs = []

    for root, dirs, files in os.walk(
        input_root
    ):

        for filename in sorted(
            files
        ):

            if not filename.lower().endswith(
                image_extensions
            ):
                continue

            input_path = os.path.join(root, filename)
            relative_dir = os.path.relpath(root, input_root)

            cop_output_dir = (
                cop_output_root if relative_dir == "."
                else os.path.join(cop_output_root, relative_dir)
            )
            max_output_dir = (
                max_output_root if relative_dir == "."
                else os.path.join(max_output_root, relative_dir)
            )

            os.makedirs(cop_output_dir, exist_ok=True)
            os.makedirs(max_output_dir, exist_ok=True)

            jobs.append((
                input_path,
                os.path.join(cop_output_dir, filename),
                os.path.join(max_output_dir, filename),
                relative_dir,
                filename,
            ))

    from core import parallel

    outcomes = parallel.map_ordered(_process_image_job, jobs)

    for job, success in zip(jobs, outcomes):

        input_path, cop_output_path, max_output_path, relative_dir, filename = job

        total += 1

        print(
            f"\n[{total}] Processed:"
        )

        print(
            f"    Input : {input_path}"
        )

        if True:

            # =================================================
            # RESULT
            # =================================================

            if success["success"]:

                PHYSICAL_WIDTH_MM = 300.0

                PHYSICAL_HEIGHT_MM = 300.0

                width_px = (
                    success["center_x"] * 2.0
                )

                height_px = (
                    success["center_y"] * 2.0
                )

                mm_per_px_x = (
                    PHYSICAL_WIDTH_MM / width_px
                    if width_px > 0
                    else 1.0
                )

                mm_per_px_y = (
                    PHYSICAL_HEIGHT_MM / height_px
                    if height_px > 0
                    else 1.0
                )

                if success["dev_x"] is not None:

                    dev_x_values = (
                        success["dev_x"] *
                        mm_per_px_x
                    )

                    dev_y_values = (
                        success["dev_y"] *
                        mm_per_px_y
                    )

                else:

                    dev_x_values = None

                    dev_y_values = None

                def _mm(value, scale):
                    return value * scale if value is not None else None

                successful += 1

                print(
                    f"    COP   : {cop_output_path}"
                )

                print(
                    f"    MAX   : {max_output_path}"
                )

                # =========================================
                # RECORD CG COORDINATE
                # =========================================

                cg_records.append(
                    {
                        "filename": (
                            os.path.join(
                                relative_dir,
                                filename
                            )
                            if relative_dir != "."
                            else filename
                        ),

                        "cg_x": success["cg_x"],

                        "cg_y": success["cg_y"],

                        "center_x": success["center_x"],

                        "center_y": success["center_y"],

                        "dev_x": success["dev_x"],

                        "dev_y": success["dev_y"],

                        "Deviation_x_mm": dev_x_values,

                        "Deviation_y_mm": dev_y_values,

                        # v26: left / right foot COP, same frame centre and mm scale
                        "Left_COP_x_mm": _mm(success.get("left_dev_x"), mm_per_px_x),
                        "Left_COP_y_mm": _mm(success.get("left_dev_y"), mm_per_px_y),
                        "Right_COP_x_mm": _mm(success.get("right_dev_x"), mm_per_px_x),
                        "Right_COP_y_mm": _mm(success.get("right_dev_y"), mm_per_px_y),
                    }
                )

            else:

                skipped += 1

    # =====================================================
    # SUMMARY
    # =====================================================

    print(
        "\n" + "=" * 60
    )

    print(
        "PROCESSING COMPLETED"
    )

    print(
        "=" * 60
    )

    print(
        f"Total images   : {total}"
    )

    print(
        f"Processed      : {successful}"
    )

    print(
        f"Skipped        : {skipped}"
    )

    print(
        "\nCOP output:"
    )

    print(
        cop_output_root
    )

    print(
        "\nMAX output:"
    )

    print(
        max_output_root
    )

    # =====================================================
    # SAVE CG COORDINATES TO CSV
    # =====================================================

    if csv_path is None:

        csv_path = os.path.join(
            cop_output_root,
            "cg_coordinates.csv"
        )

    os.makedirs(
        os.path.dirname(
            csv_path
        ) or ".",
        exist_ok=True
    )

    with open(
        csv_path,
        mode="w",
        newline=""
    ) as csv_file:

        writer = csv.writer(
            csv_file
        )

        writer.writerow(
            [
                "filename",
                "cg_x",
                "cg_y",
                "center_x",
                "center_y",
                "dev_x",
                "dev_y",
                "Deviation_x_mm",
                "Deviation_y_mm",
                "Left_COP_x_mm",
                "Left_COP_y_mm",
                "Right_COP_x_mm",
                "Right_COP_y_mm"
            ]
        )

        for record in cg_records:

            writer.writerow(
                [
                    record["filename"],
                    record["cg_x"],
                    record["cg_y"],
                    record["center_x"],
                    record["center_y"],
                    record["dev_x"],
                    record["dev_y"],
                    record["Deviation_x_mm"],
                    record["Deviation_y_mm"],
                    record["Left_COP_x_mm"],
                    record["Left_COP_y_mm"],
                    record["Right_COP_x_mm"],
                    record["Right_COP_y_mm"]
                ]
            )

    print(
        "\nCG coordinates CSV:"
    )

    print(
        csv_path
    )

    # =====================================================
    # PLOT: CG DEVIATION LOCUS FROM FRAME CENTER
    # =====================================================

    if image_path is None:

        image_path = os.path.join(
            cop_output_root,
            "cg_deviation_locus.png"
        )

    valid_records = [
        record
        for record in cg_records
        if record["dev_x"] is not None
        and record["dev_y"] is not None
    ]

    if len(valid_records) > 0:

        # ---------------------------------------------
        # READ DEVIATION POINTS BACK FROM CSV
        # ---------------------------------------------

        dev_x_values = []

        dev_y_values = []

        with open(
            csv_path,
            mode="r",
            newline=""
        ) as csv_file:

            reader = csv.DictReader(
                csv_file
            )

            for row in reader:

                if (
                    row["Deviation_x_mm"] == ""
                    or row["Deviation_y_mm"] == ""
                ):
                    continue

                dev_x_values.append(
                    float(
                        row["Deviation_x_mm"]
                    )
                )

                dev_y_values.append(
                    float(
                        row["Deviation_y_mm"]
                    )
                )

        dev_x_values = np.array(
            dev_x_values
        )

        dev_y_values = np.array(
            dev_y_values
        )

        if len(dev_x_values) == 0:
            print(
                "\n[Warning] No valid deviation values found."
            )
            return

        # ---------------------------------------------
        # SYMMETRIC WINDOW
        # ---------------------------------------------

        max_deviation = max(
            max(
                abs(value)
                for value in dev_x_values
            ),
            max(
                abs(value)
                for value in dev_y_values
            )
        )

        if max_deviation == 0:

            max_deviation = 10

        plot_limit = (
            max_deviation * 1.15
        )

        plt.figure(
            figsize=(7, 7)
        )

        # ---------------------------------------------
        # TRANSLUCENT CONVEX HULL
        # ---------------------------------------------

        if convex is True:

            hull_x_values = (
                dev_x_values[2:-2]
            )

            hull_y_values = (
                dev_y_values[2:-2]
            )

            hull_points = np.column_stack(
                (
                    hull_x_values,
                    hull_y_values
                )
            )

            if len(hull_points) >= 3:

                try:

                    hull = ConvexHull(
                        hull_points
                    )

                    hull_vertices = (
                        hull_points[
                            hull.vertices
                        ]
                    )

                    polygon = plt.Polygon(
                        hull_vertices,
                        closed=True,
                        facecolor="blue",
                        edgecolor="blue",
                        alpha=0.15,
                        linewidth=1,
                        label="Sway area (convex hull)"
                    )

                    plt.gca().add_patch(
                        polygon
                    )

                except Exception as hull_error:

                    print(
                        f"[Warning] Could not compute convex hull: "
                        f"{hull_error}"
                    )

            else:

                print(
                    "\n[Warning] Fewer than 3 points - "
                    "skipping convex hull polygon."
                )

            # ---------------------------------------------
            # CG DEVIATION PATH (lines by default; points
            # only with highlight_points, as without hull)
            # ---------------------------------------------

            plt.plot(
                dev_x_values[2:-2],
                dev_y_values[2:-2],
                color="blue",
                linewidth=1,
                label="CG deviation path"
            )

            if highlight_points:

                plt.scatter(
                    dev_x_values[2:-2],
                    dev_y_values[2:-2],
                    color="blue",
                    s=10,
                    label="CG deviation"
                )

        else:

            line_x_values = (
                dev_x_values[2:-2]
            )

            line_y_values = (
                dev_y_values[2:-2]
            )

            plt.plot(
                line_x_values,
                line_y_values,
                color="blue",
                linewidth=1,
                label="CG deviation path"
            )

            if highlight_points:

                plt.scatter(
                    line_x_values,
                    line_y_values,
                    color="blue",
                    s=10,
                    label="CG deviation"
                )

        # ---------------------------------------------
        # FRAME CENTER
        # ---------------------------------------------

        plt.scatter(
            [0],
            [0],
            color="black",
            marker="x",
            s=100,
            label="Frame center"
        )

        plt.xlim(
            -plot_limit,
            plot_limit
        )

        plt.ylim(
            -plot_limit,
            plot_limit
        )

        plt.gca().invert_yaxis()

        plt.axhline(
            0,
            color="gray",
            linewidth=0.5
        )

        plt.axvline(
            0,
            color="gray",
            linewidth=0.5
        )

        plt.xlabel(
            "Deviation X (mm)"
        )

        plt.ylabel(
            "Deviation Y (mm)"
        )

        plt.title(
            "CG Deviation Locus from Frame Center"
        )

        plt.gca().set_aspect(
            "equal",
            adjustable="box"
        )

        plt.grid(
            True,
            linestyle="--",
            alpha=0.4
        )

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            image_path,
            dpi=150
        )

        plt.close()

        print(
            "\nCG deviation locus graph:"
        )

        print(
            image_path
        )

    else:

        print(
            "\n[Warning] No valid CG coordinates found - "
            "skipping deviation locus graph."
        )

        print(
            image_path
        )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    # =====================================================
    # INPUT DATASET
    # =====================================================

    INPUT_ROOT = (
        r"research internship\gdrive_things"
        r"\Dataset_valid"
    )

    # =====================================================
    # COP OUTPUT
    # =====================================================

    COP_OUTPUT_ROOT = (
        r"research internship\gdrive_things"
        fr"\Dataset_line_valid_cop{thickness}"
    )

    # =====================================================
    # MAX OUTPUT
    # =====================================================

    MAX_OUTPUT_ROOT = (
        r"research internship\gdrive_things"
        fr"\Dataset_line_valid_max{thickness}"
    )

    # =====================================================
    # START
    # =====================================================

    process_dataset(
        input_root=INPUT_ROOT,

        cop_output_root=COP_OUTPUT_ROOT,

        max_output_root=MAX_OUTPUT_ROOT
    )
