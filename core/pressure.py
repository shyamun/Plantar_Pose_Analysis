"""
core/pressure.py

Heatmap colour -> pressure, in ONE place.

This is the exact math the Data Retrieval tab has used so far (see the old
data_retrieval_module._compute_pressure_maps / _stats_from_pressure_maps),
moved here so the GUI, the pressure curves and the PDF report all share it
and can never disagree:

    1. Every heatmap pixel's pressure LEVEL (0..255) is recovered by
       inverting the jet colormap it was drawn with
         - postural frames : cv2.applyColorMap(..., COLORMAP_JET)  "opencv"
         - static snapshots: matplotlib imshow(cmap="jet")         "matplotlib"
    2. level >= JET_CONTACT_LEVEL (10) is footprint, the rest is background.
       A white pixel (Settings -> "Remove background") is background too:
       white is not a jet colour, and the nearest-colour search alone would
       read it as level 127.
    3. body weight (kg * 9.81 N) is distributed over the footprint in
       proportion to relative pressure (level / 255), 28 cm x 28 cm mat,
       1 N/cm^2 = 10 kPa, 1 N ~= 101.9716 gram-force

What changed versus the old code - speed only, the numbers are identical
(bit-for-bit, verified on synthetic sessions):
    - the 64x64x64 colour -> level lookup table (~2.5 s to build) is cached
      on disk after the first build, keyed by a hash of the colormap itself
    - the colour lookup is a single flat table index (about 2x faster)
    - np.nonzero replaces the full-size np.indices grids for the CG centroid
    - series_for_frames() processes frames on several worker threads;
      numpy/OpenCV release the GIL, so this scales with CPU cores and the
      window never freezes ("Not Responding")
    - everything here is pure numpy/OpenCV (no Qt/Tk) and thread-safe
"""

import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:  # pragma: no cover
    cv2 = None
    CV2_AVAILABLE = False


JET_CONTACT_LEVEL = 10          # levels below this = no contact (background)
# Footprint rule of the COP / MAX / CG image pipelines (cop_pipeline_2, static_result_module,
# snapshot_analysis_module): HSV saturation >= 150 and value >= 150.
HSV_MIN_SATURATION = 150
HSV_MIN_VALUE = 150
WHITE_MIN = 250                 # all three channels >= this = painted-white background
MAT_WIDTH_CM = 28.0
MAT_HEIGHT_CM = 28.0
GRAVITY = 9.81                  # N per kg
NEWTON_TO_GRAM_FORCE = 101.9716

# 1.3: N/m² (= Pa) added and the default. Stored files keep kPa and g/cm² (their keys below); N/m² is the kPa
# value x 1000, made where a value is shown (views, reports) - never stored, so older sessions show it too.
PRESSURE_UNITS = ("N/m2", "kPa", "g/cm2")
UNIT_LABELS = {"N/m2": "N/m²", "kPa": "kPa", "g/cm2": "g/cm²"}
UNIT_DECIMALS = {"N/m2": 0, "kPa": 2, "g/cm2": 2}
KPA_TO_N_M2 = 1000.0            # 1 kPa = 1000 N/m² (Pa)

# stat keys - identical to the columns of pressure_results_Static.xlsx
STAT_KEYS = (
    "contact_area_cm2",
    "total_force_N",
    "average_pressure(g/cm2)",
    "maximum_pressure(g/cm2)",
    "average_pressure(kpa)",
    "maximum_pressure(kpa)",
    "cg variation (in y direction)",
    "cg variation(x direction)",
    "distance between cg and center point",
)


# Static Info rows: (label, stat key, unit or None). Pressure rows are
# shown only for the unit chosen in Settings (same list as the old GUI;
# CG rows now say they are in cm).
INFO_FIELDS = [
    ("Subject", "subject", None),
    ("Weight (kg)", "weight_kg", None),
    ("Contact Area (cm²)", "contact_area_cm2", None),
    ("Total Force (N)", "total_force_N", None),
    ("Average Pressure (N/m²)", "average_pressure(n/m2)", "N/m2"),      # 1.3: from the kPa value (info_value)
    ("Maximum Pressure (N/m²)", "maximum_pressure(n/m2)", "N/m2"),
    ("Average Pressure (g/cm²)", "average_pressure(g/cm2)", "g/cm2"),
    ("Maximum Pressure (g/cm²)", "maximum_pressure(g/cm2)", "g/cm2"),
    ("Average Pressure (kPa)", "average_pressure(kpa)", "kPa"),
    ("Maximum Pressure (kPa)", "maximum_pressure(kpa)", "kPa"),
    ("CG Variation Y (cm)", "cg variation (in y direction)", None),
    ("CG Variation X (cm)", "cg variation(x direction)", None),
    ("CG → Center Distance (cm)", "distance between cg and center point", None),
]


def visible_info_fields(unit):
    """[(label, key)] for the rows to show with the given pressure unit."""
    return [(label, key) for label, key, u in INFO_FIELDS if u is None or u == unit]


# ---- 1.3: one place that turns stored pressures into the unit shown
N_M2_KEYS = {"average_pressure(n/m2)": "average_pressure(kpa)", "maximum_pressure(n/m2)": "maximum_pressure(kpa)"}


def unit_label(unit):
    return UNIT_LABELS.get(unit, "kPa")


def source_unit(unit):
    """The pressure map / stored unit a value in `unit` is made from (N/m² comes from kPa)."""
    return "g/cm2" if unit == "g/cm2" else "kPa"


def unit_factor(unit):
    return KPA_TO_N_M2 if unit == "N/m2" else 1.0


def stat_key(stat, unit):
    """The stored key of an average / maximum pressure ("avg" | "average" | "max" | "maximum") for `unit`."""
    base = "average" if str(stat).startswith("av") else "maximum"
    return f"{base}_pressure(g/cm2)" if unit == "g/cm2" else f"{base}_pressure(kpa)"


def _finite(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def convert(value, unit, from_unit="kPa"):
    """A pressure in `from_unit` ("kPa" or "g/cm2") shown in `unit`; None for missing."""
    v = _finite(value)
    if v is None:
        return None
    if from_unit == "g/cm2":
        if unit == "g/cm2":
            return v
        v = v / (NEWTON_TO_GRAM_FORCE / 10.0)             # g/cm² -> kPa (1 kPa = 10.19716 g/cm²)
    return v * KPA_TO_N_M2 if unit == "N/m2" else (v * NEWTON_TO_GRAM_FORCE / 10.0 if unit == "g/cm2" else v)


def pressure_in(stats, stat, unit):
    """The average / maximum pressure of a stats dict in `unit` (None when missing)."""
    v = _finite((stats or {}).get(stat_key(stat, unit)))
    return None if v is None else v * unit_factor(unit)


def info_value(stats, key):
    """stats[key], where the N/m² keys of INFO_FIELDS are made from the stored kPa values (a value already
    stored under the N/m² key - e.g. a mean the report made in N/m² - is used as it is)."""
    stats = stats or {}
    if key in N_M2_KEYS and key not in stats:
        v = _finite(stats.get(N_M2_KEYS[key]))
        return None if v is None else v * KPA_TO_N_M2
    return stats.get(key)


def info_decimals(key):
    return 0 if key in N_M2_KEYS else 2


def format_pressure(value, unit):
    """A pressure for display in `unit` (N/m² without decimals, kPa / g/cm² with two)."""
    return format_value(value, UNIT_DECIMALS.get(unit, 2))


def map_value(maps, unit, py, px):
    """The pressure of one pixel of compute_pressure_maps() in `unit`."""
    return float(maps[source_unit(unit)][py, px]) * unit_factor(unit)


def format_value(value, decimals=2):
    if value is None or value == "":
        return "–"
    if isinstance(value, str):
        return value
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not np.isfinite(v):
        return "–"
    return f"{v:.{decimals}f}"


# ============================================================
# COLOUR -> LEVEL LOOKUP TABLE
# ============================================================

_TABLES = {}
_TABLE_LOCK = threading.Lock()
_CACHE_DIR = None


def set_cache_dir(path):
    """Folder where the lookup tables are cached (created if needed)."""
    global _CACHE_DIR
    _CACHE_DIR = path


def _default_cache_dir():
    if _CACHE_DIR:
        return _CACHE_DIR
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(base, "PlantarPoseAnalysis", "cache")


def _jet_lut(colormap):
    """The 256 colors (BGR, float32) of the given jet colormap."""

    if colormap == "matplotlib":
        import matplotlib
        rgba = matplotlib.colormaps["jet"](np.linspace(0, 1, 256))
        return (rgba[:, :3][:, ::-1] * 255.0).astype(np.float32)

    ramp = np.arange(256, dtype=np.uint8).reshape(-1, 1)
    return cv2.applyColorMap(ramp, cv2.COLORMAP_JET).reshape(256, 3).astype(np.float32)


def _build_table(lut):
    """Nearest-colour search, exactly as the original (float32, first index wins ties)."""

    centers = np.arange(64, dtype=np.float32) * 4 + 1.5
    b, g, r = np.meshgrid(centers, centers, centers, indexing="ij")
    cells = np.stack([b.ravel(), g.ravel(), r.ravel()], axis=1)

    flat = np.empty(len(cells), dtype=np.uint8)
    chunk = 8192
    for start in range(0, len(cells), chunk):
        block = cells[start:start + chunk]
        dist = ((block[:, None, :] - lut[None, :, :]) ** 2).sum(axis=2)
        flat[start:start + chunk] = np.argmin(dist, axis=1)

    return flat  # flat index = (b>>2)*4096 + (g>>2)*64 + (r>>2)


def jet_table(colormap="opencv"):
    """Flat 64**3 uint8 lookup (quantized BGR -> level). Built once, cached on disk."""

    table = _TABLES.get(colormap)
    if table is not None:
        return table

    with _TABLE_LOCK:
        table = _TABLES.get(colormap)
        if table is not None:
            return table

        lut = _jet_lut(colormap)
        key = hashlib.sha1(lut.tobytes()).hexdigest()[:16]
        cache_file = os.path.join(_default_cache_dir(), f"jet_{colormap}_{key}.npy")

        table = None
        try:
            if os.path.isfile(cache_file):
                loaded = np.load(cache_file)
                if loaded.shape == (64 ** 3,) and loaded.dtype == np.uint8:
                    table = loaded
        except Exception:
            table = None

        if table is None:
            table = _build_table(lut)
            try:
                os.makedirs(os.path.dirname(cache_file), exist_ok=True)
                tmp = cache_file + f".{os.getpid()}.tmp.npy"
                np.save(tmp, table)
                os.replace(tmp, cache_file)
            except Exception:
                pass

        table.setflags(write=False)
        _TABLES[colormap] = table
        return table


def warm_up():
    """Build/load both lookup tables (call from a background thread at startup)."""
    if not CV2_AVAILABLE:
        return
    for colormap in ("opencv", "matplotlib"):
        try:
            jet_table(colormap)
        except Exception:
            pass


def tables_ready():
    return "opencv" in _TABLES and "matplotlib" in _TABLES


def jet_levels(image_bgr, colormap="opencv"):
    """Per-pixel jet level (0..255) of a BGR heatmap image (white = 0, see the module notes)."""

    table = jet_table(colormap)
    img = image_bgr[:, :, :3]
    q = img >> 2
    index = (q[:, :, 0].astype(np.uint32) << 12) | (q[:, :, 1].astype(np.uint32) << 6) | q[:, :, 2]
    levels = table.take(index)
    white = (img[:, :, 0] >= WHITE_MIN) & (img[:, :, 1] >= WHITE_MIN) & (img[:, :, 2] >= WHITE_MIN)
    if white.any():
        levels[white] = 0
    return levels


_CUTOFFS = {}


def background_cutoff(colormap="opencv"):
    """Jet levels BELOW this are no contact for every rule in the app.

    Exact decoding (this module): level < JET_CONTACT_LEVEL. COP / MAX / CG pipelines: the colour
    fails HSV S >= 150 and V >= 150. "Remove background" paints only these levels white, so no
    computed number can change (opencv jet -> 6, matplotlib jet -> 5).
    """
    cut = _CUTOFFS.get(colormap)
    if cut is None:
        lut = np.clip(np.round(_jet_lut(colormap)), 0, 255).astype(np.uint8).reshape(1, 256, 3)
        hsv = cv2.cvtColor(lut, cv2.COLOR_BGR2HSV).reshape(256, 3)
        hsv_contact = (hsv[:, 1] >= HSV_MIN_SATURATION) & (hsv[:, 2] >= HSV_MIN_VALUE)
        first = int(np.argmax(hsv_contact)) if hsv_contact.any() else 256
        cut = _CUTOFFS[colormap] = min(first, JET_CONTACT_LEVEL)
    return cut


SNAPSHOT_SIZE = 480            # px: every image drawn by core/render.py (Static from v35, Postural, Spot)


def snapshot_colormap(path_or_image):
    """Colour map a Static snapshot was drawn with.

    v35+ snapshots come from core/render.py (480 x 480, OpenCV JET - like every Postural / Spot frame);
    older ones are matplotlib pictures of another size and are decoded with matplotlib's jet.
    """
    image = path_or_image
    if isinstance(path_or_image, (str, os.PathLike)):
        image = read_image(str(path_or_image))
    if image is not None and image.shape[:2] == (SNAPSHOT_SIZE, SNAPSHOT_SIZE):
        return "opencv"
    return "matplotlib"


def read_image(path):
    """cv2.imread that also works with non-ASCII Windows paths."""

    if not path or not os.path.isfile(path):
        return None
    image = cv2.imread(path)
    if image is None:
        try:
            data = np.fromfile(path, dtype=np.uint8)
            image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except Exception:
            image = None
    return image


# ============================================================
# FULL PER-PIXEL MAPS (hover readout, static view)
# ============================================================

def compute_pressure_maps(image_path, weight_kg, colormap="opencv", image=None):
    """
    Per-pixel pressure maps for one raw heatmap image.
    Returns a dict (maps + geometry), or None if the image can't be read, has
    no footprint pixels, or the weight is unknown. Thread-safe.
    (Same math/return value as the old DataRetrievalTab._compute_pressure_maps.)
    """

    if not CV2_AVAILABLE or weight_kg is None:
        return None

    try:
        if image is None:
            image = read_image(image_path)
        if image is None:
            return None

        height, width = image.shape[:2]
        pixel_area_cm2 = (MAT_WIDTH_CM * MAT_HEIGHT_CM) / (width * height)

        levels = jet_levels(image, colormap)
        valid_pixels = levels >= JET_CONTACT_LEVEL

        relative_pressure = levels.astype(np.float32) / 255.0
        relative_pressure[~valid_pixels] = 0.0

        total_relative_pressure = np.sum(relative_pressure)
        if total_relative_pressure <= 0:
            return None

        total_force_N = weight_kg * GRAVITY
        force_map_N = (relative_pressure / total_relative_pressure) * total_force_N
        pressure_N_cm2 = force_map_N / pixel_area_cm2

        return {
            "width": width,
            "height": height,
            "mat_width_cm": MAT_WIDTH_CM,
            "mat_height_cm": MAT_HEIGHT_CM,
            "pixel_area_cm2": pixel_area_cm2,
            "total_force_N": total_force_N,
            "relative_sum": float(total_relative_pressure),
            "valid": valid_pixels,
            "relative": relative_pressure,
            "kPa": pressure_N_cm2 * 10.0,
            "g/cm2": (force_map_N * NEWTON_TO_GRAM_FORCE) / pixel_area_cm2,
        }

    except Exception:
        return None


def stats_from_pressure_maps(maps):
    """Summary numbers (Static Info table) from compute_pressure_maps()."""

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

    rows, cols = np.nonzero(valid_pixels)          # == np.indices(...)[valid]
    valid_weights = relative_pressure[valid_pixels]
    total_weight = np.sum(valid_weights)

    if total_weight > 0:
        cop_row = np.sum(rows * valid_weights) / total_weight
        cop_col = np.sum(cols * valid_weights) / total_weight

        px_per_cm_x = width / maps["mat_width_cm"]
        px_per_cm_y = height / maps["mat_height_cm"]

        cg_x = float((cop_col - width / 2.0) / px_per_cm_x)
        cg_y = float((cop_row - height / 2.0) / px_per_cm_y)
        cg_d = float(np.sqrt(cg_x ** 2 + cg_y ** 2))
    else:
        cg_x = cg_y = cg_d = 0.0

    return {
        "contact_area_cm2": float(contact_area_cm2),
        "total_force_N": float(maps["total_force_N"]),
        "average_pressure(g/cm2)": avg_g_cm2,
        "maximum_pressure(g/cm2)": max_g_cm2,
        "average_pressure(kpa)": avg_kpa,
        "maximum_pressure(kpa)": max_kpa,
        "cg variation (in y direction)": cg_y,
        "cg variation(x direction)": cg_x,
        "distance between cg and center point": cg_d,
    }


def quadrant_cops(maps):
    """Pressure-weighted COP for the four equal quadrants of one raw frame.

    Returns points as (x_pixel, y_pixel) in image coordinates, with None when
    a quadrant has no contact. This is deliberately calculated from the raw
    pressure map, not from a saved COP overlay image.
    """
    if maps is None:
        return [None, None, None, None]
    rel = maps["relative"].astype(np.float64)
    valid = maps["valid"]
    h, w = rel.shape
    rm, cm = h // 2, w // 2
    bounds = ((0, rm, 0, cm), (0, rm, cm, w), (rm, h, 0, cm), (rm, h, cm, w))
    out = []
    for r0, r1, c0, c1 in bounds:
        q = rel[r0:r1, c0:c1].copy()
        q[~valid[r0:r1, c0:c1]] = 0.0
        total = float(q.sum())
        if total <= 0:
            out.append(None); continue
        rows, cols = np.indices(q.shape, dtype=np.float64)
        out.append((float((cols * q).sum() / total + c0), float((rows * q).sum() / total + r0)))
    return out



def _region_stat(maps, r0, r1, c0, c1):
    """Return saved Static-Info metrics for one rectangular region."""
    if maps is None:
        return None
    rel = maps["relative"].astype(np.float64)
    valid = maps["valid"]
    r0, r1 = max(0, int(r0)), min(rel.shape[0], int(r1))
    c0, c1 = max(0, int(c0)), min(rel.shape[1], int(c1))
    qrel = rel[r0:r1, c0:c1].copy()
    qvalid = valid[r0:r1, c0:c1]
    qrel[~qvalid] = 0.0
    total_rel = float(qrel.sum())
    area = float(qvalid.sum()) * maps["pixel_area_cm2"]
    # Force in this region = its share of the body weight. (v25 multiplied the
    # region's *summed* relative level by the body weight, i.e. ~40 000x too
    # large; see correct_legacy_region_forces() for files saved that way.)
    rel_all = maps.get("relative_sum")
    if rel_all is None:
        rel_all = float(np.where(valid, rel, 0.0).sum())
    force = (total_rel / rel_all) * maps["total_force_N"] if rel_all > 0 else 0.0
    out = {"contact_area_cm2": area, "total_force_N": float(force),
           "average_pressure(g/cm2)": 0.0, "maximum_pressure(g/cm2)": 0.0,
           "average_pressure(kpa)": 0.0, "maximum_pressure(kpa)": 0.0,
           "cg variation (in y direction)": 0.0, "cg variation(x direction)": 0.0,
           "distance between cg and center point": 0.0}
    for unit in ("g/cm2", "kPa"):
        vals = maps[unit][r0:r1, c0:c1][qvalid]
        if vals.size:
            out[f"average_pressure({unit if unit == 'g/cm2' else 'kpa'})"] = float(vals.mean())
            out[f"maximum_pressure({unit if unit == 'g/cm2' else 'kpa'})"] = float(vals.max())
    if total_rel > 0:
        rows, cols = np.nonzero(qrel > 0)
        weights = qrel[rows, cols]
        rr = float((rows * weights).sum() / total_rel + r0)
        cc = float((cols * weights).sum() / total_rel + c0)
        pxcm_x = maps["width"] / maps["mat_width_cm"]
        pxcm_y = maps["height"] / maps["mat_height_cm"]
        # Region-relative CG, measured from the centre of the region.
        rc = (r0 + r1 - 1) / 2.0
        cc0 = (c0 + c1 - 1) / 2.0
        gx = (cc - cc0) / pxcm_x
        gy = (rr - rc) / pxcm_y
        out["cg variation(x direction)"] = float(gx)
        out["cg variation (in y direction)"] = float(gy)
        out["distance between cg and center point"] = float(np.hypot(gx, gy))
    return out


def region_static_info(maps):
    """Combined, individual, 4-quadrant and 6-region Static Info for one raw frame."""
    if maps is None:
        return None
    h, w = maps["height"], maps["width"]
    combined = _region_stat(maps, 0, h, 0, w)
    individual = {"left": _region_stat(maps, 0, h, 0, w//2),
                  "right": _region_stat(maps, 0, h, w//2, w)}
    four_bounds = [(0,h//2,0,w//2),(0,h//2,w//2,w),(h//2,h,0,w//2),(h//2,h,w//2,w)]
    four = {f"Q{i+1}": _region_stat(maps,*b) for i,b in enumerate(four_bounds)}
    # 6 regions = 3 vertical bands x 2 sides: forefoot, midfoot, heel.
    thirds = [0, h//3, (2*h)//3, h]
    names = ("Left Forefoot", "Right Forefoot", "Left Midfoot", "Right Midfoot", "Left Heel", "Right Heel")
    six = {}
    idx=0
    for r0,r1 in zip(thirds[:-1], thirds[1:]):
        for c0,c1 in ((0,w//2),(w//2,w)):
            six[names[idx]] = _region_stat(maps,r0,r1,c0,c1); idx += 1
    return {"combined": combined, "individual": individual, "4_quadrant": four, "6_quadrant": six}


STATIC_INFO_VERSION = 2      # 2 = region forces fixed (share of body weight)


def correct_legacy_region_forces(info, weight_kg):
    """Fix "total_force_N" of a Static Info dict saved by v25 or earlier (version 1).

    Version 1 stored  region_force = sum(relative level in region) * body weight.
    The combined entry therefore holds sum(all levels) * body weight, so
        true region force = stored region / stored combined * body weight
    which is exactly what the corrected _region_stat() computes. Returns a new dict.
    """
    if not info or weight_kg is None:
        return info
    try:
        stored_all = float((info.get("combined") or {}).get("total_force_N") or 0.0)
    except (TypeError, ValueError):
        return info
    if stored_all <= 0:
        return info
    total = float(weight_kg) * GRAVITY
    out = {}
    for mode, data in info.items():
        if mode == "combined" and isinstance(data, dict):
            out[mode] = dict(data, total_force_N=total)
        elif isinstance(data, dict):
            fixed = {}
            for name, d in data.items():
                if isinstance(d, dict) and "total_force_N" in d:
                    fixed[name] = dict(d, total_force_N=float(d["total_force_N"]) / stored_all * total)
                else:
                    fixed[name] = d
            out[mode] = fixed
        else:
            out[mode] = data
    return out


def foot_masks(maps):
    """(left, right) contact masks = the valid pixels of the left / right image half.

    This is the same split region_static_info(maps)["individual"] uses for the
    per-foot contact area, so a foot's mask and its area always agree.
    """
    valid = maps["valid"]
    mid = maps["width"] // 2
    left = valid.copy()
    left[:, mid:] = False
    right = valid.copy()
    right[:, :mid] = False
    return left, right


def save_region_static_info_json(path, weight_kg, output_json, image_path=None):
    """Decode one raw frame and save all Static Info variants; retrieval only reads this JSON."""
    import json
    maps = compute_pressure_maps(path, weight_kg)
    info = region_static_info(maps)
    if info is None:
        return False
    payload = {"version": STATIC_INFO_VERSION, "source_frame": os.path.basename(path), "info": info}
    if image_path:
        payload["image"] = os.path.basename(image_path)
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return True


def _static_info_job(args):
    """One frame -> its Static Info record (module level so a worker process can run it)."""
    i, path, weight_kg, images = args
    maps = compute_pressure_maps(path, weight_kg)
    info = region_static_info(maps)
    if info is None:
        return None
    return {"index": i, "frame": os.path.basename(path), "images": images, "info": info}


def write_region_static_info_series(records, output_json):
    """Write the Static Info JSON of a recording from already computed records (None entries are skipped)."""
    import json
    records = [r for r in records if r is not None]
    payload = {"version": STATIC_INFO_VERSION, "count": len(records), "records": records}
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return len(records)


def save_region_static_info_series(frame_paths, weight_kg, output_json, image_paths=None):
    """Precompute Static Info for every recorded frame during collection (frames run on worker processes)."""
    from core import parallel
    image_paths = image_paths or {}
    jobs = [(i, path, weight_kg, image_paths.get(i, {})) for i, path in enumerate(frame_paths)]
    records = parallel.map_ordered(_static_info_job, jobs)
    return write_region_static_info_series(records, output_json)

def left_right_split(maps):
    """
    NEW: load distribution between the left and right half of the image
    (split at the vertical midline - the same left/right foot split that
    static_result_module uses for "Left COP" / "Right COP").

    Returns {"left": {...}, "right": {...}} with force share (% of total),
    force (N), contact area (cm^2) and peak pressure (both units), or None.
    """

    if maps is None:
        return None

    valid = maps["valid"]
    rel = maps["relative"].astype(np.float64)
    mid = maps["width"] // 2
    total = float(rel.sum())
    if total <= 0:
        return None

    out = {}
    for side, cols in (("left", slice(0, mid)), ("right", slice(mid, None))):
        share = float(rel[:, cols].sum()) / total
        side_valid = valid[:, cols]
        area = float(side_valid.sum()) * maps["pixel_area_cm2"]

        def peak(unit):
            values = maps[unit][:, cols][side_valid]
            return float(values.max()) if values.size else 0.0

        def mean(unit):
            values = maps[unit][:, cols][side_valid]
            return float(values.mean()) if values.size else 0.0

        out[side] = {
            "share_pct": 100.0 * share,
            "force_N": share * maps["total_force_N"],
            "contact_area_cm2": area,
            "peak_kPa": peak("kPa"),
            "peak_g/cm2": peak("g/cm2"),
            "mean_kPa": mean("kPa"),
            "mean_g/cm2": mean("g/cm2"),
        }
    return out


# ============================================================
# PER-FRAME STATISTICS (pressure curves, frame overview)
# ============================================================

def frame_stats(image_path, weight_kg, colormap="opencv"):
    """Static Info numbers for one raw frame (same function the table/hover use)."""

    return stats_from_pressure_maps(compute_pressure_maps(image_path, weight_kg, colormap))


def default_workers():
    return max(1, min(8, (os.cpu_count() or 2)))


def series_for_frames(open_paths, closed_paths, weight_kg, progress=None,
                      cancel_event=None, workers=None, cache=None):
    """
    Max/avg pressure (both units) of every frame, Eyes Open vs Eyes Closed.

        progress(done, total)   called from the worker threads' coordinator
        cache                   optional dict path -> stats, reused/filled

    Returns {"x": arange(n), "series": {eye: {"avg"|"max": {unit: array}}},
             "stats": {eye: [stats-or-None per frame]}}   or None if cancelled.
    """

    n = min(len(open_paths), len(closed_paths))
    keys = {
        ("avg", "kPa"): "average_pressure(kpa)",
        ("max", "kPa"): "maximum_pressure(kpa)",
        ("avg", "g/cm2"): "average_pressure(g/cm2)",
        ("max", "g/cm2"): "maximum_pressure(g/cm2)",
    }
    series = {
        eye: {stat: {unit: np.full(n, np.nan) for unit in PRESSURE_UNITS} for stat in ("avg", "max")}
        for eye in ("open", "closed")
    }
    per_frame = {"open": [None] * n, "closed": [None] * n}

    jobs = [("open", i, open_paths[i]) for i in range(n)] + [("closed", i, closed_paths[i]) for i in range(n)]
    total = len(jobs)

    def one(job):
        eye, i, path = job
        if cancel_event is not None and cancel_event.is_set():
            return eye, i, None
        if cache is not None and path in cache:
            return eye, i, cache[path]
        return eye, i, frame_stats(path, weight_kg)

    done = 0
    with ThreadPoolExecutor(max_workers=workers or default_workers()) as pool:
        for eye, i, stats in pool.map(one, jobs):
            if cancel_event is not None and cancel_event.is_set():
                return None
            done += 1
            if stats is not None:
                per_frame[eye][i] = stats
                if cache is not None:
                    cache[(open_paths if eye == "open" else closed_paths)[i]] = stats
                for (stat, unit), key in keys.items():
                    series[eye][stat][unit][i] = stats[key]
                for stat in ("avg", "max"):                 # 1.3: N/m² = kPa x 1000
                    series[eye][stat]["N/m2"][i] = series[eye][stat]["kPa"][i] * KPA_TO_N_M2
            if progress is not None and (done % 4 == 0 or done == total):
                progress(done, total)

    return {"x": np.arange(n), "series": series, "stats": per_frame}
