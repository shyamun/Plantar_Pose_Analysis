"""
core/spot_geometry.py

Spot Marching geometry, implemented exactly as specified (see
SPOT_MARCHING_IMPLEMENTATION.md). Pure numpy / OpenCV - no Qt - so the
processing step, Data Retrieval and the PDF all use the same code.

Coordinates are image pixels: x to the right, y (row) DOWN, as in the
heatmap images. The mat fills the whole image, so 1 px = 28 cm / width
horizontally and 28 cm / height vertically (core.pressure.MAT_*_CM) - the
same calibration as every contact area in the application.

Foot progression angle (per foot, only when that foot passes its own area test)
-------------------------------------------------------------------------------
    v29: Point 1 / Point 2 are the CENTRES OF THE FOREFOOT AND HINDFOOT CONTOURS
    (before: the mean x of the active pixels in one row, 10 % of the image
    height from the foot's first / last active row).

    1. The foot's length runs from its first active row (toe end) to its last
       active row (heel end). Forefoot zone = the toe-end 40 % of that length,
       hindfoot zone = the heel-end 40 %; the middle 20 % (midfoot) is not used.
    2. In each zone the contour is drawn at half of that zone's own peak
       pressure (CONTOUR_LEVEL), so the blur halo and the low-pressure midfoot
       band are not part of it. Contours smaller than MIN_CONTOUR_SHARE of the
       zone's largest one are ignored (specks).
    3. If a zone has two (or more) contours, the FIRST ONE FROM THE BOTTOM
       (the heel side, i.e. the lowest point in the picture) is used: the ball
       of the foot rather than the toes, the heel itself rather than a midfoot
       fragment.
    4. Point 1 = centre (centroid of the area) of the forefoot contour,
       Point 2 = centre of the hindfoot contour.

    angle = atan2(dx, -dy), (dx, dy) = Point 1 - Point 2, i.e. the heel -> toe
    axis measured from the upward VERTICAL (v36 sign: outward +, inward -):
        0 deg  = axis exactly vertical
        right foot: toe end tilted toward image right (clockwise) = +, toward the left = -
        left foot : toe end tilted toward image left (counter-clockwise) = +, toward the right = -
        (the raw image angle, + = image right, is progression_angle(p1, p2) without `foot`)
    Note: the spec writes dx = p2x - p1x, dy = p2y - p1y with atan2(dx, -dy).
    With image rows growing downward, Point 2 is below Point 1, so that
    literal vector gives about +/-180 deg for a vertical foot. Using the
    Point 2 -> Point 1 vector is the only change, and it gives the stated
    "0 deg = perfectly vertical".

Distance between the two feet (forefoot / hindfoot)  -  front / back ends
------------------------------------------------------------------------
    Each foot's progression line (Point 2 -> Point 1, the same line the angle
    comes from) is EXTENDED forwards from Point 1 and backwards from Point 2
    until the contact area ends along that line:
        front end = last contact pixel on the line beyond Point 1 (toe side)
        back end  = last contact pixel on the line beyond Point 2 (heel side)
    Forefoot distance = straight (Euclidean) distance, in cm, between the LEFT
    and RIGHT foot's front ends.  Hindfoot distance = the same for the back ends.
    A gap of up to GAP_PX pixels along the line (blur / sensor dropout) does not
    end the contact.
"""

import math

import cv2
import numpy as np


def _setting_bgr(key, fallback):
    """Read a configurable #RRGGBB plot colour and convert it to OpenCV BGR."""
    try:
        import app_settings
        value = str(app_settings.get(key, "")).strip().lstrip("#")
        if len(value) == 6:
            rgb = tuple(int(value[i:i+2], 16) for i in (0, 2, 4))
            return (rgb[2], rgb[1], rgb[0])
    except Exception:
        pass
    return fallback

FORE_ZONE = 0.40                # forefoot zone = toe-end 40 % of the foot's length
HIND_ZONE = 0.40                # hindfoot zone = heel-end 40 %  (middle 20 % = midfoot, not used)
CONTOUR_LEVEL = 0.50            # contour drawn at this share of the zone's own peak pressure
MIN_CONTOUR_SHARE = 0.15        # contours smaller than this share of the zone's largest one are ignored
OUTLINE_EPS_PX = 1.0            # stored contour outlines are simplified to within 1 px
ANGLE_METHOD = "contour centres"
ANGLE_SIGN_NOTE = ("0° = vertical; outward (toe turned away from the midline) = +, inward = −. "
                   "Right foot: clockwise +, counter-clockwise −. Left foot: counter-clockwise +, clockwise −")
ANGLE_METHOD_NOTE = ("Point 1 / Point 2 = centres of the forefoot / hindfoot contours (toe-end and heel-end 40 % "
                     "of the foot, contour at half of that zone's peak pressure; with two contours in a zone the "
                     "first one from the bottom is used).")



# ============================================================
# ANGLE
# ============================================================

def zone_rows(top, bottom):
    """(forefoot rows, hindfoot rows) - inclusive (first, last) row pairs of the two zones."""
    length = int(bottom) - int(top) + 1
    fore = (int(top), int(top) + int(round(FORE_ZONE * length)) - 1)
    hind = (int(bottom) - int(round(HIND_ZONE * length)) + 1, int(bottom))
    return fore, hind


def zone_contour(mask, pressure, rows):
    """The contour used for one zone (rows = inclusive (first, last) row), or None.

    pressure: per-pixel pressure (any linear scale, e.g. maps["relative"]); None = use the mask itself.
    Returns {"centre": [x, y], "contours": n, "level": pressure level or None, "area_px",
             "outline": "x,y x,y ..." (compact text, see outline_points())}.
    """
    r0, r1 = int(rows[0]), int(rows[1])
    if r1 < r0:
        return None
    zone = np.zeros(mask.shape, dtype=bool)
    zone[r0:r1 + 1] = mask[r0:r1 + 1]
    if not zone.any():
        return None
    blob, level = zone, None
    if pressure is not None:
        peak = float(np.max(pressure[zone]))
        if peak > 0:
            level = CONTOUR_LEVEL * peak
            blob = zone & (pressure >= level)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blob.astype(np.uint8), connectivity=8)
    if n <= 1:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= MIN_CONTOUR_SHARE * areas.max()]
    # first contour from the bottom of the zone (heel side); a tie goes to the larger one
    chosen = max(keep, key=lambda i: (stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT] - 1,
                                      stats[i, cv2.CC_STAT_AREA]))
    part = labels == chosen
    ys, xs = np.nonzero(part)
    contours, _ = cv2.findContours(part.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = cv2.approxPolyDP(max(contours, key=cv2.contourArea), OUTLINE_EPS_PX, True).reshape(-1, 2)
    return {"centre": [float(xs.mean()), float(ys.mean())], "contours": len(keep),
            "level": None if level is None else float(level), "area_px": int(xs.size),
            "outline": " ".join(f"{int(x)},{int(y)}" for x, y in outline)}


def outline_points(value):
    """(N, 2) int array of a stored contour outline ("x,y x,y ..." text, or a list of [x, y])."""
    if not value:
        return np.zeros((0, 2), dtype=np.int32)
    if isinstance(value, str):
        pairs = [p.split(",") for p in value.split()]
        return np.asarray([[int(float(a)), int(float(b))] for a, b in pairs], dtype=np.int32).reshape(-1, 2)
    return np.asarray(value, dtype=np.int32).reshape(-1, 2)


def progression_points(mask, pressure=None):
    """Point 1 / Point 2 of one foot (see the module notes): centres of the forefoot / hindfoot contours.

    mask:     bool array (full image size), the foot's contact pixels
    pressure: same-size pressure map (e.g. maps["relative"]); None draws the contours on the mask itself
    Returns None when the mask is empty, else a dict:
        method, image_height, top_active_row, bottom_active_row,
        fore_zone, hind_zone      inclusive (first, last) rows of the two zones
        p1, p2                    [x, y] contour centres (None when a zone has no contour)
        fore_contours, hind_contours   number of contours found in each zone
        fore_level, hind_level    pressure level of the contours
        fore_outline, hind_outline     outline of the contour used ("x,y x,y ..." px, see outline_points)
        ok                        False when a zone has no contour -> no angle
    """
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError("mask must be 2-D")
    if pressure is not None:
        pressure = np.asarray(pressure, dtype=np.float32)
        if pressure.shape != mask.shape:
            raise ValueError("pressure must have the mask's shape")
    active_rows = np.flatnonzero(mask.any(axis=1))
    if active_rows.size == 0:
        return None
    top, bottom = int(active_rows[0]), int(active_rows[-1])
    fore_rows, hind_rows = zone_rows(top, bottom)
    fore = zone_contour(mask, pressure, fore_rows)
    hind = zone_contour(mask, pressure, hind_rows)
    p1 = fore["centre"] if fore else None
    p2 = hind["centre"] if hind else None
    return {
        "method": ANGLE_METHOD,
        "image_height": int(mask.shape[0]),
        "top_active_row": top,
        "bottom_active_row": bottom,
        "fore_zone": list(fore_rows),
        "hind_zone": list(hind_rows),
        "p1": p1,
        "p2": p2,
        "fore_contours": fore["contours"] if fore else 0,
        "hind_contours": hind["contours"] if hind else 0,
        "fore_level": fore["level"] if fore else None,
        "hind_level": hind["level"] if hind else None,
        "fore_outline": fore["outline"] if fore else None,
        "hind_outline": hind["outline"] if hind else None,
        "ok": bool(p1 is not None and p2 is not None and p1[1] < p2[1]),
    }


def progression_angle(p1, p2, foot=None):
    """Angle (deg) of the heel->toe axis from the upward vertical: atan2(dx, -dy), (dx, dy) = p1 - p2.

    foot=None gives the raw IMAGE angle (+ = toe end tilted to the image right = clockwise).
    foot="right" is the same (clockwise = outward = +); foot="left" flips the sign so that outward
    (toe tilted to the image left = counter-clockwise) is + and inward is -.
    """
    dx = float(p1[0]) - float(p2[0])
    dy = float(p1[1]) - float(p2[1])
    if abs(dx) < 1e-12 and abs(dy) < 1e-12:
        return float("nan")
    ang = math.degrees(math.atan2(dx, -dy))
    return -ang if foot == "left" else ang


# ============================================================
# FOOT AXIS / REGIONS / INNER BORDERS
# ============================================================

def _axis(points):
    """Unit vector heel -> toe (Point 2 -> Point 1) in pixel units, and its origin (Point 2)."""
    if not points or points.get("p1") is None or points.get("p2") is None:
        return None, None
    p1 = np.asarray(points["p1"], float)
    p2 = np.asarray(points["p2"], float)
    v = p1 - p2
    n = float(np.hypot(*v))
    if n < 1e-9:
        return None, p2
    return v / n, p2


GAP_PX = 3.0            # contact gap (px) along the line that is still bridged when looking for the end
STEP_PX = 0.25          # sampling step along the line


def axis_end(mask, points, front=True, gap_px=GAP_PX, step=STEP_PX):
    """Where the contact ends on the extended progression line of one foot.

    front=True : start at Point 1 and walk along the heel->toe direction (toe end)
    front=False: start at Point 2 and walk the opposite way (heel end)
    Returns (x, y) in pixels (the last sample that lies on the contact mask).
    """
    mask = np.asarray(mask, dtype=bool)
    u, _ = _axis(points)
    if u is None:
        return None
    start = np.asarray(points["p1" if front else "p2"], float)
    direction = u if front else -u
    h, w = mask.shape
    max_t = float(np.hypot(h, w))
    last_in = 0.0
    t = 0.0
    while t <= max_t:
        x, y = start + direction * t
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h):
            break
        if mask[yi, xi]:
            last_in = t
        elif t - last_in > gap_px:
            break
        t += step
    end = start + direction * last_in
    return float(end[0]), float(end[1])


def _end_distance(a, b, cm_per_px_x, cm_per_px_y):
    if a is None or b is None:
        return float("nan")
    return float(math.hypot((a[0] - b[0]) * cm_per_px_x, (a[1] - b[1]) * cm_per_px_y))


def inner_border_distances(left_mask, right_mask, left_points, right_points, cm_per_px_x, cm_per_px_y):
    """Forefoot and hindfoot distances (cm) between the feet for one frame (front / back ends, see module doc).

    (The name is kept for the callers; the measurement is the extended-line end-to-end distance.)
    Returns None if a foot axis is missing, else
        {"forefoot_cm", "hindfoot_cm", "overall_cm",
         "forefoot_pair", "hindfoot_pair",       [[left x, y], [right x, y]] in px
         "ends": {"left": {"front": [x, y], "back": [x, y]}, "right": {...}}}
    """
    ends = {}
    for side, mask, pts in (("left", left_mask, left_points), ("right", right_mask, right_points)):
        if not pts:
            return None
        front = axis_end(mask, pts, True)
        back = axis_end(mask, pts, False)
        if front is None or back is None:
            return None
        ends[side] = {"front": list(front), "back": list(back)}
    fore_cm = _end_distance(ends["left"]["front"], ends["right"]["front"], cm_per_px_x, cm_per_px_y)
    hind_cm = _end_distance(ends["left"]["back"], ends["right"]["back"], cm_per_px_x, cm_per_px_y)
    finite = [v for v in (fore_cm, hind_cm) if np.isfinite(v)]
    return {
        "forefoot_cm": fore_cm,
        "hindfoot_cm": hind_cm,
        "overall_cm": float(min(finite)) if finite else float("nan"),
        "forefoot_pair": [ends["left"]["front"], ends["right"]["front"]],
        "hindfoot_pair": [ends["left"]["back"], ends["right"]["back"]],
        "ends": ends,
    }


# ============================================================
# FOOT METRICS (length, width)
# ============================================================

def foot_dimensions(mask, points, cm_per_px_x, cm_per_px_y):
    """Length along the foot axis and width across it (cm)."""
    u, origin = _axis(points) if points else (None, None)
    ys, xs = np.nonzero(np.asarray(mask, bool))
    if xs.size == 0:
        return float("nan"), float("nan")
    X = xs * cm_per_px_x
    Y = ys * cm_per_px_y
    if u is None:
        return float(np.ptp(Y) + cm_per_px_y), float(np.ptp(X) + cm_per_px_x)
    # axis direction in cm space
    ux, uy = u[0] * cm_per_px_x, u[1] * cm_per_px_y
    n = math.hypot(ux, uy) or 1.0
    ux, uy = ux / n, uy / n
    s = X * ux + Y * uy
    t = X * -uy + Y * ux
    pix = (cm_per_px_x + cm_per_px_y) / 2.0
    return float(np.ptp(s) + pix), float(np.ptp(t) + pix)


# ============================================================
# v38.4: FOOT TYPE - Cavanagh & Rodgers arch index on the axis of the length / width
# ============================================================

ARCH_FLAT_MIN = 0.26            # Cavanagh & Rodgers (1987): arch index >= 0.26 flat foot,
ARCH_HIGH_MAX = 0.21            # <= 0.21 high arch, in between mid arch (the Dynamic test uses the same)
ARCH_BORDERLINE = 0.01          # within this of a cut-off: "borderline" - one 1.75 cm sensor can move it
ARCH_TOE_FRACTION = 0.20        # the toes = the front 20 % of the footprint length (as in the Dynamic test)


def arch_class(ai, borderline=ARCH_BORDERLINE):
    """("Flat foot" | "Mid arch" | "High arch", borderline flag) of an arch index; (None, False) without one."""
    try:
        ai = float(ai)
    except (TypeError, ValueError):
        return None, False
    if not math.isfinite(ai):
        return None, False
    label = "Flat foot" if ai >= ARCH_FLAT_MIN else ("High arch" if ai <= ARCH_HIGH_MAX else "Mid arch")
    return label, bool(min(abs(ai - ARCH_FLAT_MIN), abs(ai - ARCH_HIGH_MAX)) < borderline)


def arch_indices(mask, points, pressure, cm_per_px_x, cm_per_px_y, toe_frac=ARCH_TOE_FRACTION):
    """Foot type of one weight-bearing footprint (v38.4).

    The contact pixels are projected on the foot axis (heel -> toe, the axis of foot_dimensions); the front
    `toe_frac` of the length (the toes) is left out and the rest is cut into three equal parts across the axis.
        arch index           middle part's area / total area            (Cavanagh & Rodgers 1987)
        pressure arch index  middle part's pressure / total pressure    (modified arch index, Chu et al. 1995)
    Returns {"arch_index", "arch_index_pressure", "foot_type", "borderline"}; None without an axis or contact.
    """
    u, _origin = _axis(points) if points else (None, None)
    ys, xs = np.nonzero(np.asarray(mask, bool))
    if u is None or xs.size < 10:
        return None
    ux, uy = u[0] * cm_per_px_x, u[1] * cm_per_px_y          # heel -> toe direction in cm space
    n = math.hypot(ux, uy) or 1.0
    s = (xs * cm_per_px_x * ux + ys * cm_per_px_y * uy) / n
    heel, toe = float(s.min()), float(s.max())
    cut = heel + (1.0 - float(toe_frac)) * (toe - heel)
    keep = s <= cut
    third = (cut - heel) / 3.0
    if third <= 0 or keep.sum() < 10:
        return None
    s = s[keep]
    mid = (s > heel + third) & (s <= heel + 2.0 * third)
    ai = float(mid.mean())
    mai = None
    if pressure is not None:
        p = np.clip(np.asarray(pressure, float)[ys[keep], xs[keep]], 0.0, None)
        if p.sum() > 0:
            mai = float(p[mid].sum() / p.sum())
    label, borderline = arch_class(ai)
    return {"arch_index": round(ai, 3), "arch_index_pressure": None if mai is None else round(mai, 3),
            "foot_type": label, "borderline": borderline}


# ============================================================
# DRAWING (verification overlays)
# ============================================================

GREEN = (60, 220, 60)
RED = (40, 40, 235)
YELLOW = (0, 230, 255)
WHITE = (255, 255, 255)
CYAN = (255, 230, 40)
MAGENTA = (255, 60, 255)
ORANGE = (0, 150, 255)
DARK = (25, 25, 25)


def _ok(v):
    """True for a finite number (stored JSON uses None for 'no value')."""
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def _pt(p, k):
    return int(round(p[0] * k)), int(round(p[1] * k))


def _dashed(img, a, b, color, thickness=1, dash=10, gap=7):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    length = float(np.hypot(*(b - a)))
    if length < 1:
        return
    u = (b - a) / length
    pos = 0.0
    while pos < length:
        e = min(pos + dash, length)
        cv2.line(img, tuple(int(round(v)) for v in a + u * pos), tuple(int(round(v)) for v in a + u * e),
                 color, thickness, cv2.LINE_AA)
        pos = e + gap


def _text(img, text, org, scale, color, thickness=1, bg=True):
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
    x, y = int(org[0]), int(org[1])
    x = max(2, min(x, img.shape[1] - tw - 4))
    y = max(th + 4, min(y, img.shape[0] - base - 2))
    if bg:
        overlay = img.copy()
        cv2.rectangle(overlay, (x - 4, y - th - 4), (x + tw + 4, y + base + 3), DARK, -1)
        cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def upscale(image, factor=2):
    if factor == 1:
        return image.copy()
    h, w = image.shape[:2]
    return cv2.resize(image, (w * factor, h * factor), interpolation=cv2.INTER_CUBIC)


def _outline(img, pts, k, color, thickness):
    """Closed contour outline (stored in image px, see outline_points) drawn on the upscaled image."""
    pts = outline_points(pts)
    if len(pts) < 2:
        return
    poly = np.round(pts.astype(float) * k).astype(np.int32).reshape(-1, 1, 2)      # same mapping as _pt()
    cv2.polylines(img, [poly], True, DARK, thickness + 2, cv2.LINE_AA)
    cv2.polylines(img, [poly], True, color, thickness, cv2.LINE_AA)


def draw_angle_overlay(image, row, eye_label, valid_ratio, factor=2, show_rows=True, feet=("left", "right"), header=True):
    """Heatmap + forefoot / hindfoot contours, Point 1 / Point 2, axis, vertical reference and angle per valid foot.

    row: one per-frame record of spot_marching_module (left/right "points", "angle",
         "valid", "area_pct"). show_rows=False leaves out the zone lines and contour
         outlines. Returns a new BGR image (upscaled by `factor`).
    """
    img = upscale(image, factor)
    k = float(factor)
    h, w = img.shape[:2]
    s = max(0.6, w / 720.0)
    for foot, color in ((f, c) for f, c in (("left", GREEN), ("right", ORANGE)) if f in feet):
        d = row.get(foot) or {}
        pts = d.get("points")
        if not d.get("valid") or not pts or not _ok(d.get("angle")) or pts.get("p1") is None or pts.get("p2") is None:
            continue
        p1 = pts["p1"]
        p2 = pts["p2"]
        if show_rows:
            outlines = [outline_points(o) for o in (pts.get("fore_outline"), pts.get("hind_outline")) if o]
            xs = [int(x) for o in outlines for x in o[:, 0]] or [p1[0], p2[0]]
            x0 = int(round((min(xs) - 12) * k))
            x1 = int(round((max(xs) + 12) * k))
            # zone limits: end of the forefoot zone, start of the hindfoot zone (midfoot in between)
            for key, idx in (("fore_zone", 1), ("hind_zone", 0)):
                zone = pts.get(key)
                if zone:
                    y = int(round((zone[idx] + (0.5 if idx else -0.5)) * k))     # between two rows
                    _dashed(img, (x0, y), (x1, y), (210, 210, 210), max(1, int(s)), 6, 6)
            _outline(img, pts.get("fore_outline"), k, WHITE, max(1, int(2 * s)))
            _outline(img, pts.get("hind_outline"), k, WHITE, max(1, int(2 * s)))
        a, b = _pt(p1, k), _pt(p2, k)
        # vertical reference through Point 2, up to Point 1's height and a bit beyond
        top_y = int(round(min(p1[1], p2[1]) * k - 30 * k))
        _dashed(img, (b[0], b[1]), (b[0], max(0, top_y)), WHITE, max(1, int(2 * s)), 12, 8)
        line_color = _setting_bgr("spot_line_color", YELLOW)
        point_color = _setting_bgr("spot_point_color", GREEN)
        cv2.line(img, b, a, line_color, max(2, int(3 * s)), cv2.LINE_AA)
        # angle arc at Point 2 between the vertical (up) and the axis
        ang = float(d["angle"])
        ang_img = -ang if foot == "left" else ang          # the arc is drawn in image terms
        radius = int(55 * s)
        start, end = sorted((-90.0, -90.0 + ang_img))
        cv2.ellipse(img, b, (radius, radius), 0, start, end, WHITE, max(1, int(2 * s)), cv2.LINE_AA)
        cv2.circle(img, a, int(9 * s), point_color, -1, cv2.LINE_AA)
        cv2.circle(img, a, int(9 * s), DARK, max(1, int(2 * s)), cv2.LINE_AA)
        cv2.circle(img, b, int(9 * s), point_color, -1, cv2.LINE_AA)
        cv2.circle(img, b, int(9 * s), DARK, max(1, int(2 * s)), cv2.LINE_AA)
        _text(img, "P1", (a[0] + 12 * s, a[1] - 10 * s), 0.55 * s, point_color, max(1, int(s)))
        _text(img, "P2", (b[0] + 12 * s, b[1] + 22 * s), 0.55 * s, point_color, max(1, int(s)))
        _text(img, f"{ang:+.1f} deg", (a[0] - 50 * s, a[1] - 40 * s), 0.8 * s, line_color, max(1, int(2 * s)))
    # header
    if not header:
        return img
    lines = [f"{eye_label}  |  Frame {row.get('frame')}"]
    for foot in feet:
        d = row.get(foot) or {}
        name = foot.title()
        pct = d.get("area_pct", float("nan"))
        if d.get("valid") and _ok(d.get("angle")):
            lines.append(f"{name}: {d['angle']:+.1f} deg  (area {pct:.0f}%)")
        elif d.get("valid"):
            lines.append(f"{name}: not calculated (foot too short)")
        else:
            pct_txt = f"{pct:.0f}%" if _ok(pct) else "0%"
            lines.append(f"{name}: not calculated, area {pct_txt} < {valid_ratio * 100:.0f}%")
    y = int(26 * s)
    for i, line in enumerate(lines):
        _text(img, line, (10 * s, y), (0.65 if i == 0 else 0.55) * s, WHITE if i == 0 else (225, 225, 225),
              max(1, int(s * (2 if i == 0 else 1))))
        y += int(26 * s)
    return img


def draw_distance_overlay(image, row, eye_label, factor=2):
    """Heatmap + each foot's progression line extended to where the contact ends + the front / back end distances."""
    img = upscale(image, factor)
    k = float(factor)
    s = max(0.6, img.shape[1] / 720.0)
    dist = row.get("distance")
    header = [f"{eye_label}  |  Frame {row.get('frame')}"]
    if not dist:
        header.append("Distance needs both feet above the area threshold in this frame.")
    else:
        th = max(2, int(3 * s))
        for side in ("left", "right"):
            e = dist["ends"][side]
            # the extended progression line, back end -> front end
            cv2.line(img, _pt(e["back"], k), _pt(e["front"], k), YELLOW, max(1, int(2 * s)), cv2.LINE_AA)
            pts = (row.get(side) or {}).get("points")
            if pts:
                for p, c in ((pts.get("p1"), GREEN), (pts.get("p2"), RED)):
                    if p is not None:
                        cv2.circle(img, _pt(p, k), int(5 * s), c, -1, cv2.LINE_AA)
            for key, color in (("front", CYAN), ("back", MAGENTA)):
                cv2.circle(img, _pt(e[key], k), int(8 * s), color, -1, cv2.LINE_AA)
                cv2.circle(img, _pt(e[key], k), int(8 * s), DARK, max(1, int(2 * s)), cv2.LINE_AA)
        for pair_key, val_key, color in (("forefoot_pair", "forefoot_cm", CYAN), ("hindfoot_pair", "hindfoot_cm", MAGENTA)):
            pair, value = dist.get(pair_key), dist.get(val_key)
            if pair and _ok(value):
                a, b = _pt(pair[0], k), _pt(pair[1], k)
                cv2.line(img, a, b, color, th, cv2.LINE_AA)
                mid = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
                _text(img, f"{value:.2f} cm", (mid[0] - 40 * s, mid[1] - 12 * s), 0.6 * s, color, max(1, int(s)))
    y = int(26 * s)
    for i, line in enumerate(header):
        _text(img, line, (10 * s, y), (0.65 if i == 0 else 0.55) * s, WHITE, max(1, int(s * (2 if i == 0 else 1))))
        y += int(26 * s)
    return img
