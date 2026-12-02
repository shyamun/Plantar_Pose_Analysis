"""
dynamic_demo.py - virtual walking mat for the Dynamic test (Demo Mat).

v37: every demo test picks its walk at random from fixed LISTS of values, so the analysis can be
checked against known numbers (they are saved with the session and shown next to the measured
values in Data Retrieval -> Dynamic -> Info):

    foot angle     left and right independently from FOOT_ANGLE_CHOICES_DEG  (-15 .. +15 deg,
                   foot progression angle: + = toe-out, - = toe-in, the same sign for both feet)
    arch type      ARCH_CHOICES  (flat / mid / high arch = the "foot index")
    stride length  left (left heel -> next left heel) and right independently from STRIDE_CHOICES_CM
    step width     lateral distance between the left and right heel points, STEP_WIDTH_CHOICES_CM
    walking speed  SPEED_CHOICES_M_S  (the walker moves at this constant speed)
    foot length    FOOT_LENGTH_CHOICES_CM,  leading foot  LEADING_FOOT_CHOICES
    footprints     always N_FOOTPRINTS = 4 on the mat (L R L R or R L R L)

A 135 cm mat holds 4 footprints only with short strides (the strides in the list are 50-65 cm):
the 4 heel points span stride/2 + stride + a foot length.

Every footprint is PLACED BY ITS HEEL POINT - the area centroid of the heel-end 30 % of the footprint
(the reference point dynamic_gait.py measures) - so stride length, step width and speed come out of
the analysis as the chosen values (within the 1 cm cell size).

The test starts with a static stance (static_frame): both feet flat, side by side at the chosen step
width and foot angles, carrying the body weight. It also calibrates ADC counts to newtons for the walk.

Coordinates (same convention as dynamic_gait.py, which analyses the frames)
---------------------------------------------------------------------------
    x   across the mat, 0 .. width_cm,   +x = the walker's RIGHT-hand side
    y   along the mat,  0 .. length_cm,  the walk starts at y = 0 and advances toward +y
    frame[row, col]   row = along y (row 0 = initial end, drawn at the BOTTOM),  col = along x
    foot axis angle   0 deg = along +y, positive = toes turned toward +x (to the right)
    foot progression angle (FPA)   positive = toe-out, negative = toe-in, for BOTH feet
        right foot: FPA = +axis angle        left foot: FPA = -axis angle

What is simulated (unchanged from v35)
-------------------------------------
* every foot is a sum of Gaussian pressure blobs (heel pad, lateral midfoot band, five metatarsal
  heads, hallux and four lesser toes) whose weights follow the stance phase: heel strike -> foot flat
  -> heel off -> toe off. Heel-to-toe progression, double support and swing are visible and measurable
* sensor effects: a fixed per-cell sensitivity map, a small noise floor, frame-to-frame gain jitter and 10-bit ADC
  quantisation / clipping (v38.3: no random single-cell spikes - the demo mat looks as clean as the Postural one)
* reproducible: the same seed gives the same walk and the same frames (every frame is generated from
  (seed, frame index) - the order the frames are requested in does not matter)

The data are synthetic: they exercise the pipeline and the UI, they are not clinical measurements.
"""

import math

import numpy as np

DEMO_MAT_WIDTH_CM = 45.0
DEMO_MAT_LENGTH_CM = 135.0
DEMO_CELL_CM = 1.0            # one sensor cell = 1 cm x 1 cm  ->  135 x 45 cells
DEMO_FPS = 25.0               # demo sampling rate
ADC_MAX = 1023

ADC_SCALE = 760.0             # ADC of a fully loaded heel pad while walking (v35: 520). Standing on two feet gives
                              # about a third of it, enough for whole footprints above the ADC threshold
LEAD_IN_S = 0.6               # empty mat before the first step
TAIL_S = 0.6                  # empty mat after the last foot has left

# ---- v37: the lists every demo test picks from (Settings -> Dynamic can replace them, see demo_choices)
FOOT_ANGLE_CHOICES_DEG = (-15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0)
ARCH_CHOICES = ("Flat foot", "Mid arch", "High arch")
STRIDE_CHOICES_CM = (50.0, 55.0, 60.0, 65.0)
STEP_WIDTH_CHOICES_CM = (6.0, 8.0, 10.0, 12.0, 14.0)
SPEED_CHOICES_M_S = (0.4, 0.5, 0.6, 0.7)
FOOT_LENGTH_CHOICES_CM = (23.0, 24.0, 25.0, 26.0)        # footprint length
LEADING_FOOT_CHOICES = ("left", "right")
N_FOOTPRINTS = 4

STANCE_FRACTION = 0.62        # stance = 62 % of the stride time (normal walking: ~60 %)
HEEL_FRACTION = 0.30          # heel point = area centroid of the heel-end 30 % of the footprint
START_MARGIN_CM = 3.0         # empty mat behind the first heel
MIN_STEP_CM = 10.0            # shortest step a list combination may produce
FOOTPRINT_CLEARANCE_CM = 3.0  # successive footprints must stay this far apart (else the pick is drawn again;
                              # the analysis bridges gaps up to 2 cm inside a footprint)
MAX_REDRAWS = 200
END_MARGIN_CM = 3.0           # empty mat in front of the last toes

# the analysis' contact rule (dynamic_gait.DEFAULT_CONFIG) - used to place the heel points exactly
_ANALYSIS_THRESHOLD = 50.0 * 0.5
_ANALYSIS_SMOOTH_CM = 1.0

# (position along the foot 0 = heel .. 1 = toe, lateral offset in foot widths [+ = lateral / outer side],
#  sigma along (foot lengths), sigma across (foot widths), amplitude, stance window)
_FOOT_PARTS = (
    (0.10, 0.00, 0.075, 0.26, 1.00, "heel"),
    (0.42, 0.20, 0.120, 0.14, 0.55, "mid"),        # lateral midfoot band; scaled by the arch type
    (0.70, 0.22, 0.060, 0.12, 0.75, "fore"),       # 5th metatarsal head
    (0.72, 0.00, 0.060, 0.12, 0.90, "fore"),       # 3rd
    (0.72, -0.22, 0.065, 0.13, 1.00, "fore"),      # 1st (medial)
    (0.93, -0.24, 0.050, 0.10, 0.55, "toes"),      # hallux
    (0.90, -0.07, 0.035, 0.06, 0.25, "toes"),
    (0.88, 0.06, 0.035, 0.06, 0.22, "toes"),
    (0.86, 0.17, 0.032, 0.055, 0.18, "toes"),
    (0.83, 0.27, 0.030, 0.050, 0.14, "toes"),
)

# stance phase windows (a, b, c, d): rise a->b, plateau b->c, fall c->d  (fractions of the stance)
_WINDOWS = {
    "heel": (0.00, 0.05, 0.20, 0.48),
    "mid": (0.04, 0.22, 0.40, 0.72),
    "fore": (0.18, 0.45, 0.70, 0.97),
    "toes": (0.40, 0.60, 0.80, 1.00),
}

# arch type -> (amplitude factor, width factor) of the lateral midfoot band. Chosen so that the
# Cavanagh-Rodgers arch index measured on the footprint falls in the class (flat >= 0.26,
# normal 0.21-0.26, high <= 0.21): see tests/test_dynamic_v37.py
ARCH_MIDFOOT = {"Flat foot": (0.75, 1.60), "Mid arch": (0.32, 0.72), "High arch": (0.17, 0.40)}
ARCH_MID_FACTOR = {k: v[0] for k, v in ARCH_MIDFOOT.items()}         # v35 name, kept for old code
FOOT_TYPES = tuple(ARCH_MIDFOOT)

# standing on both feet: every part loaded at once. Relative to its peak while walking (heel strike, push-off)
# a part carries less when standing; the midfoot band least so (it is loaded at foot-flat while walking too).
# The whole frame is then scaled to the body weight (see VirtualWalkMat._static_clean)
STANDING_WEIGHTS = {"heel": 1.5, "mid": 2.0, "fore": 1.0, "toes": 0.9}
# midfoot weight when standing, by arch type (chosen so that the arch index of the standing footprint falls in
# the same class as the walking one - see tests/test_dynamic_v37.py)
STANDING_MID_WEIGHT = {"Flat foot": 2.7, "Mid arch": 4.6, "High arch": 7.3}
STATIC_EXTRA_WIDTH_CM = 6.0   # standing: heel centres this much further apart than the walking step width


def _bump(tau, a, b, c, d):
    """0 -> 1 -> 0 raised-cosine window."""
    if tau <= a or tau >= d:
        return 0.0
    if tau < b:
        return 0.5 - 0.5 * math.cos(math.pi * (tau - a) / (b - a))
    if tau <= c:
        return 1.0
    return 0.5 + 0.5 * math.cos(math.pi * (tau - c) / (d - c))


def stance_weights(tau):
    """Weight (0..1) of heel / mid / fore / toes at stance fraction tau (0 = heel strike, 1 = toe off)."""
    return {k: _bump(tau, *w) for k, w in _WINDOWS.items()}


# ============================================================
# the lists
# ============================================================

def _clean_list(values, default, lo=None, hi=None):
    out = []
    for v in values or ():
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(f):
            continue
        if lo is not None and f < lo:
            continue
        if hi is not None and f > hi:
            continue
        out.append(f)
    return tuple(out) if out else tuple(default)


def demo_choices(overrides=None):
    """The value lists one demo walk is picked from. `overrides` (Settings -> Dynamic) may replace any
    list: {"foot_angles_deg", "strides_cm", "step_widths_cm", "speeds_m_s", "foot_lengths_cm", "arches"}."""
    o = overrides or {}
    arches = tuple(a for a in (o.get("arches") or ARCH_CHOICES) if a in ARCH_MIDFOOT) or ARCH_CHOICES
    return {
        "foot_angles_deg": _clean_list(o.get("foot_angles_deg"), FOOT_ANGLE_CHOICES_DEG, -30, 30),
        "arches": arches,
        "strides_cm": _clean_list(o.get("strides_cm"), STRIDE_CHOICES_CM, 20, 200),
        "step_widths_cm": _clean_list(o.get("step_widths_cm"), STEP_WIDTH_CHOICES_CM, 0, 30),
        "speeds_m_s": _clean_list(o.get("speeds_m_s"), SPEED_CHOICES_M_S, 0.1, 3.0),
        "foot_lengths_cm": _clean_list(o.get("foot_lengths_cm"), FOOT_LENGTH_CHOICES_CM, 15, 35),
        "leading_foot": LEADING_FOOT_CHOICES,
    }


def format_list(values, unit=""):
    return ", ".join(f"{v:g}" for v in values) + (f" {unit}" if unit else "")


# ============================================================
# one foot, high resolution: where is its heel point?
# ============================================================

def _foot_field(X, Y, cx, cy, axis_deg, side, foot_len, arch, weights, amp):
    """Pressure field (ADC counts) of one foot on the grid X, Y (cm)."""
    Wf = 0.385 * foot_len
    th = math.radians(axis_deg)
    vx, vy = math.sin(th), math.cos(th)                 # toward the toes
    rx, ry = math.cos(th), -math.sin(th)                # the foot's own right-hand side
    lat_sign = 1.0 if side == "right" else -1.0         # outer (lateral) side of this foot
    mid_amp, mid_wid = ARCH_MIDFOOT.get(arch, ARCH_MIDFOOT["Mid arch"])
    dx, dy = X - cx, Y - cy
    u = dx * vx + dy * vy
    s = dx * rx + dy * ry
    field = np.zeros(X.shape, dtype=np.float32)
    for pos, lat, sl, sw, a, key in _FOOT_PARTS:
        weight = weights.get(key, 0.0)
        if weight <= 1e-4:
            continue
        if key == "mid":
            a, sw = a * mid_amp, sw * mid_wid
        pu = (pos - 0.5) * foot_len
        ps = lat * Wf * lat_sign
        field += (a * weight * np.exp(-0.5 * (((u - pu) / (sl * foot_len)) ** 2 + ((s - ps) / (sw * Wf)) ** 2))
                  ).astype(np.float32)
    return field * (ADC_SCALE * amp)


def _foot_union(model_len, arch, amp, res_cm):
    """(xs, ys, union, peak) of one RIGHT foot pointing along +y, centred at (0, 0), over its whole stance:
    union = what the analysis calls contact (smoothed frame >= half the ADC threshold), peak = the
    largest pressure each point reaches."""
    import cv2
    half_w = 0.385 * model_len * 1.6
    xs = np.arange(-half_w, half_w + res_cm, res_cm)
    ys = np.arange(-0.85 * model_len, 0.85 * model_len + res_cm, res_cm)
    X, Y = np.meshgrid(xs, ys)
    sig = _ANALYSIS_SMOOTH_CM / res_cm
    union = np.zeros(X.shape, dtype=bool)
    peak = np.zeros(X.shape, dtype=np.float32)
    for tau in np.linspace(0.0, 1.0, 81):
        f = _foot_field(X, Y, 0.0, 0.0, 0.0, "right", model_len, arch, stance_weights(tau), amp)
        if f.max() < _ANALYSIS_THRESHOLD:
            continue
        union |= cv2.GaussianBlur(f, (0, 0), sig) >= _ANALYSIS_THRESHOLD
        np.maximum(peak, f, out=peak)
    return xs, ys, union, peak


def foot_reference(foot_len, arch, amp, res_cm=0.25):
    """Everything the walk plan needs to know about one foot's footprint, in the foot's own frame.

    The Gaussian foot model is scaled so that its FOOTPRINT (the contact region over the whole stance, as
    dynamic_gait.py detects it) is `foot_len` long. Returned for a RIGHT foot pointing along +y:
        model_length_cm    length parameter of the Gaussian model that gives that footprint
        heel_u, heel_s     heel point (area centroid of the heel-end 30 %): cm from the model centre, along
                           the axis / toward the foot's right
        heel_edge_u, toe_edge_u   back and front end of the footprint (cm along the axis)
        axis_offset_deg    angle the forefoot / hindfoot contour line (the measured foot axis) makes with
                           the model axis; the walk plan turns the model by -offset, so the MEASURED foot
                           progression angle is the picked one
        outline_us         footprint outline (cm, u along the axis, s to the right) - touching checks
    """
    import cv2
    from core import spot_geometry as SG
    model_len = float(foot_len)
    for _ in range(3):
        xs, ys, union, peak = _foot_union(model_len, arch, amp, res_cm)
        rr, cc = np.nonzero(union)
        extent = float(ys[rr].max() - ys[rr].min())
        model_len *= float(foot_len) / max(extent, 1e-6)
    xs, ys, union, peak = _foot_union(model_len, arch, amp, res_cm)
    rr, cc = np.nonzero(union)
    u, s = ys[rr], xs[cc]
    u0, u1 = float(u.min()), float(u.max())
    heel = u <= u0 + HEEL_FRACTION * (u1 - u0)
    # measured foot axis of this footprint (toes up in the picture: flip the rows)
    pts = SG.progression_points(np.ascontiguousarray(union[::-1]), np.ascontiguousarray(peak[::-1]))
    offset = float(SG.progression_angle(pts["p1"], pts["p2"])) if pts and pts["ok"] else 0.0
    cnts, _ = cv2.findContours(union.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outline = max(cnts, key=cv2.contourArea).reshape(-1, 2)
    outline_us = np.column_stack([ys[outline[:, 1]], xs[outline[:, 0]]]).astype(np.float32)
    return {"model_length_cm": float(model_len), "heel_u": float(u[heel].mean()), "heel_s": float(s[heel].mean()),
            "heel_edge_u": u0, "toe_edge_u": u1, "axis_offset_deg": offset, "outline_us": outline_us}


def _placed_outline(ref, side, centre, axis_deg):
    """Footprint outline of one placed foot in mat coordinates (cm)."""
    th = math.radians(axis_deg)
    a = np.array([math.sin(th), math.cos(th)])
    r = np.array([math.cos(th), -math.sin(th)])
    us = ref["outline_us"]
    s = us[:, 1] if side == "right" else -us[:, 1]
    return np.asarray(centre)[None, :] + us[:, 0:1] * a[None, :] + s[:, None] * r[None, :]


def _min_distance(p, q):
    d = p[:, None, :] - q[None, :, :]
    return float(np.sqrt((d ** 2).sum(axis=2)).min())


# ============================================================
# the walk
# ============================================================

def pick_parameters(rng, choices):
    """One random pick from every list."""
    def one(values):
        return values[int(rng.integers(len(values)))]

    return {
        "fpa_left_deg": float(one(choices["foot_angles_deg"])),
        "fpa_right_deg": float(one(choices["foot_angles_deg"])),
        "foot_type": str(one(choices["arches"])),
        "stride_left_cm": float(one(choices["strides_cm"])),
        "stride_right_cm": float(one(choices["strides_cm"])),
        "step_width_cm": float(one(choices["step_widths_cm"])),
        "speed_m_s": float(one(choices["speeds_m_s"])),
        "foot_length_cm": float(one(choices["foot_lengths_cm"])),
        "leading_foot": str(one(choices["leading_foot"])),
    }


_REF_CACHE = {}


def _reference(foot_len, arch, gain):
    key = (round(float(foot_len), 3), arch, round(float(gain), 3))
    if key not in _REF_CACHE:
        if len(_REF_CACHE) > 64:
            _REF_CACHE.clear()
        _REF_CACHE[key] = foot_reference(foot_len, arch, gain)
    return _REF_CACHE[key]


def _layout(picked, ref, width_cm):
    """Heel points (x, y), sides and model placement of the 4 footprints for one pick."""
    lead = picked["leading_foot"]
    other = "right" if lead == "left" else "left"
    mid_x = width_cm / 2.0
    w = picked["step_width_cm"]
    heel_x = {"left": mid_x - w / 2.0, "right": mid_x + w / 2.0}
    y0 = START_MARGIN_CM + (ref["heel_u"] - ref["heel_edge_u"])
    s_lead, s_other = picked[f"stride_{lead}_cm"], picked[f"stride_{other}_cm"]
    # the second foot lands so that the three steps are as even as the two strides allow
    first_step = 0.25 * (s_lead + s_other)
    heel_y = [y0, y0 + first_step, y0 + s_lead, y0 + first_step + s_other]
    sides = [lead, other, lead, other][:N_FOOTPRINTS]
    feet = []
    for side, hy in zip(sides, heel_y):
        fpa = picked[f"fpa_{side}_deg"]
        model_fpa = fpa - ref["axis_offset_deg"]                    # see foot_reference
        axis = model_fpa if side == "right" else -model_fpa         # image convention: + = toes to +x
        th = math.radians(axis)
        a = np.array([math.sin(th), math.cos(th)])                  # heel -> toe
        r = np.array([math.cos(th), -math.sin(th)])                 # the foot's right-hand side
        lat = ref["heel_s"] if side == "right" else -ref["heel_s"]  # the model is mirrored for a left foot
        centre = np.array([heel_x[side], hy]) - ref["heel_u"] * a - lat * r
        feet.append({"side": side, "heel": (heel_x[side], hy), "centre": centre, "axis": axis, "fpa": fpa})
    return feet, heel_y


def _problem(picked, ref, feet, width_cm, length_cm):
    """Why this pick cannot be walked on this mat (None = fine)."""
    lead = picked["leading_foot"]
    other = "right" if lead == "left" else "left"
    if min(picked[f"stride_{lead}_cm"], picked[f"stride_{other}_cm"]) < \
            0.25 * (picked[f"stride_{lead}_cm"] + picked[f"stride_{other}_cm"]) + MIN_STEP_CM:
        return "a foot would land behind the one before it"
    outlines = [_placed_outline(ref, f["side"], f["centre"], f["axis"]) for f in feet]
    for o in outlines:
        if o[:, 0].min() < 0.5 or o[:, 0].max() > width_cm - 0.5:
            return "a footprint would leave the mat sideways"
        if o[:, 1].min() < 0.5 or o[:, 1].max() > length_cm - END_MARGIN_CM:
            return "the 4 footprints do not fit on the mat"
    for o1, o2 in zip(outlines, outlines[1:]):
        if _min_distance(o1, o2) < FOOTPRINT_CLEARANCE_CM:
            return "two footprints would touch"
    return None


def _static_stance(picked, ref, width_cm, heel_y):
    """Standing: heel points side by side, STATIC_EXTRA_WIDTH_CM wider than the walking step width, and
    wider still if the feet (with their picked angles) would touch."""
    w = picked["step_width_cm"] + STATIC_EXTRA_WIDTH_CM
    while True:
        heel_x = {"left": width_cm / 2.0 - w / 2.0, "right": width_cm / 2.0 + w / 2.0}
        outl = []
        for side in ("left", "right"):
            model_fpa = picked[f"fpa_{side}_deg"] - ref["axis_offset_deg"]
            axis = model_fpa if side == "right" else -model_fpa
            th = math.radians(axis)
            a = np.array([math.sin(th), math.cos(th)])
            r = np.array([math.cos(th), -math.sin(th)])
            lat = ref["heel_s"] if side == "right" else -ref["heel_s"]
            centre = np.array([heel_x[side], heel_y]) - ref["heel_u"] * a - lat * r
            outl.append(_placed_outline(ref, side, centre, axis))
        if _min_distance(*outl) >= FOOTPRINT_CLEARANCE_CM + 1.0 or w >= width_cm - 12.0:
            break
        w += 1.0
    return {"heel_y_cm": float(heel_y), "heel_x_cm": heel_x, "width_cm": float(w)}


def make_walk_plan(seed=None, width_cm=DEMO_MAT_WIDTH_CM, length_cm=DEMO_MAT_LENGTH_CM, weight_kg=70.0,
                   fps=DEMO_FPS, choices=None):
    """The whole demo test as data: the values picked from the lists and every footprint.

    A pick that cannot be walked on the mat (4 footprints do not fit, a foot would land behind the one
    before it, or two footprints would touch - feet placed on top of each other) is drawn again; the
    number of re-draws is stored ("redraws").
    """
    width_cm, length_cm = float(width_cm), float(length_cm)
    choices = choices or demo_choices()
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2 ** 31))
    rng = np.random.default_rng(int(seed))
    # one footprint pressure scale for every subject: the force comes from the static stance calibration
    # (body weight), and the footprint shape - arch index included - does not change with the weight
    gain = 1.0
    redraws, reasons = 0, {}
    for attempt in range(MAX_REDRAWS + 1):
        picked = pick_parameters(rng, choices)
        ref = _reference(picked["foot_length_cm"], picked["foot_type"], gain)
        feet, heel_y = _layout(picked, ref, width_cm)
        why = _problem(picked, ref, feet, width_cm, length_cm)
        if why is None:
            break
        reasons[why] = reasons.get(why, 0) + 1
        redraws += 1
    foot_len = picked["foot_length_cm"]
    model_len = ref["model_length_cm"]
    v = picked["speed_m_s"] * 100.0                                  # cm / s
    # one cadence for the whole walk (a step takes the same time, long or short): the walker covers the
    # heel points at the chosen average speed  (heel progression / time between first and last contact)
    step_t = (heel_y[-1] - heel_y[0]) / (len(heel_y) - 1) / v
    stride_t = 2.0 * step_t
    stance = STANCE_FRACTION * stride_t
    steps = []
    for k, f in enumerate(feet):
        t_on = LEAD_IN_S + k * step_t
        amp = float(gain * rng.uniform(0.97, 1.03))
        steps.append({"index": k, "side": f["side"], "t_on": float(t_on), "t_off": float(t_on + stance),
                      "cx_cm": float(f["centre"][0]), "cy_cm": float(f["centre"][1]),
                      "heel_x_cm": float(f["heel"][0]), "heel_y_cm": float(f["heel"][1]),
                      "axis_deg": float(f["axis"]), "fpa_deg": float(f["fpa"]),
                      "foot_length_cm": foot_len, "model_length_cm": model_len,
                      "foot_width_cm": 0.385 * model_len, "amp": amp})
    duration = max(st["t_off"] for st in steps) + TAIL_S
    step_lengths = [heel_y[i + 1] - heel_y[i] for i in range(len(heel_y) - 1)]
    truth = {
        "fpa_left_deg": picked["fpa_left_deg"], "fpa_right_deg": picked["fpa_right_deg"],
        "foot_type": picked["foot_type"],
        "stride_left_cm": picked["stride_left_cm"], "stride_right_cm": picked["stride_right_cm"],
        "step_width_cm": picked["step_width_cm"], "speed_m_s": picked["speed_m_s"], "speed_cm_s": v,
        "foot_length_cm": foot_len, "leading_foot": picked["leading_foot"], "footprints": len(steps),
        "step_lengths_cm": step_lengths, "cadence_steps_min": 60.0 / step_t,
        "stance_s": stance, "stride_time_s": stride_t, "step_time_s": step_t,
    }
    ref_public = {k: v for k, v in ref.items() if k != "outline_us"}
    return {
        "version": 2, "seed": int(seed), "mat_width_cm": width_cm, "mat_length_cm": length_cm, "fps": float(fps),
        "choices": {k: list(v) for k, v in choices.items()}, "picked": dict(picked), "truth": truth,
        "redraws": redraws, "redraw_reasons": reasons,
        "foot_length_cm": foot_len, "foot_width_cm": 0.385 * model_len, "foot_type": picked["foot_type"],
        "step_length_cm": float(np.mean(step_lengths)), "step_time_s": step_t,
        "step_width_cm": picked["step_width_cm"], "walking_speed_m_s": picked["speed_m_s"],
        "weight_kg": float(weight_kg), "duration_s": float(duration), "heel_reference": ref_public, "gain": gain,
        "static": _static_stance(picked, ref, width_cm, heel_y[0] + 4.0),
        "steps": steps,
        "note": "Synthetic demo walk - illustrative, not a clinical measurement.",
    }


class VirtualWalkMat:
    """Frame source for the Dynamic test when "Use Demo Mat" is on.

        mat = VirtualWalkMat(seed=7)
        mat.shape            (rows, cols) = (135, 45)
        mat.static_frame(k)  standing on the mat (the static stance at the start of the test)
        mat.frame(k)         walk frame k (float32 ADC, 0..1023), time k / mat.fps
        mat.n_frames         frames until the walk has left the mat (+ a short empty tail)
        mat.plan["picked"]   the values picked from the lists for this test
    """

    def __init__(self, seed=None, width_cm=DEMO_MAT_WIDTH_CM, length_cm=DEMO_MAT_LENGTH_CM, weight_kg=70.0,
                 cell_cm=DEMO_CELL_CM, fps=DEMO_FPS, choices=None):
        self.width_cm, self.length_cm = float(width_cm), float(length_cm)
        self.cell_cm = float(cell_cm)
        self.cols = max(8, int(round(self.width_cm / self.cell_cm)))
        self.rows = max(16, int(round(self.length_cm / self.cell_cm)))
        self.fps = float(fps)
        self.plan = make_walk_plan(seed, self.width_cm, self.length_cm, weight_kg, fps, choices=choices)
        self.seed = self.plan["seed"]
        self.n_frames = int(math.ceil(self.plan["duration_s"] * self.fps)) + 1
        # cell centres in cm
        cw, ch = self.width_cm / self.cols, self.length_cm / self.rows
        self._x = (np.arange(self.cols) + 0.5) * cw
        self._y = (np.arange(self.rows) + 0.5) * ch
        self._X, self._Y = np.meshgrid(self._x, self._y)           # (rows, cols)
        rng = np.random.default_rng([self.seed, 0xCE11])
        self._sensitivity = np.clip(rng.normal(1.0, 0.04, (self.rows, self.cols)), 0.85, 1.15).astype(np.float32)
        self._floor = np.clip(rng.normal(2.0, 0.7, (self.rows, self.cols)), 0.0, None).astype(np.float32)
        self._static_scale = None

    @property
    def shape(self):
        return (self.rows, self.cols)

    def time_of(self, k):
        return float(k) / self.fps

    def is_finished(self, k):
        return k >= self.n_frames

    def _foot(self, step, weights):
        if max(weights.values()) <= 1e-6:
            return None
        return _foot_field(self._X, self._Y, step["cx_cm"], step["cy_cm"], step["axis_deg"], step["side"],
                           step.get("model_length_cm", step["foot_length_cm"]), self.plan["foot_type"], weights,
                           step["amp"])

    def clean_frame(self, k):
        """Noise-free pressure (float) of walk frame k."""
        t = self.time_of(k)
        total = np.zeros((self.rows, self.cols), dtype=np.float32)
        for step in self.plan["steps"]:
            if step["t_on"] <= t < step["t_off"]:
                tau = (t - step["t_on"]) / (step["t_off"] - step["t_on"])
                f = self._foot(step, stance_weights(tau))
                if f is not None:
                    total += f
        return total

    def _sensor(self, pressure, k, salt):
        rng = np.random.default_rng([self.seed, salt, int(k)])
        pressure = pressure * self._sensitivity
        pressure *= float(1.0 + rng.normal(0, 0.02))                       # frame gain jitter
        pressure += self._floor + rng.normal(0, 0.8, pressure.shape).astype(np.float32)
        # v38.3: no random single-cell spikes any more - they showed as stray dots on the demo mat (the analysis still
        # rejects real ones: tests/test_dynamic_gait.py::test_noise_spikes_and_partial_contacts_are_not_steps)
        return np.clip(np.rint(pressure), 0, ADC_MAX).astype(np.float32)

    def frame(self, k):
        """ADC frame k of the walk: the walk plus sensor effects, quantised to 10 bit."""
        return self._sensor(self.clean_frame(int(k)), int(k), 0)

    # ---- static stance (v37) ----
    def static_steps(self):
        """The two standing feet: heel points side by side at the picked step width and foot angles."""
        p, ref = self.plan, self.plan["heel_reference"]
        out = []
        for side in ("left", "right"):
            fpa = p["picked"][f"fpa_{side}_deg"]
            model_fpa = fpa - ref.get("axis_offset_deg", 0.0)
            axis = model_fpa if side == "right" else -model_fpa
            th = math.radians(axis)
            a = np.array([math.sin(th), math.cos(th)])
            r = np.array([math.cos(th), -math.sin(th)])
            lat = ref["heel_s"] if side == "right" else -ref["heel_s"]
            heel = np.array([p["static"]["heel_x_cm"][side], p["static"]["heel_y_cm"]])
            c = heel - ref["heel_u"] * a - lat * r
            out.append({"side": side, "cx_cm": float(c[0]), "cy_cm": float(c[1]), "axis_deg": float(axis),
                        "fpa_deg": float(fpa), "heel_x_cm": float(heel[0]), "heel_y_cm": float(heel[1]),
                        "foot_length_cm": p["foot_length_cm"],
                        "model_length_cm": ref.get("model_length_cm", p["foot_length_cm"]), "amp": p["gain"]})
        return out

    def _standing_weights(self):
        w = dict(STANDING_WEIGHTS)
        w["mid"] = STANDING_MID_WEIGHT.get(self.plan["foot_type"], w["mid"])
        return w

    def _static_clean(self):
        if self._static_scale is None:
            # standing carries the body weight: the two feet together give the same ADC sum as one foot
            # carries on average in single support during the walk (so ADC -> N is the same in both)
            sums = []
            for k in range(self.n_frames):
                t = self.time_of(k)
                on = [s for s in self.plan["steps"] if s["t_on"] <= t < s["t_off"]]
                if len(on) == 1:
                    sums.append(float(self.clean_frame(k).sum()))
            single = float(np.mean(sums)) if sums else 1.0
            both = sum(float(self._foot(s, self._standing_weights()).sum()) for s in self.static_steps())
            self._static_scale = single / max(both, 1e-6)
        total = np.zeros((self.rows, self.cols), dtype=np.float32)
        for s in self.static_steps():
            total += self._foot(s, self._standing_weights()) * self._static_scale
        return total

    def static_frame(self, k=0):
        """ADC frame of the subject standing still on the mat (with sensor noise and a little sway)."""
        rng = np.random.default_rng([self.seed, 0x57A7, int(k)])
        sway = float(1.0 + 0.01 * rng.normal())
        return self._sensor(self._static_clean() * sway, int(k), 1)

    def ground_truth(self):
        """The planned footprints (for tests): time on/off, heel point, axis angle, foot size."""
        return [dict(s) for s in self.plan["steps"]]

    def truth(self):
        """The values picked for this test (what the analysis should measure)."""
        return dict(self.plan["truth"])

    def describe(self):
        p, t = self.plan, self.plan["truth"]
        return (f"Virtual mat {self.width_cm:g} x {self.length_cm:g} cm ({self.cols} x {self.rows} cells) · "
                f"{t['foot_type']} · FPA L {t['fpa_left_deg']:+g}° R {t['fpa_right_deg']:+g}° · "
                f"stride L {t['stride_left_cm']:g} R {t['stride_right_cm']:g} cm · width {t['step_width_cm']:g} cm · "
                f"{t['speed_m_s']:g} m/s · {len(p['steps'])} footprints · seed {self.seed}")
