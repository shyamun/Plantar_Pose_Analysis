"""Built-in virtual 16x16 pressure mat for software testing (not a fake COM port).

generate_matrix(elapsed, phase, spot_marching=False, mode=None) returns one
synthetic sensor frame. It is fed through the normal acquisition / recording
pipeline exactly like a frame from the real mat.

Modes
-----
    "static"         both feet planted, toes slightly out (V shape)
    "postural"       standing still, small natural sway; a little more with
                     eyes closed
    "spot_marching"  marching in place: LEFT lifts, RIGHT lifts, LEFT ... with
                     short double-support phases. While a foot is in the air it
                     has no contact, while it loads/unloads its contact area is
                     partial, so the per-foot 85 % area rule has real gaps. Both
                     feet keep a clear V (toe-out) progression angle that varies
                     a few degrees from step to step, so the angle overlay can be
                     checked by eye.

Geometry is in sensor cells: x = column (left -> right), y = row; row 0 is
drawn at the BOTTOM of the heatmap (origin "lower"), so +y is toward the toes.
Angles follow the analysis convention: 0 = foot axis vertical, + = toe end
toward the image right. Raw image angle: left-foot toe-out is negative, right-foot
toe-out positive.
"""
import math

import numpy as np

DEMO_MAT_NAME = "DEMO"
GRID = 16

TOE_OUT_DEG = 15.0          # V-shape: left foot -15 deg, right foot +15 deg
STEP_PERIOD_S = 1.3         # one full cycle = left step + right step
LEFT_CX, RIGHT_CX, FEET_CY = 3.85, 12.15, 7.6


def _gauss(y, x, cx, cy, s_lat, s_long, angle_deg, amp):
    """Gaussian blob whose long axis points along the foot axis (angle from vertical)."""
    a = math.radians(angle_deg)
    lx, ly = math.cos(a), -math.sin(a)        # lateral unit vector (x, y)
    vx, vy = math.sin(a), math.cos(a)         # longitudinal (toward the toes)
    dx, dy = x - cx, y - cy
    u = dx * lx + dy * ly
    v = dx * vx + dy * vy
    return amp * np.exp(-0.5 * ((u / s_lat) ** 2 + (v / s_long) ** 2))


# (lateral offset, longitudinal offset, sigma lateral, sigma longitudinal, amplitude, part)
_FOOT_PARTS = (
    (0.00, -2.90, 1.00, 1.30, 150.0, "heel"),
    (0.25, -0.25, 0.80, 1.90, 120.0, "mid"),     # lateral midfoot band (arch is medial)
    (0.10, 2.15, 1.20, 1.30, 215.0, "fore"),
    (-0.75, 4.15, 0.36, 0.50, 125.0, "toe"),
    (-0.22, 4.40, 0.33, 0.48, 105.0, "toe"),
    (0.28, 4.30, 0.32, 0.46, 95.0, "toe"),
    (0.74, 4.05, 0.30, 0.44, 80.0, "toe"),
)


def _foot(y, x, cx, cy, angle_deg, side, load=1.0, heel=1.0, fore=1.0):
    """One foot. side "left" mirrors the lateral offsets (big toe is medial)."""
    a = math.radians(angle_deg)
    lx, ly = math.cos(a), -math.sin(a)
    vx, vy = math.sin(a), math.cos(a)
    mirror = 1.0 if side == "right" else -1.0     # medial side faces the other foot
    m = np.zeros_like(x, dtype=float)
    for lat, lon, s_lat, s_long, amp, part in _FOOT_PARTS:
        k = heel if part == "heel" else (fore if part in ("fore", "toe") else 0.5 * (heel + fore))
        if k <= 0:
            continue
        px = cx + mirror * lat * lx + lon * vx
        py = cy + mirror * lat * ly + lon * vy
        m += _gauss(y, x, px, py, s_lat, s_long, angle_deg, amp * load * k)
    return m


def _noise(y, x, t):
    # sensor floor / noise: non-zero, far below the contact threshold after the noise floor
    return 1.0 + 0.45 * np.sin(x * 0.9 + y * 0.35 + t * 2.0)


def _standing(y, x, t, phase):
    sway_x = 0.12 * math.sin(t * 0.75)
    sway_y = 0.10 * math.sin(t * 0.55)
    if phase == "EYES_CLOSED":
        sway_x += 0.22 * math.sin(t * 1.4)
        sway_y += 0.18 * math.cos(t * 1.1)
    shift = 0.08 * math.sin(t * 0.9)               # slow left/right weight shift
    m = _foot(y, x, LEFT_CX + sway_x, FEET_CY + sway_y, -TOE_OUT_DEG + 1.2 * math.sin(t * 0.45), "left",
              load=1.0 + shift)
    m += _foot(y, x, RIGHT_CX + sway_x, FEET_CY + sway_y, TOE_OUT_DEG - 1.0 * math.sin(t * 0.40), "right",
               load=1.0 - shift)
    return m


def _swing_profile(phi):
    """(load, heel, fore) of a foot over its own cycle phase phi in [0, 1).

    0.00-0.45 stance (full contact)       0.45-0.52 heel-off, then toe-off
    0.52-0.80 in the air (no contact)     0.80-0.88 forefoot, then heel strike
    0.88-1.00 stance again
    With the other foot half a cycle later, both feet are in full contact for
    ~14 % of the time (double support) - the frames the inner-border distance
    needs.
    """
    if phi < 0.45 or phi >= 0.88:
        return 1.0, 1.0, 1.0
    if phi < 0.485:                                 # heel rises
        k = (phi - 0.45) / 0.035
        return 1.0, 1.0 - k, 1.0
    if phi < 0.52:                                  # forefoot unloads
        k = (phi - 0.485) / 0.035
        return 1.0 - k, 0.0, 1.0 - 0.6 * k
    if phi < 0.80:
        return 0.0, 0.0, 0.0
    if phi < 0.84:                                  # forefoot touches down
        k = (phi - 0.80) / 0.04
        return 0.4 + 0.6 * k, 0.0, 0.5 + 0.5 * k
    k = (phi - 0.84) / 0.04                         # heel comes down
    return 1.0, k, 1.0


def _marching(y, x, t, phase="EYES_OPEN"):
    closed = phase == "EYES_CLOSED"
    cycle = t / STEP_PERIOD_S + (0.17 if closed else 0.0)
    n = int(math.floor(cycle))
    # per-step variation (deterministic): angle +/- 3 deg (+/- 4.5 eyes closed), position +/- 0.25 cells
    rng = np.random.default_rng((2000 if closed else 1000) + n)
    jitter = rng.uniform(-1.0, 1.0, size=6)
    m = np.zeros_like(x, dtype=float)
    for side, offset, cx, base in (("left", 0.0, LEFT_CX, -TOE_OUT_DEG), ("right", 0.5, RIGHT_CX, TOE_OUT_DEG)):
        phi = (cycle + offset) % 1.0
        load, heel, fore = _swing_profile(phi)
        if load <= 0:
            continue
        j = jitter[:3] if side == "left" else jitter[3:]
        angle = base + (4.5 if closed else 3.0) * j[0]
        m += _foot(y, x, cx + 0.25 * j[1], FEET_CY + 0.25 * j[2], angle, side, load=load, heel=heel, fore=fore)
    return m


def generate_matrix(elapsed=0.0, phase="STATIC", spot_marching=False, mode=None):
    """Return one synthetic 16x16 sensor frame (ADC-like values 0..1023)."""
    y, x = np.mgrid[0:GRID, 0:GRID].astype(float)
    t = float(elapsed)
    phase = str(phase).upper()
    mode = (mode or ("spot_marching" if spot_marching else "postural")).lower()
    if mode == "spot_marching" and phase != "STATIC":
        m = _marching(y, x, t, phase)
    else:
        m = _standing(y, x, t, phase)
    m += _noise(y, x, t)
    return np.rint(np.clip(m, 0, 1023)).astype(float)
