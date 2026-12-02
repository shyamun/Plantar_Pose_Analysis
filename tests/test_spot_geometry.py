"""Checks of the Spot Marching geometry against hand-computable shapes.

    python -m pytest tests            (or:  python tests/test_spot_geometry.py)
"""
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import spot_geometry as G  # noqa: E402

H = W = 480
CM = 28.0 / 480


def ellipse_mask(cx, cy, half_len, half_wid, tilt_deg):
    """Filled ellipse whose long axis is tilted tilt_deg from vertical (+ = top to the right)."""
    m = np.zeros((H, W), np.uint8)
    # cv2.ellipse angle: rotation of the first axis (x) clockwise; long axis along y when angle=0
    cv2.ellipse(m, (cx, cy), (half_wid, half_len), tilt_deg, 0, 360, 1, -1)
    return m.astype(bool)


def test_vertical_rectangle_points_are_zone_centres():
    m = np.zeros((H, W), bool)
    m[100:400, 60:121] = True                        # 300 rows -> zones of 120 rows each
    pts = G.progression_points(m)
    assert pts["top_active_row"] == 100 and pts["bottom_active_row"] == 399
    assert pts["fore_zone"] == [100, 219] and pts["hind_zone"] == [280, 399]
    assert pts["p1"] == [90.0, 159.5]                # centre of rows 100..219, x 60..120
    assert pts["p2"] == [90.0, 339.5]                # centre of rows 280..399
    assert pts["fore_contours"] == 1 and pts["hind_contours"] == 1 and pts["ok"]
    assert abs(G.progression_angle(pts["p1"], pts["p2"])) < 1e-9


def test_two_forefoot_contours_use_the_lowest_one():
    """Toes and ball are separate contours: the first one from the bottom (the ball) is used."""
    m = np.zeros((H, W), bool)
    m[60:80, 150:170] = True                         # toes (top, x centre 159.5)
    m[100:160, 80:120] = True                        # ball (x centre 99.5, rows 100..159)
    m[300:400, 90:130] = True                        # heel
    pts = G.progression_points(m)
    assert pts["fore_contours"] == 2
    assert pts["p1"][0] == 99.5 and pts["p1"][1] == 129.5
    assert pts["p2"] == [109.5, 349.5]


def test_two_hindfoot_contours_use_the_lowest_one():
    m = np.zeros((H, W), bool)
    m[100:200, 100:140] = True                       # forefoot
    m[260:300, 40:80] = True                         # midfoot band; rows 280..299 are in the hindfoot zone
    m[320:400, 100:140] = True                       # heel (lowest)
    pts = G.progression_points(m)
    assert pts["hind_contours"] == 2
    assert pts["p2"] == [119.5, 359.5]


def test_small_specks_are_ignored():
    m = np.zeros((H, W), bool)
    m[100:200, 100:140] = True
    m[300:400, 100:140] = True
    m[395:399, 300:303] = True                       # 12 px speck lower than the heel
    pts = G.progression_points(m)
    assert pts["hind_contours"] == 1 and pts["p2"] == [119.5, 349.5]


def test_contour_is_drawn_at_half_of_the_zone_peak():
    """Blur halo / low-pressure band around the blobs is not part of the contour."""
    m = np.zeros((H, W), bool)
    m[80:420, 40:200] = True                         # contact incl. a wide halo
    pr = np.where(m, 0.1, 0.0).astype(np.float32)    # halo: 10 % of the peak
    pr[100:180, 60:100] = 1.0                        # forefoot blob (left)
    pr[320:400, 140:180] = 0.8                       # heel blob (right), its own zone peak
    pts = G.progression_points(m, pr)
    assert pts["p1"] == [79.5, 139.5] and pts["p2"] == [159.5, 359.5]
    assert abs(pts["fore_level"] - 0.5) < 1e-6 and abs(pts["hind_level"] - 0.4) < 1e-6
    ang = G.progression_angle(pts["p1"], pts["p2"])
    assert abs(ang - math.degrees(math.atan2(79.5 - 159.5, 359.5 - 139.5))) < 1e-9
    # without the pressure map the zone centres of the whole halo would be used instead
    plain = G.progression_points(m)
    assert plain["p1"][0] == 119.5


def test_outlines_are_stored_for_drawing():
    m = np.zeros((H, W), bool)
    m[100:400, 60:121] = True
    pts = G.progression_points(m)
    o = G.outline_points(pts["fore_outline"])
    assert o[:, 0].min() == 60 and o[:, 0].max() == 120 and o[:, 1].min() == 100 and o[:, 1].max() == 219
    assert isinstance(pts["fore_outline"], str)                  # compact in the analysis JSON
    assert (G.outline_points(o.tolist()) == o).all()             # a plain list works too


def sheared_band(cx, cy, half_len, half_wid, tilt_deg):
    """Rows whose centres lie exactly on a line tilted tilt_deg from vertical (+ = top to the right)."""
    m = np.zeros((H, W), bool)
    t = math.tan(math.radians(tilt_deg))
    for r in range(cy - half_len, cy + half_len):
        c = cx + (cy - r) * t
        m[r, int(round(c - half_wid)):int(round(c + half_wid)) + 1] = True
    return m


def test_tilted_foot_sign_convention():
    for tilt in (-20, -8, 0, 8, 20):
        m = sheared_band(240, 240, 150, 40, tilt)
        pts = G.progression_points(m)
        ang = G.progression_angle(pts["p1"], pts["p2"])
        assert abs(ang - tilt) < 0.5, (tilt, ang)


def test_single_oval_zone_centres_follow_the_conjugate_diameter():
    """Property of zone centres (also of the old row mid-points): when the whole foot is ONE
    elongated oval, the centre of a horizontal slab lies on the conjugate diameter, so the angle
    is a little smaller than the long-axis tilt: tan(phi) = (a2-b2) sin cos / (a2 cos2 + b2 sin2).
    Real footprints have separate forefoot and heel contours, whose centres are their own."""
    a, b = 150.0, 45.0
    for tilt in (-20, 10, 20):
        m = ellipse_mask(240, 240, int(a), int(b), tilt)
        pts = G.progression_points(m)
        ang = G.progression_angle(pts["p1"], pts["p2"])
        th = math.radians(tilt)
        expected = math.degrees(math.atan((a * a - b * b) * math.sin(th) * math.cos(th) /
                                          (a * a * math.cos(th) ** 2 + b * b * math.sin(th) ** 2)))
        assert abs(ang - expected) < 0.6, (tilt, ang, expected)
        assert abs(ang) <= abs(tilt) + 0.3


def test_end_distance_two_rectangles():
    left = np.zeros((H, W), bool)
    right = np.zeros((H, W), bool)
    left[100:400, 100:151] = True                    # centre line x = 125, rows 100..399
    right[100:400, 200:251] = True                   # centre line x = 225
    lp, rp = G.progression_points(left), G.progression_points(right)
    d = G.inner_border_distances(left, right, lp, rp, CM, CM)
    # vertical lines: the ends are the first / last contact rows, 100 px apart horizontally
    assert abs(d["ends"]["left"]["front"][1] - 100.0) <= 0.5 and abs(d["ends"]["left"]["back"][1] - 399.0) <= 0.5
    assert abs(d["forefoot_cm"] - 100 * CM) < 0.1 * CM
    assert abs(d["hindfoot_cm"] - 100 * CM) < 0.1 * CM


def test_axis_end_follows_the_tilted_line_to_the_contact_edge():
    m = sheared_band(240, 240, 150, 40, 15)          # axis tilted 15 deg, rows 90..389
    pts = G.progression_points(m)
    front = G.axis_end(m, pts, True)
    back = G.axis_end(m, pts, False)
    # on the extended line: direction of (front - back) equals the foot axis
    ang = math.degrees(math.atan2(front[0] - back[0], -(front[1] - back[1])))
    assert abs(ang - 15) < 0.5
    # the end is the last contact pixel: one more step is outside the mask
    u = np.array([math.sin(math.radians(15)), -math.cos(math.radians(15))])
    beyond = np.array(front) + 2 * u
    assert not m[int(round(beyond[1])), int(round(beyond[0]))]
    assert m[int(round(front[1])), int(round(front[0]))]
    assert front[1] < pts["p1"][1] < pts["p2"][1] < back[1]


def test_axis_end_bridges_small_gap_but_not_large_one():
    m = np.zeros((H, W), bool)
    m[100:400, 60:121] = True
    m[100:110, :] = False                            # 10 px missing at the very top -> end at row 110
    pts = G.progression_points(m)
    assert abs(G.axis_end(m, pts, True)[1] - 110.0) <= 0.5
    m2 = np.zeros((H, W), bool)
    m2[100:400, 60:121] = True
    m2[120:122, :] = False                           # 2 px gap < GAP_PX is bridged
    pts2 = G.progression_points(m2)
    assert abs(G.axis_end(m2, pts2, True)[1] - 100.0) <= 0.5


def test_v_stance_forefoot_wider_than_hindfoot():
    left = ellipse_mask(170, 240, 140, 40, -15)      # toes out to the left
    right = ellipse_mask(310, 240, 140, 40, 15)      # toes out to the right
    lp, rp = G.progression_points(left), G.progression_points(right)
    assert G.progression_angle(lp["p1"], lp["p2"]) < -10
    assert G.progression_angle(rp["p1"], rp["p2"]) > 10
    d = G.inner_border_distances(left, right, lp, rp, CM, CM)
    assert d["forefoot_cm"] > d["hindfoot_cm"] > 0


def test_one_row_foot_has_no_angle():
    m = np.zeros((H, W), bool)
    m[200, 10:30] = True                             # zones of round(0.4 x 1) = 0 rows
    pts = G.progression_points(m)
    assert not pts["ok"] and pts["p1"] is None and pts["p2"] is None
    assert G.foot_dimensions(m, pts, CM, CM)[0] > 0  # falls back to the bounding box


def test_demo_mat_angles_match_the_simulated_feet():
    """Full chain on Demo Mat frames (render -> decode -> contours) against the known foot angles."""
    import demo_mat as D
    from core import pressure as P
    from core import render as RND
    errors = []
    for i in range(0, 260, 3):
        t = i * 0.05
        cycle = t / D.STEP_PERIOD_S
        n = int(math.floor(cycle))
        jit = np.random.default_rng(1000 + n).uniform(-1.0, 1.0, size=6)
        m = D.generate_matrix(t, "EYES_OPEN", mode="spot_marching")
        maps = P.compute_pressure_maps(None, 70.0, image=RND.render_heatmap(m, threshold=30))
        for side, mask, offset, base, j in (("left", P.foot_masks(maps)[0], 0.0, -D.TOE_OUT_DEG, jit[0]),
                                           ("right", P.foot_masks(maps)[1], 0.5, D.TOE_OUT_DEG, jit[3])):
            if D._swing_profile((cycle + offset) % 1.0) != (1.0, 1.0, 1.0):
                continue                             # only full stance, like the 85 % area rule
            pts = G.progression_points(mask, maps["relative"])
            errors.append(G.progression_angle(pts["p1"], pts["p2"]) - (base + 3.0 * j))
    errors = np.abs(np.asarray(errors))
    assert errors.size > 20
    assert errors.mean() < 1.6 and errors.max() < 2.5, (errors.mean(), errors.max())


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
