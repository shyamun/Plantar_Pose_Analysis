"""v36: angle sign for the left foot, displayed-pixel ADC, report frame picking."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import spot_geometry as G  # noqa: E402
from core import render as RND  # noqa: E402
import standing_balance_report as SBR  # noqa: E402


def test_left_foot_angle_is_mirrored():
    p1, p2 = [110.0, 100.0], [100.0, 300.0]   # toe end tilted to the image right
    a_r = G.progression_angle(p1, p2, "right")
    a_l = G.progression_angle(p1, p2, "left")
    assert a_r > 0 and abs(a_l + a_r) < 1e-9
    assert abs(G.progression_angle(p1, p2) - a_r) < 1e-9


def test_displayed_adc_map_is_image_sized_and_flipped():
    m = np.zeros((16, 16), np.float32)
    m[0, 8] = 200.0                              # top row of the mat
    big = RND.displayed_adc_map(m, 480, 0)
    assert big.shape == (480, 480)
    # image is flipped vertically: row 0 of the matrix ends up at the bottom half
    assert big[240:].max() > big[:240].max()


def _spot(areas_by_frame):
    frames = []
    for i, (al, ar, ang_l, ang_r) in enumerate(areas_by_frame):
        frames.append({"frame": i, "image": f"{i}.png",
                       "left": {"stance": True, "area_cm2": al, "angle": ang_l},
                       "right": {"stance": True, "area_cm2": ar, "angle": ang_r},
                       "distance": {"forefoot_cm": 10.0, "hindfoot_cm": 10.0}})
    return {"eyes": {"open": {"frames": frames}, "closed": {"frames": []}},
            "summary": {"angle": {"left": {"all": {"mean": 5.0}}, "right": {"all": {"mean": -3.0}}},
                        "distance": {"forefoot": {"all": {"mean": 10.0}}, "hindfoot": {"all": {"mean": 10.0}}}}}


def test_distance_frame_has_angles_nearest_the_means():
    spot = _spot([(100, 100, 20.0, 10.0), (100, 100, 5.5, -3.2), (100, 100, -9.0, 4.0)])
    eye, rec = SBR.pick_distance_frame(spot)
    assert rec["frame"] == 1


def test_angle_frame_area_near_mean_of_stance_maxima():
    def rec(i, a):
        d = {"stance": True, "valid": True, "angle": 1.0, "points": {"p1": 1}, "area_cm2": a}
        return {"frame": i, "image": "x", "left": d, "right": dict(d, stance=False)}
    spot = {"eyes": {"open": {"frames": [rec(0, 50), rec(1, 100), rec(2, 80)]}, "closed": {"frames": []}}}
    # one stance run, max = 100 -> frame with area 100
    assert SBR.pick_angle_frame(spot, "left")[1]["frame"] == 1
