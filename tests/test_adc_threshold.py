"""ADC threshold (v29), threshold background removal and the pointer -> sensor cell mapping (v30).

    python -m pytest tests            (or:  python tests/test_adc_threshold.py)
"""
import csv
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("MPLBACKEND", "Agg")

from core import pressure as P  # noqa: E402
from core import render as RND  # noqa: E402
from core import sessions as S  # noqa: E402

CELL_CM2 = (P.MAT_WIDTH_CM / 16) * (P.MAT_HEIGHT_CM / 16)


def _matplotlib_snapshot(matrix, threshold, path):
    """Drawn exactly like static_module.capture() draws the static snapshot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shown = RND.smoothed_matrix(matrix, threshold)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(shown, cmap=plt.cm.jet, origin="lower", vmin=0, vmax=RND.display_vmax(shown), interpolation="bicubic")
    ax.axis("off")
    fig.savefig(path, bbox_inches="tight", pad_inches=0, dpi=100)
    plt.close(fig)
    return P.read_image(path)


def test_threshold_sets_low_raw_values_to_zero_first():
    m = np.zeros((16, 16))
    m[5, 5], m[5, 6], m[9, 9] = 200, 29, 30
    out = RND.apply_adc_threshold(m, 30)
    assert out[5, 5] == 200 and out[5, 6] == 0 and out[9, 9] == 30
    assert np.array_equal(RND.apply_adc_threshold(m, 0), m)          # 0 = off


def test_cell_at_matches_both_renderers():
    """The brightest pixel of a one-hot matrix maps back to that cell (row 0 is drawn at the bottom)."""
    tmp = tempfile.mkdtemp()
    for r, c in ((0, 0), (2, 13), (11, 4), (15, 15)):
        m = np.zeros((16, 16))
        m[r, c] = 500
        img = RND.render_heatmap(m, threshold=0)
        lev = P.jet_levels(img, "opencv")
        y, x = np.unravel_index(np.argmax(lev), lev.shape)
        assert RND.cell_at((x + 0.5) / lev.shape[1], (y + 0.5) / lev.shape[0]) == (r, c)
        snap = _matplotlib_snapshot(m, 0, os.path.join(tmp, "s.png"))
        lev = P.jet_levels(snap, "matplotlib")
        y, x = np.unravel_index(np.argmax(lev), lev.shape)
        assert RND.cell_at((x + 0.5) / lev.shape[1], (y + 0.5) / lev.shape[0]) == (r, c)
    assert RND.cell_at(0.0, 0.0) == (15, 0) and RND.cell_at(1.0, 1.0) == (0, 15)       # edges clamp


def test_cell_mask_area_and_edges():
    m = np.zeros((16, 16))
    m[3:9, 4:7] = 100                                    # 6 x 3 = 18 cells
    m[12, 12] = 100                                      # a single cell
    mask = RND.threshold_cell_mask(m, 30, (480, 480))
    px_per_cell = (480 / 16) ** 2
    assert abs(mask.sum() / px_per_cell - 19) < 0.5     # ~19 cells (corners slightly rounded)
    # a straight edge lies on the cell border: columns 4..6 -> x 120..209, rows 3..8 -> y (from top) 210..389
    assert mask[300, 121] and not mask[300, 118] and mask[300, 208] and not mask[300, 211]
    assert mask[211, 160] and not mask[208, 160] and mask[388, 160] and not mask[391, 160]


def test_removed_background_area_is_the_cells_at_or_above_the_threshold():
    """Static snapshot: after the threshold background removal the decoded contact area ~= cells x 3.06 cm2."""
    import demo_mat as D
    tmp = tempfile.mkdtemp()
    for m in (D.generate_matrix(0.0, "STATIC", mode="static"), D.generate_matrix(1.1, "EYES_OPEN", mode="postural")):
        snap = _matplotlib_snapshot(m, 30, os.path.join(tmp, "s.png"))
        before = P.stats_from_pressure_maps(P.compute_pressure_maps(None, 70.0, "matplotlib", image=snap))
        cut = RND.remove_below_threshold(snap, m, 30)
        after = P.stats_from_pressure_maps(P.compute_pressure_maps(None, 70.0, "matplotlib", image=cut))
        cells = int((m >= 30).sum()) * CELL_CM2
        assert abs(after["contact_area_cm2"] - cells) / cells < 0.015, (after["contact_area_cm2"], cells)
        assert after["contact_area_cm2"] < before["contact_area_cm2"]              # the halo is gone
        assert after["average_pressure(kpa)"] > before["average_pressure(kpa)"]   # same weight, smaller area
    assert np.array_equal(RND.remove_below_threshold(snap, m, 0), snap)            # 0 = off


def test_white_is_no_contact_for_the_cop_pipeline_too():
    import cv2
    white = np.full((1, 1, 3), 255, np.uint8)
    hsv = cv2.cvtColor(white, cv2.COLOR_BGR2HSV)[0, 0]
    assert not (hsv[1] >= P.HSV_MIN_SATURATION and hsv[2] >= P.HSV_MIN_VALUE)
    assert P.jet_levels(white, "matplotlib")[0, 0] == 0


def test_continuous_csv_matrices_in_recording_order():
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "continuous_EyesOpen_X_70kg_01-01-2026_10-00.csv")
    mats = [np.arange(256).reshape(16, 16) + 1000 * k for k in range(3)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Timestamp", "Elapsed_Sec", "Row_Index"] + [f"Col_{c}" for c in range(16)])
        for k, m in enumerate(mats):
            for r in range(16):
                w.writerow(["2026-01-01 10:00:00.000", f"{0.1 * k:.6f}", r] + [float(v) for v in m[r]])
            if k == 1:                                   # a broken block (rows 0..4 only) is skipped
                for r in range(5):
                    w.writerow(["2026-01-01 10:00:00.000", "0.15", r] + [0.0] * 16)
    assert S.find_continuous_csv(tmp, "open") == path and S.find_continuous_csv(tmp, "closed") is None
    got = S.read_continuous_matrices(path)
    assert len(got) == 3 and all(np.array_equal(g, m) for g, m in zip(got, mats))


def test_session_threshold_from_meta_or_session_info():
    import json
    tmp = tempfile.mkdtemp()
    assert RND.session_adc_threshold(tmp) == 0                                       # recorded before v29
    S.write_session_info(os.path.join(tmp, "session_info_X.csv"), "X", 70, 170, "ts", adc_threshold=25)
    assert RND.session_adc_threshold(tmp) == 25
    with open(os.path.join(tmp, "recording_meta.json"), "w") as f:
        json.dump({"adc_threshold": 40}, f)
    assert RND.session_adc_threshold(tmp) == 40                                      # the recording wins


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok ", name)
