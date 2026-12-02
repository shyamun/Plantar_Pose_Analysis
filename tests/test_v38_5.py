"""v38.5 / v38.6 report: contact area from one frame (per-pixel ADC after the gaussian, v38.6) (Settings -> Report threshold), built-in insole chart, contact / insole,
background removal of every picture at an ADC threshold."""
import json
import os

import numpy as np
import pytest

import v38_demo_sessions as D
from core import pressure as P
from core import processing as PR
from core import render as RND
from core import sessions as S


def test_insole_chart_and_shoe_sizes(tmp_path, monkeypatch):
    import standing_balance_report as R
    uk8 = R.insole_area("UK 8")
    assert uk8 == pytest.approx(202.2, abs=0.2) and R.insole_area("8") == uk8 and R.insole_area("uk8") == uk8
    assert R.insole_area("EU 42") == uk8 and R.insole_area("42") == uk8 and R.insole_area("US 9") == uk8
    assert R.insole_area("UK 6") < uk8 < R.insole_area("UK 10") and R.insole_area("UK 7.5") is not None
    assert R.insole_area("") is None and R.insole_area("large") is None and R.insole_area("UK 40") is None
    chart = tmp_path / "report_template"
    chart.mkdir()
    (chart / "insole_size_chart.json").write_text(json.dumps({"sizes": {"UK 8": 190.0}}))
    monkeypatch.setattr(R, "_assets_dir", lambda: str(tmp_path))
    assert R.insole_area("uk  8") == 190.0 and R.insole_area("UK 9") == R.DEFAULT_INSOLE_CM2["UK 9"]


def test_contact_area_counts_pixels_after_the_gaussian(tmp_path):
    """v38.9: the NORMAL contact area of the frame, trimmed by the per-pixel ADC (after the gaussian) >= the Area
    threshold: 1 ADC = the normal area (never every coloured pixel), higher values shrink it."""
    import standing_balance_report as R
    session = str(tmp_path)                             # a session recorded with a 50 ADC threshold
    (tmp_path / "recording_meta.json").write_text(json.dumps({"adc_threshold": 50}))
    m = np.full((16, 16), 6.0)  # idle sensors: a few ADC everywhere
    m[2:12, 2:6] = 300          # left foot
    m[3:9, 10:13] = 40          # right: below the recording threshold of 50 -> not active (not drawn)
    c = R.contact_areas(m, 100, session)
    size = RND.RECORDING_SIZE
    adc = R.displayed_adc(m, (size, size), session)
    normal = R.normal_contact_mask(m, size, session)
    px = (28.0 / size) ** 2
    assert c["left"] == pytest.approx(float((normal & (adc >= 100))[:, :240].sum()) * px)
    a1, a75 = R.contact_areas(m, 1, session), R.contact_areas(m, 75, session)
    assert a1["left"] > a75["left"] > c["left"] > 0                     # the threshold changes the area
    assert a1["right"] == 0.0 and a1["both"] < 0.5 * 28.0 * 28.0        # idle noise / inactive foot: never counted
    assert a1["left"] == pytest.approx(float(normal[:, :240].sum()) * px)              # 1 ADC = the normal area
    assert a1["left"] < float((adc[:, :240] >= 1).sum()) * px                          # ... not every coloured pixel
    assert c["feet"]["left"]["foot_type"] in ("Flat foot", "Mid arch", "High arch")       # foot type on this footprint
    cell = (28.0 / 16) ** 2
    assert 0.6 * 40 * cell < c["left"] < 1.2 * 40 * cell                # close to the 40 sensors ...
    assert abs(c["left"] / cell - round(c["left"] / cell)) > 1e-6       # ... but continuous, not whole sensors
    assert R.contact_areas(None) is None


def test_background_removal_at_an_adc_threshold_keeps_annotations():
    import cv2
    import standing_balance_report as R
    m = np.zeros((16, 16))
    m[4:12, 3:7] = 300
    m[5:11, 9:13] = 60                                   # a foot below the threshold: background
    img = RND.render_heatmap(m, threshold=0)
    cv2.circle(img, (440, 40), 11, (0, 0, 0), -1)       # a marker outside the contact, drawn like the CG point:
    cv2.circle(img, (440, 40), 8, (0, 0, 255), -1)      # black ring, coloured fill (on the colour scale!), white dot
    cv2.circle(img, (440, 40), 2, (255, 255, 255), -1)
    R.set_background_removal(True, 100)
    try:
        out = R.clean_heatmap(img, m)
    finally:
        R.set_background_removal(False, 100)
    keep = R.displayed_adc(m, img.shape[:2]) >= 100                 # per pixel, after the gaussian (v38.6)
    assert np.array_equal(out[keep], img[keep])                       # the contact is unchanged
    assert (out[350:420, 300:420] == 255).all()                         # the low foot became background
    assert tuple(out[40, 445]) == (0, 0, 255) and tuple(out[40, 451]) == (0, 0, 0)   # the whole marker is kept


def test_reports_use_one_raw_frame_and_clean_every_picture(tmp_path, monkeypatch):
    import standing_balance_report as R
    RND.set_adc_threshold(50)
    sessions = D.build(str(tmp_path), mode="v38", seconds=3.0)
    for kind, path in sessions.items():
        PR.process_session(path, kind)
        S.update_session_info(path, shoe_size="UK 8")          # (the demo Static / Postural sessions have none)
    post = sessions["postural"]
    _t, mats = PR.read_continuous_recording(S.find_continuous_csv(post, "open"))
    frame = P.read_image(os.path.join(post, "Frames_EyesOpen", "frame_00010.png"))
    assert np.array_equal(frame, RND.render_for_saving(mats[10], threshold=RND.session_adc_threshold(post)))
    seen, cleaned = {"one": [], "two": []}, []
    block, two, clean = R._foot_metrics_block, R._foot_metrics_two_eyes, R.clean_heatmap
    monkeypatch.setattr(R, "_foot_metrics_block", lambda *a, **k: (seen["one"].append((a, k)), block(*a, **k))[1])
    monkeypatch.setattr(R, "_foot_metrics_two_eyes", lambda *a, **k: (seen["two"].append((a, k)), two(*a, **k))[1])
    monkeypatch.setattr(R, "clean_heatmap", lambda img, matrix=None: (cleaned.append(matrix is not None),
                                                                        clean(img, matrix))[1])
    for kind, path in sessions.items():
        R.build_pdf(str(tmp_path / f"{kind}.pdf"), {"path": path, "kind": kind, "subject": "Demo", "weight_kg": 62.0},
                    {}, "kPa")
    (st_args, st_kw), = [c for c in seen["one"] if c[0][4] == "Static snapshot."]
    (sp_args, sp_kw), = [c for c in seen["one"] if c[0][4] == "Static baseline."]
    assert st_kw["contact"] == R.contact_areas(R._static_matrix(sessions["static"]), 100, sessions["static"])
    sub = S.spot_postural_path(sessions["spot_marching"])
    _t, sub_open = PR.read_continuous_recording(S.find_continuous_csv(sub, "open"))
    assert sp_kw["contact"] == R.contact_areas(sub_open[len(sub_open) // 2], 100, sub)
    assert "Postural test" in sp_kw["contact_from"] and st_args[2] == R.insole_area("UK 8")
    two_kw = seen["two"][0][1]
    assert two_kw["contact"]["open"] == R.contact_areas(mats[len(mats) // 2], 100, post) and two_kw["ins"] == st_args[2]
    for c in (st_kw["contact"], sp_kw["contact"], two_kw["contact"]["open"]):
        assert 20.0 < 100.0 * c["left"] / st_args[2] < 100.0                 # a plausible share of the insole
    assert cleaned and all(cleaned)                                           # every picture had its raw frame
    # v38.7: the Print dialog's Area threshold decides the area; the picture background threshold does not
    def static_contact(**options):
        seen["one"].clear()
        R.build_pdf(str(tmp_path / "s.pdf"), {"path": sessions["static"], "kind": "static", "subject": "Demo",
                                              "weight_kg": 62.0}, options, "kPa")
        return next(k["contact"] for a, k in seen["one"] if a[4] == "Static snapshot.")
    c100 = static_contact(contact_threshold=100, background_threshold=100)
    assert static_contact(contact_threshold=100, background_threshold=1) == c100       # background: no effect
    c75, c1 = static_contact(contact_threshold=75), static_contact(contact_threshold=1)
    assert c1["both"] > c75["both"] > c100["both"] and c1["threshold"] == 1.0
    assert c1["both"] < 0.6 * 28.0 * 28.0                                # 1 ADC: the normal area, not the mat
    st_m = R._static_matrix(sessions["static"])
    normal = R.normal_contact_mask(st_m, RND.RECORDING_SIZE, sessions["static"])
    assert c1["both"] == pytest.approx(float(normal.sum()) * (28.0 / RND.RECORDING_SIZE) ** 2)
    # v38.8: the Foot type row is measured on the Contact-area footprint of that threshold
    for c in (c1, c100):
        assert all(c["feet"][f]["foot_type"] in ("Flat foot", "Mid arch", "High arch") for f in ("left", "right"))
    assert c1["feet"]["left"]["arch_index"] >= c100["feet"]["left"]["arch_index"]   # a wider footprint fills the arch
