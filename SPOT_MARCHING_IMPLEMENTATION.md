# Spot Marching (v26, angle points v29)

## 1. Collection flow

1. **Start** with *Spot Marching* selected. One folder is created straight away:
   `<data>/<subject>/Spot_Marching_Analysis/<dd-mm-YYYY_HH-MM>/`.
   Nothing is written to `Static_Analysis/` or `Postural_Analysis/`.
2. **Static baseline.** The normal live preview appears. *Capture*, `S` or `Space` saves the
   raw 16 × 16 matrix (`snapshot_ADC_Static_*.csv`) into the session folder. The baseline image
   `baseline_Heatmap_Static.png` is drawn from that matrix with `core/render.py`, the
   **same renderer as every recorded frame**.
3. **3-second countdown**, then **15 s eyes open → 2 s transition → 15 s eyes closed**.
4. **When recording stops, the app immediately asks:** *"Continue with the Postural test?"*
   No processing has happened yet.
   - **Yes:** 3-second countdown, then the standard Postural test (10 s → 2 s → 10 s). It is
     saved in `<session>/Postural/`.
   - **No:** the app goes straight to step 5.
5. **Processing runs only after the last test:** Spot Marching frames, COP / MAX / COP 4Q,
   Static Info, CG → Spot Marching analysis → Postural frames, COP / MAX, CG.

**Stop button:**

- During the baseline or the marching recording, *Discard* deletes the whole session.
- During the Postural recording, *Discard* deletes only `Postural/`. The marching recording
  is still processed.
- *Save* always continues with what was recorded.

## 2. Folder layout

```
Spot_Marching_Analysis/<timestamp>/
    session_info_<tag>_<ts>.csv          name, weight, height + age, gender, shoe size
    snapshot_ADC_Static_*.csv / _Voltage_ / snapshot_Heatmap_Static_*.png   baseline capture
    baseline_Heatmap_Static.png          baseline drawn like a frame (480 x 480, OpenCV JET)
    baseline_COP.png  baseline_COP4Q.png  baseline_MAX.png
    continuous_EyesOpen_*.csv  continuous_EyesClosed_*.csv     raw matrices + time stamps
    recording_meta.json                  per-frame time stamps, fps, mode
    video_EyesOpen_*.mp4  video_EyesClosed_*.mp4               for the Videos tab only
    Frames_EyesOpen/  Frames_EyesClosed/                       lossless PNG, frame i = matrix i
    COP_*/  MAX_*/  COP4Q_*/  StaticInfo_Eyes*.json  Eyes_*_CG_variation_*  (as in Postural)
    spot_marching_analysis.json          areas, points, angles, distances, statistics
    Angle_Frames/Open|Closed/frame_NNNNN.jpg                   annotated valid frames
    Postural/                            the follow-up Postural test (same layout as always)
```

## 3. Definitions

| | |
|---|---|
| Foot area | `region_static_info(maps)["individual"][foot]["contact_area_cm2"]`. This is the same function the Mid-Frame Overview, the Static tab and the Area Plot use. |
| Foot mask | the valid pixels of that image half (`core.pressure.foot_masks`). It is the exact mask behind the area. |
| Valid foot (angle) | foot area ≥ `spot_valid_ratio` (Settings, default 85 %) × that foot's baseline area. Left and right are tested independently. |
| Zones (v29) | foot length = first to last contact row of that foot. Forefoot zone = toe-end 40 %, hindfoot zone = heel-end 40 %; the middle 20 % (midfoot) is not used. |
| Contours (v29) | in each zone, the contact pixels with pressure ≥ **half of that zone's peak**. Contours smaller than 15 % of the zone's largest one are ignored. With **two or more contours** in a zone the **first one from the bottom** (heel side) is used: the ball of the foot rather than the toes, the heel rather than a midfoot fragment. |
| Point 1 | centre (area centroid) of the forefoot contour. (v26–v28: mean x of the contact pixels in the row 10 % of the image height below the first contact row.) |
| Point 2 | centre of the hindfoot contour. |
| Angle | `atan2(dx, −dy)` on the heel→toe vector (Point 2 → Point 1). 0° = vertical, + = toe end toward image right, − = toward image left. |
| Distance between the feet | Computed only in frames where both feet are valid. Each foot's Point 2→Point 1 line is extended forwards from Point 1 and backwards from Point 2 until the contact area ends (gaps ≤ 3 px are bridged). Forefoot distance = straight distance (cm) between the left and right **front** ends; hindfoot distance = between the left and right **back** ends. |
| Stance / swing | stance = foot area ≥ 10 % of its baseline area. % of recorded time; *Time* = mean duration of one complete phase. |
| Calibration | 28 cm / image width and height (`core.pressure.MAT_*_CM`). It is the same everywhere. |

The spec wrote `dx = p2x − p1x, dy = p2y − p1y, atan2(dx, −dy)`. Image rows grow downward
and Point 2 is below Point 1, so that literal vector gives about ±180° for a vertical foot.
Using the Point 2 → Point 1 vector is the only change, and it gives the stated 0° = vertical.

## 4. Data Retrieval

```
[ Spot Marching ] [ Postural ]
  Spot Marching: [ Static ] [ Angle Data ] [ Area Plot ] [ Mid-Frame Overview ]
  Postural:      CG Variation, CG Along Frames, Videos, Mid-Frame Overview, Static Info, Pressure
```

- **Static.** Baseline heatmap, COP, COP 4Q or MAX (hover read-out). Left and right tables
  show area, force, share of body weight, average and maximum pressure, length, width,
  baseline angle, and the area threshold in cm². The Both table adds total area and the
  baseline inner-border distances.
- **Angle Data.** Pick Eyes Open or Eyes Closed, then Angle or Inner-border distance.
  - The slider holds the actual valid frame numbers, gaps included.
  - The overlay shows the forefoot and hindfoot contours, the zone limits, Point 1, Point 2,
    the axis, the vertical reference and the angle. In distance mode it shows the extended
    foot lines and the front / back end distances.
  - Each foot gets its own status line, e.g. *"Right Angle: Not calculated — area 72 % < 85 %"*.
  - Statistics cover Left and Right separately: Avg, Max, Min, SD and n, as all frames,
    Eyes Open and Eyes Closed.
  - If the threshold in Settings has changed, a *Re-analyse* button appears.
- **Area Plot.** Eyes Open and Eyes Closed plots stacked vertically: left and right foot
  area in cm² against time or frame. Dashed lines mark the baseline areas, dotted lines the
  thresholds. Hover shows area and % of baseline.
- **Mid-Frame Overview.** The same tab as in Postural, reading the marching frames. It now
  also lists the left and right foot areas.

## 5. Report ("Standing and Balance Analysis Report", `standing_balance_report.py`)

| Section | Content |
|---|---|
| 1 | Demographics (age, gender and shoe size can be filled in the Print dialog). |
| 2.A | COP image of the static baseline. |
| 2.B | 4-quadrant table, the static baseline plus eyes open / closed of the Postural test, followed by the parameter table (sway distance and velocity, weight distribution, maximum deviations). |
| 2.C | Foot metrics from the baseline. |
| 3.A | CG locus and A-P / M-L figure. |
| 3.B | Eyes open vs eyes closed A-P and M-L plots, as in CG Along Frames. |
| 3.C | Sway metrics tables. |
| 4.A | Foot progression angle table. |
| 4.B | Inner-border distance table. |
| 4.C | Stance and swing table. |
| — | Summary of machine auto conclusions, then the Remarks box. |

## 6. Known limits (not changed)

- **Blur halo in the contact mask.** Contact = jet level ≥ 10 of 255, about 4 % of the
  frame's peak, on a smoothed, up-sampled image. The mask therefore includes a blur halo
  around each foot. When the feet are close, the two halos meet at the image midline and the
  inner-border distance reads ~0. Those frames are flagged "touching".
- **Angle bias (v29: much smaller).** The v26–v28 row mid-points followed the conjugate
  diameter of the footprint and read ~4° too small on the Demo Mat. The contour centres read
  ~1° too small there (`CHANGES_v29.md`). A footprint that stays ONE oval at half of the zone
  peak still shows the conjugate-diameter effect; see `tests/test_spot_geometry.py`.
- **ADC threshold (v29).** Raw values below Settings → ADC threshold (default 30) are set to 0
  before the frames and the baseline are drawn; the halo of the remaining cells is still part
  of the contact area (see the blur halo note above).
- **28 cm vs 300 mm scale.** CG deviations still use the 300 mm scale of `cop_pipeline_2.py`.
  Areas and distances use 28 cm.
