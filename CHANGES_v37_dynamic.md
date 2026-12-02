# v37 — Dynamic: demo walker lists, static stance first, new Data Retrieval tabs

Built on v36 (your upload). Everything that is not Dynamic is unchanged.

## 1. Data collection (Dynamic)

**Test flow (Demo Mat and real mat):** static stance → **Capture** (button, `S` or `Space`) → countdown → walk.
The subject first stands still on both feet; that frame is the static stance (like the Spot Marching baseline).
On the real mat the live frames are shown during the static stage, but only the frames after the countdown are
recorded as the walk. Stop during the static stage or the countdown discards the test quietly.

**Demo Mat walker:** every Dynamic test picks one value of each list at random
(Settings → Dynamic → *Demo Mat walker*, comma-separated, editable):

| List | Default values |
|---|---|
| Foot angle, each foot (+ toe-out) | −15, −10, −5, 0, 5, 10, 15 ° |
| Foot index (arch) | Flat foot, Mid arch, High arch (switches) |
| Stride: left → left and right → right | 50, 55, 60, 65 cm (picked separately for each foot) |
| Step width: left ↔ right across | 6, 8, 10, 12, 14 cm |
| Walking speed | 0.4, 0.5, 0.6, 0.7 m/s |
| Foot length | 23, 24, 25, 26 cm |

- Always **4 footprints**; the leading foot is random.
- Feet are placed by their **heel point**, so the analysis measures exactly the picked values (see Verification).
- If a pick does not fit on the mat, a step would go backwards, or two footprints would come closer than 3 cm, the
  whole set is **drawn again** (the number of re-draws is saved in the session). Consequence: short strides with
  narrow widths and long feet are picked less often than 1/n — over 300 tests 6 cm was picked in 10 % of the tests
  instead of 20 %, 14 cm in 30 %; 39 % of the tests needed at least one re-draw. (Touching footprints of opposite feet
  are hard to separate; the analysis can split them, but the demo avoids them.)
- The static stance of the demo uses the same picks (angles, arch, foot length), stance width = step width + 6 cm.

**Saved in addition to v36:** `raw/static_stance_adc.csv` (the static matrix), `analysis/dynamic_static.json`,
`analysis/dynamic_frames.json` (every frame), `analysis/static_heatmap|cop|cop4q|max|angle.png`; in
`dynamic_session.json` the static stance, the calibration and the demo picks.

## 2. Analysis changes — please check these

1. **Heel point instead of the distal point.** Your "30 %" point is now the **heel end**: area centroid of the
   heel-end 30 % of the footprint along the foot's own axis. v35/v36 used the **toe end** ("distal 30 %").
   Every distance (step length, stride, step width, mid-axis) is measured between heel points. The distal point is
   still stored.
2. **Walking direction = the mat's long axis** (vertical). The mid-axis is the vertical line through the mean x of
   the midpoints of successive left/right heel points (v35/v36 fitted a tilted line).
3. **Foot axis / foot angle:** the Spot Marching method (forefoot/hindfoot contours at half of the zone's peak,
   Point 1/Point 2 = their centres) on the whole footprint; principal axis only as a fallback. 0° = along the mat,
   + = toe-out for both feet.
4. **Arch index:** Cavanagh & Rodgers — footprint without the distal 20 % (toes), in thirds; middle third / total.
   ≥ 0.26 flat, 0.21–0.26 mid, ≤ 0.21 high arch.
5. **Touching footprints** are split at the landing of the second foot; heel and forefoot of one high-arched
   foot (two regions) are merged.
6. **Pressure calibration from the static stance:** N per ADC count = body weight × g / ADC sum of the contact
   cells. The whole walk uses this factor (a frame with only part of the weight on the mat is not scaled up).
   Without a static stance (older sessions): mean ADC sum of the single-support frames = body weight.
   Velostat is not linear → a body-weight scaling, not a calibrated pressure.
7. **Angle in each frame** (new): only while the foot is flat — area ≥ **95 %** of that footprint's largest — measured
   on that frame's own pressure with the Spot Marching contours, in the forefoot/hindfoot zones of the whole
   footprint. Not 85 % as in Spot Marching: a walking foot is flat for only a few frames; at 85–93 % it is landing
   or pushing off and the contours follow the rolling load (heel → lateral midfoot → ball → big toe) instead of the
   foot. On the demo mat that moved the frame angle by up to 14°; at ≥ 95 % by at most 3°.
8. **Walking speed** = progression of the heel points along the walking direction from the first to the last
   footprint / time between their contacts (v35/v36: straight distance between distal points).

## 3. Data Retrieval → Dynamic (7 tabs)

| Tab | Content |
|---|---|
| **Static** | static stance: Heatmap / COP / COP 4Q / MAX / Angle; each foot: area, force, share of body weight, average/maximum pressure, angle, arch index, length/width, COP, heel point, quadrant shares; both feet; hover = pressure + ADC |
| **Angle & Foot Distance** | slider over the actual frame numbers. *Angle*: frames where a foot is flat, the frame's contours / Point 1 / Point 2 / axis / vertical reference, angle of this frame and of the footprint, statistics. *Foot distance*: double-support frames, heel point to heel point (across = step width, along = step length) with both footprints' outlines |
| **Video** | the v36 player (overlay "Heel points (30 %)") |
| **Area (L / R)** | left and right contact area in one plot (static stance dashed, flat frames dotted, footprint tags) |
| **Pressure (L / R)** | average pressure / maximum pressure / force, left and right in one plot (body weight line for force) |
| **Mid-Frame Overview** | any frame: Frame / COP / COP 4Q / MAX + Static Info (per foot: area, force, % BW, pressures, COP, angle; whole body; distance) — Feet or Whole mat; hover = pressure + ADC |
| **Info** | gait parameters measured vs **demo picked**; walkway diagram (footprints, heel points, axes, mid-axis, across distances, strides) with a step selector; the selected step; every footprint; recording details |

**Why Info has no frame slider:** speed, step width, foot angle and stride belong to steps (footprints), not to
frames — a frame slider would show the same value for the ~10 frames of one footprint and nothing between
footprints. Info selects steps instead; the frame slider is in Angle & Foot Distance and Mid-Frame Overview, where
the values change from frame to frame.

Pictures follow Settings: pressure unit (kPa / g/cm²), Remove background (global or Dynamic), Dynamic point colour
(Point 1 / Point 2).

**Older sessions (v35–v36)** open too: the walk is analysed again in memory with the v37 method (nothing is
written to the folder); they have no static stance, so the Static tab says so and the calibration comes from the
single-support frames.

## 4. Verification

- 60 demo walks (all random picks): foot angle error ±0.43° max, stride ±0.12 cm, step width ±0.26 cm, heel point
  ±0.3 cm, speed +0.5 ± 0.5 cm/s; 0 walks with a missed footprint. Arch class correct for 180/180 footprints
  (flat ≈ 0.32, mid ≈ 0.24, high ≈ 0.18).
- Static stance, 40 seeds: angle −0.2 … +0.8°, arch class 100 %, force = body weight, L/R share ≈ 50 %.
- Angle in each frame (foot flat), 30 walks: mean +0.14°, SD 0.54°, max 2.9°; every footprint has ≥ 1 flat frame.
- `pytest`: 69 passed (13 new in `tests/test_dynamic_v37.py`).
- Headless GUI: Dynamic collection 2 runs (static → capture → countdown → walk → save, values match the picks) and
  Data Retrieval (every tab, hover, unit change, background setting, a v36 session) — all checks pass.

## 5. Not changed / limits

- The Dynamic PDF report is still not defined (Print shows a note, as in v36).
- Demo walking forces peak at ≈ 1.3–1.4 × body weight (synthetic load curve, not a measured GRF).
- `core/render.remove_below_threshold` exists in v36 but is not used when saving; the earlier "white below the ADC
  threshold, colours kept above it, applied while saving" rule is therefore not active. Not changed here.
