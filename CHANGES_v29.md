# v29 – changes on top of v28

## 1. Foot progression angle: centres of the forefoot and hindfoot contours

**Before (v26–v28):** Point 1 / Point 2 were the mean x of the contact pixels in one row,
10 % of the image height below the foot's first row and above its last row. One row of
contact pixels includes the blur halo and whatever else crosses that row (toes, the lateral
midfoot band), so the line often missed the middle of the heel and of the ball of the foot.

**Now (`core/spot_geometry.py`):**

1. Foot length = first to last contact row of that foot. **Forefoot zone** = the toe-end
   40 % of it, **hindfoot zone** = the heel-end 40 %. The middle 20 % (midfoot) is not used.
2. In each zone the contour is drawn at **half of that zone's own peak pressure**, so the
   blur halo and the low-pressure midfoot band are not part of it. Specks smaller than 15 %
   of the zone's largest contour are ignored.
3. **Two contours in a zone** (e.g. toes and ball of the foot): the **first one from the
   bottom** of the picture (heel side) is used – the ball rather than the toes, the heel
   rather than a midfoot fragment.
4. Point 1 = centre (area centroid) of the forefoot contour, Point 2 = centre of the hindfoot
   contour. The angle formula and sign are unchanged: `atan2(dx, −dy)` on Point 2 → Point 1,
   0° = vertical, + = toe end toward the image right.

The distance between the feet uses this new line (extended front and back to where the
contact ends, as in v27), and so do foot length / width.

The overlays (Angle Data tab, `Angle_Frames/`, report frames) now show the two contours,
the zone limits (dashed), Point 1 / Point 2 and the axis.

**Check against known angles (Demo Mat, every full-stance frame, ADC threshold 30):**

| Method | Mean error | SD | Largest error |
|---|---|---|---|
| v28 row mid-points | 3.7–4.0° (angle too small) | 0.9° | 6.2° |
| v29 contour centres | 1.1–1.2° | 0.2° | 1.8° |

On the frame in your screenshot (decoded from the screenshot, so approximate) the left foot
changes from −0.2° to about −8.5°: the line now runs from the middle of the heel to the
middle of the ball of the foot; the toe blob above the ball is the second contour in the
forefoot zone and is not used.

Spot Marching sessions analysed by v28 are re-analysed automatically the first time they
are opened (`ANALYSIS_VERSION` 5).

## 2. Settings → Pressure mat → ADC threshold (default 30)

Raw sensor values below the threshold are set to 0 **right after collection, before the
heatmap is drawn** (`core/render.py`, step 0 of `smoothed_matrix`). Every number in the app
is calculated from those images, so contact area, force, average / maximum pressure, COP,
CG, Static Info, the Spot Marching areas, angles and distances all use only cells at or
above the threshold.

- Applies to: Static snapshots, Postural and Spot Marching frames and videos, the Spot
  Marching baseline, and the live view (so the preview shows what will be saved).
- 0 = off, which gives exactly the v28 images (checked: all frames, snapshots, COP / MAX /
  CG files and Static Info files identical to v28).
- A test reads the value once when it starts and keeps it for the whole session (a Spot
  Marching session uses one value for baseline, marching and Postural).
- It is saved with the session: `ADC_Threshold` column of `session_info_*.csv` and
  `adc_threshold` in `recording_meta.json` / `spot_marching_analysis.json`. Sessions recorded
  earlier keep the images they were recorded with (no threshold); if an old Spot Marching
  baseline has to be redrawn, it is drawn without a threshold so it still matches its frames.
- The raw files `snapshot_ADC_*.csv`, `snapshot_Voltage_*.csv` and `continuous_*.csv` keep
  the values exactly as received.

Effect on the Demo Mat sessions (threshold 0 → 30): static contact area 451 → 427 cm²,
Postural mean area 352 → 328 cm², Spot Marching baseline areas −6 %; average / maximum
pressure rise slightly because the same body weight is spread over a smaller area.

## Worth knowing (not changed)

- **The area is still larger than "cells ≥ threshold × 3.06 cm²".** The image is smoothed
  (Gaussian, σ 0.6 cell) and up-sampled before contact is decided (level ≥ 10 of 255, about
  4 % of the frame's peak), so every remaining cell spreads into a halo about one cell
  wide. Demo static frame at threshold 30: 80 cells ≥ 30 = 245 cm², image contact area
  333 cm². Counting cells instead would be a different area definition for every test.
- With the threshold on, the old noise floor (minimum + 12) and the minimum subtraction have
  nothing left to remove (the minimum is 0 after the threshold), so kept cells keep their raw
  value instead of value − minimum. Threshold 0 restores the v28 behaviour exactly.
- A single elongated oval (no separate heel and forefoot contours) still gives an angle a
  little smaller than its long-axis tilt; real footprints almost always split into separate
  heel and forefoot contours at half of the zone peak.
