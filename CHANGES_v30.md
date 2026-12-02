# v30 – changes on top of v29

## 1. Static snapshot: background removed with the ADC threshold, then everything is calculated

When a static snapshot is captured (`static_module.capture`), right after the heatmap PNG is
saved and **before any analysis reads it**:

- every pixel outside the sensor cells whose **raw** ADC value is ≥ the threshold is painted
  white (`core/render.py`, `remove_below_threshold`);
- the cell outline is smoothed (cubic interpolation of the 0/1 cell map, cut at 0.5), so a
  straight edge lies exactly on the cell border and only the corners are rounded;
- white is "no contact" for every decoder in the app (exact jet decoder and the HSV rule of the
  COP / MAX / CG pipelines), so contact area, force, average / maximum pressure, COP, CG, the
  `pressure_results_Static.xlsx` values, Data Retrieval and the Static report all cover only
  those cells.

Result (Demo Mat static frame, threshold 30): contact area **244.5 cm²** = 80 cells ≥ 30 ×
3.06 cm² (245.0 cm²); before (v29) 386.9 cm², because the smoothing halo around the cells
counted as contact. Average / maximum pressure rise accordingly (same body weight, smaller area).

- Threshold 0 (off): the snapshot is exactly as in v28 (checked byte for byte).
- The Spot Marching baseline **picture** is cut the same way, but the baseline used for the
  "area ≥ 85 % of baseline" rule (`baseline_Heatmap_Static.png`) is still drawn like the
  marching frames, so that comparison stays like-for-like.
- Postural / Spot Marching frames are not cut: their contact area still includes the smoothing
  halo around the cells (see v29).

## 2. ADC value in every hover read-out (Data Retrieval)

Hovering any heatmap now also shows the **raw ADC value of the sensor cell under the pointer**
and its row / column (CSV indices; row 0 is the bottom row of the picture):

| Where | Matrix |
|---|---|
| Static view (heatmap, MAX, COP + CG) | `snapshot_ADC_Static_*.csv` |
| Spot Marching → Static (baseline heatmap, COP, COP 4Q, MAX) | the baseline `snapshot_ADC_Static_*.csv` |
| Mid-Frame Overview (Frame, COP, COP 4Q, MAX; Postural and Spot Marching) | that frame's matrix in `continuous_EyesOpen/Closed_*.csv` (frame i = matrix i) |
| Static Info tab images (Postural) | same, for the frame of that Static Info record |

Example tip: `12.34 kPa` / `ADC 412 · cell row 9, col 3` / `at (6.1, 11.4) cm on the mat`. A cell
below the session's threshold shows its raw value with "below threshold 30 → 0" (it was set to 0
before drawing).
The recording CSVs are read once per eye on a background thread (the tip shows `ADC …` for that
moment).

## Noticed, not changed – worth deciding

**The HSV contact rule (S ≥ 150 and V ≥ 150) has two holes.** It is used by
`snapshot_analysis_module` (→ `pressure_results_Static.xlsx`, the table on the Collection page),
`static_result_module` and `cop_pipeline_2` (COP / MAX / CG). Besides the background (jet
levels 0–5) it also rejects:

- jet levels **122–133** (the light-green band in the middle of the scale: saturation dips to
  ~130), and
- jet levels **250–255** (the darkest red, i.e. the **peak** pressure: value is only 128).

So those pipelines leave a ring at mid pressure and the very peak out of the footprint. On the
cut Demo static snapshot: HSV area 230.4 cm² vs 244.5 cm² from the exact jet decoder (−6 %);
this is why the Collection page and Data Retrieval show different static areas (they always
did: v29 427 vs 387 cm²). The smallest correct change would be to decide contact with the exact
jet decoder (`core.pressure.jet_levels`, level ≥ 10) in those modules too; not done, because it
changes numbers your existing pipeline has always produced.
