# v26 – what was wrong in v25 and what changed

## A. Flaws found and fixed

| # | v25 behaviour | Why it mattered | v26 |
|---|---|---|---|
| 1 | The Spot Marching baseline was the static-module snapshot: the **raw** matrix drawn by matplotlib at ~1386 px with the live view's colour limits. Marching frames are the **processed** matrix (noise floor, smoothing) drawn by OpenCV at 480 px. | For the same standing frame: L/R baseline 203/214 cm² vs 180/183 cm² as a frame. With a +20 ADC resting offset, the baseline was the **whole half-mat (392 cm²)**, so no frame could ever reach 85 % and the angle analysis was empty. | Baseline drawn from its 16 × 16 matrix by `core/render.py`, the exact frame renderer. It is decoded with the same colour map. |
| 2 | The static snapshot PNG (Static test too) drew the raw matrix with the processed data's colour limits. | The saved image differed from the live view. Any resting offset coloured the background as contact. | The snapshot draws the same processed values the live view shows. |
| 3 | `region_static_info` region force = Σ(relative level) × body weight. | Static Info "Total Force" for Individual / 4Q / 6Q was ~40 000× too large (13.5 MN per foot at 70 kg). | Force = region's share × body weight (sums to body weight). Old StaticInfo JSONs are corrected when loaded. |
| 4 | Frames for COP/MAX, Static Info, Mid-Frame Overview and the analysis were decoded back out of the compressed mp4. | The mp4 shrank contact area by ~3 cm² per foot and shifted levels by up to 8/255. That is a systematic bias against the baseline. | Every recorded matrix is also written as a lossless PNG frame (frame i = matrix i). The mp4 is kept for the Videos tab. |
| 5 | Spot processing started right after marching; the Postural question came afterwards. Baseline went to `Static_Analysis/`, then was copied and deleted. | Waiting time between tests; extra/empty folders for the patient. | Baseline → marching → ask immediately → Postural → process everything. One session folder. |
| 6 | Angle point x = (min + max) / 2 of the row. | Not the spec (mean of the active x). | Mean of the active x in that row. |
| 7 | The angle mask was a separately filtered mask (morphology + largest blob). | Not the mask the area comes from. | The same valid-pixel mask as the area (left/right image half). |
| 8 | Angle = `atan2(dx, dy)` on the top→bottom vector. | The spec's `atan2(dx, −dy)` with p2 − p1 gives ±180° for a vertical foot. | `atan2(dx, −dy)` on the heel→toe vector. 0° = vertical, + = toe end to the image right. |
| 9 | Inner-border distance measured only on the static baseline, as a whole-mask distance transform with a split at each foot's vertical midpoint. | The spec asks for marching frames, inner borders, and forefoot/hindfoot separately. | Computed per marching frame where both feet are valid: inner borders per region, shortest distance, in cm, with an overlay. |
| 10 | 85 % in the code, 90 % in the overlay text, docs and report. | Inconsistent. | One configurable value (Settings → Spot Marching, default 85 %). It is stored with each analysis. |
| 11 | Stance = area ≥ 85–90 % of baseline. | Loading/unloading (partial contact) was counted as swing. | Stance = contact (area ≥ 10 % of baseline). Report shows % and mean phase durations. |
| 12 | Demo mat: the foot parts were tilted but not moved, so the foot axis never rotated. Both feet were always loaded (84–100 %). Spot mode was detected by "both durations == 15 s". | Angle and threshold logic could not be tested. | Whole-foot rotation (V, ±15°), real lift/no-contact in swing, double support, explicit mode. |
| 13 | Spot Mid-Frame Overview used its own COP drawing (`Spot_Overview_Frames`, built during retrieval). | Not the Postural pipeline's COP/MAX images. | The marching recording uses the Postural folder layout, so the Mid-Frame Overview reads it unchanged. |
| 14 | Retrieval re-ran the full analysis (and rewrote images) every time a session was opened. | Slow, and it wrote files during retrieval. | Analysis runs once after collection (older sessions: once on first open), protected by a per-session lock. |
| 15 | Report sent **every** session kind to a half-finished template. Spot sessions read the CG CSVs from the wrong folder, so section 3 was empty. The sway table used keys that don't exist (always "–"). Area used another px→cm² formula. | Broken reports. | Spot sessions → new Standing & Balance report (template layout). Static/Postural → their app-style reports again. |
| 16 | `OverviewTab` had no `unit_changed`. | Changing kPa ↔ g/cm² raised an error in Postural/Spot retrieval. | Added. Mid-Frame Overview also lists left and right foot areas. |
| 17 | The phase progress bar used the Postural durations (10 s) during Spot Marching (15 s). "Phase 2 started for 30 seconds" was hard-coded. | Wrong countdown. | The bar uses the durations of the running recording. Messages use the real numbers. |

## B. Noticed, not changed (needs your decision)

- **Contact threshold / blur halo.** Contact = jet level ≥ 10 of 255 (~4 % of the frame peak) on a smoothed, cubic-upsampled image.
  - The "contact area" includes a halo around each foot: ~175–180 cm² per foot on the demo.
  - Close feet merge at the midline, so the inner-border distance reads ~0 there. Those frames are flagged.
  - The area also depends on the frame's own peak (per-frame colour scaling).
- **Two scales.** CG deviations use a 300 mm frame (`cop_pipeline_2.py`); areas, pressures and distances use 28 cm.
- **Two decoders.** COP/MAX/CG use an HSV hue rule (S, V ≥ 150); everything else uses exact jet inversion. The Static test's `pressure_results_Static.xlsx` also uses the HSV rule.
- **Static sessions have no StaticInfo JSON.** The Static Info tab of a Static session is always "not available".
- **Flat-foot grade.** Not derived: at 1.75 cm sensor pitch the medial arch is not resolved. Insole area needs `assets/report_template/insole_size_chart.json`.
