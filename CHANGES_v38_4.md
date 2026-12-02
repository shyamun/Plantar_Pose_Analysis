# v38.4 – Foot type (flat foot / mid arch / high arch) in every test and in the report

## What is calculated
The Cavanagh & Rodgers **arch index**, the method the Dynamic test already used, now for every test with a
standing footprint:

1. the foot's contact pixels are projected on the **same heel → toe axis** as *Length / Width of the foot*;
2. the front 20 % of the length (the toes) is left out, the rest is cut into three equal parts across the axis;
3. **arch index = middle part's area / total area** → ≤ 0.21 *High arch*, 0.21–0.26 *Mid arch*, ≥ 0.26 *Flat foot*;
4. within 0.01 of a cut-off the foot is marked *borderline* (on the 1.75 cm sensor grid one sensor can move it);
5. the pressure-weighted index (Chu et al. 1995, middle part's pressure / total pressure) is stored with it.

Left and right are classified separately (`core/spot_geometry.py`: `arch_indices()`, `arch_class()`).

| Test | Footprint used |
|---|---|
| Static | the static snapshot |
| Spot Marching | the baseline (static capture or the Postural middle frame – Settings → Spot Matching); stored in `spot_marching_analysis.json` → baseline → feet |
| Postural | the **mean of 9 frames** spread over each recording (eyes open, eyes closed) |
| Dynamic | unchanged – already per footprint |

## Report – C. Foot Metrics
The empty *Flat Foot index (Mild/Mod/Complete)* row is now **Foot type (arch index)**, e.g. **Mid arch** / AI 0.24
(+ *borderline*), for left and right. The Postural report's two-eye table has the same row (eyes open / closed). The
note under the table explains the index and that it is a screening value (sensor pitch, a high BMI reads flatter).
Spot Marching sessions processed before v38.4 get the foot type computed from their baseline picture when the report
is printed – no re-processing needed.

Note: the Demo Mat's simulated standing foot has a filled midfoot, so demo sessions read *Flat foot* (AI ≈ 0.34).

## Verified (build sandbox)
* `tests/test_v38_4.py` – synthetic footprints give flat 0.36 / mid 0.24 / high 0.04 with the right classes; real demo
  Static, Postural and Spot Marching sessions, processed and printed with the real report builder, fill the row for both
  feet (Postural from ≥ 5 frames per eye), the Spot Marching analysis stores it, and an older analysis without it still
  prints it.
* The earlier suites still pass (see the delivery message).
