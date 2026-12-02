# v28 – changes on top of v27

## 1. Every test prints the clinic template report

Static and Postural sessions now use the same layout as the Spot Marching report
(GATI header, date, blue title, red numbered sections, Times New Roman tables,
summary and remarks boxes), each with the sections it has data for:

| Test | Title | Sections |
|---|---|---|
| Static | Static Foot Pressure Analysis Report | 1. Demographic Details · 2. Foot Map (A heatmap + COP / CG, B 4 quadrants + weight distribution, C foot metrics, D centre of gravity and load split) · Summary · Remarks |
| Postural | Postural Balance Analysis Report | 1. Demographic Details · 2. Foot Map (A COP of the selected frame, eyes open / closed, B 4 quadrants + parameter table, C foot metrics of that frame) · 3. Balance Analysis (as Spot Marching) · 4. Pressure Variation · Summary · Remarks |
| Spot Marching | Standing and Balance Analysis Report | unchanged (text checked identical to v27) |

- The Print dialog asks for age / gender / shoe size and remarks for every test.
- Foot metrics of Static / Postural use the same calls as the Spot Marching baseline
  (`standing_balance_report.foot_analysis`).
- A section heading no longer stays alone at the bottom of a page.
- `pdf_report_generator.py` now prepares the data and keeps the chart renderers; the old
  app-style layout code was removed. `generate_static_report` / `generate_postural_report`
  (legacy Tk viewer) still work and print the template.

## 2. Dragging plots no longer sticks

Cause: every mouse move was converted to data coordinates with the view the drag had
already shifted, so every other step cancelled out - the plot followed at about half speed
in jerks and stopped when the pointer left the plot area. The pan is now measured with the
view as it was when the button went down (`ui/plotting.py`, `ZoomPan`). The grabbed point
stays exactly under the pointer, also on inverted axes and outside the plot.
The Spot Marching **Area Plot** now zooms and pans like the other plots (wheel: time axis,
Ctrl: both axes, Reset view).

## 3. CG Variation opens fitted to the data

Default view: each eye centred on its own CG cloud, both eyes on the same scale (largest
cloud + 15 %), so the sway areas stay comparable. Zoom out freely from there; *Reset view*
returns to it. Reports use the same default when there is no view from the app.

## 4. Settings → Saved images → Remove background

When on, heatmap images saved from then on get a white background instead of the dark-blue
no-contact colour: static snapshots, recorded frames and videos, Spot Marching baseline,
COP / MAX / COP 4Q / COP + CG images, angle and distance frames, report pictures, the
snapshot pressure picture. The live view and images saved earlier are not changed.

No number changes, by construction:
- only jet levels below 6 (OpenCV jet) / 5 (matplotlib jet) turn white - levels that the exact
  decoder (contact = level ≥ 10) **and** the COP / MAX / CG pipelines (HSV S ≥ 150 and V ≥ 150)
  both already treat as no contact (`core.pressure.background_cutoff`);
- the decoder reads white as level 0 (`core.pressure.jet_levels`; also the legacy Tk viewer).
  Without this, white would have been read as level 127, i.e. contact.

Checked on the same data drawn both ways: identical decoder maps, Static Info (all regions),
stats, COP / MAX / CG pipeline results, `static_result_module` and `snapshot_analysis_module`
results, and a complete Spot Marching analysis (summary, baseline and all per-frame records).

## 5. Static Info images are interactive

In the Postural tab (Postural and Spot Marching sessions) the two Static Info images show the
pressure under the pointer, like the Mid-Frame Overview: read from the raw frame of the same
eye and frame (COP / MAX / COP 4Q images are drawn on it).

## 6. Lines are the default in every plot

CG Variation and Pressure (switch defaults), the report charts, and the CG plot the capture
pipeline saves (path line; points only with `highlight_points`).

## 7. Mid-Frame Overview

The static information shows `...` while it is being computed.

## Also

- `PlantarAnalysis.spec` leaves out PyTorch, TensorFlow, Keras, JAX and CuPy (the app never
  imports them; from a shared Python they made the built folder several GB). Build from a clean
  `.venv` - see README.

## Noticed, not changed

- Static sessions still have no Static Info JSON, so their Static Info tab stays empty
  (as in v26/v27). The hover works there as soon as the tab has images.
