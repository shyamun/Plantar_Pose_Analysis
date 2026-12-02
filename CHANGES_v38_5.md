# v38.5 – Report: real contact area, insole area, contact / insole, background removal; centred angle values

## Foot Metrics – the area rows
| Row | How it is calculated (when the report is printed) |
|---|---|
| **Contact area (cm²)** | ONE raw frame, the sensors **≥ 100 ADC** (Settings → Report), × 3.06 cm² per sensor (1.75 × 1.75 cm); left / right = mat halves. No smoothing, so it is not inflated like the picture-based area. |
| **Insole area (cm²)** | from the **shoe size** typed in Data Collection – built-in chart for UK / India sizes 1–15 (half sizes) |
| **Contact / insole (%)** | contact area ÷ insole area (Both = both feet ÷ two insoles) |

Which frame: **Postural** – the middle frame of each recording (eyes open / eyes closed columns); **Spot Marching** –
the middle eyes-open frame of its Postural test (without one: the baseline frame); **Static** – the snapshot. The
value is used nowhere else.

Built-in insole chart: last length = (UK size + 25) / 3 inch (the UK barleycorn scale), ball width 0.37 × length,
insole outline 0.70 of that rectangle – e.g. UK 6 ≈ 179 cm², UK 8 ≈ 202 cm², UK 10 ≈ 227 cm². Typed sizes: "UK 8",
"8", "IND 8", "EU 42" (UK = EU ÷ 1.27 − 25), "US 9" (men's, UK = US − 1); a bare number ≥ 30 is read as EU. An entry
in `assets/report_template/insole_size_chart.json` (e.g. `"UK 8": 190`) overrides the built-in value for that key.

## Settings → Report (new tab)
* **Contact threshold** – 100 ADC: the contact-area rule above.
* **Remove the background of the report pictures** (on) + **Background threshold** – 100 ADC: every heat-map picture
  in the report is printed with everything outside the sensors ≥ the threshold of **its own raw frame** painted white
  (frame_00042.png = raw matrix 42; the baseline / static snapshot = their ADC file). COP points, angle lines, labels
  and markers are kept (anything off the colour scale and the 10 px around it). The pictures on disk are not changed.
  The Print report dialog starts with these values (its threshold is now in ADC too).

## Data Retrieval – angle statistics
The values in the *Value* column of the Angle statistics tables (Spot Marching and Dynamic) are centred, so they stay
in view in a narrow panel.

## Verified (build sandbox)
`tests/test_v38_5.py` – 4 passed: the insole chart and size parsing (+ the JSON override), the raw-sensor contact area,
background removal at 100 ADC keeping a marker outside the feet, and the three reports printed from processed demo
sessions (contact from the right frame, insole from the shoe size, every heat-map picture cleaned with its own raw frame;
frame picture N = raw matrix N checked pixel for pixel). Earlier suites: see the delivery message. The Settings tab and
the centred table values could not be shown in a window here (no PySide6).
