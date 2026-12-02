# v38.6 – Report pictures and contact area use the per-pixel ADC (after the gaussian)

v38.5 used the raw 16 × 16 sensor values, so the background cut and the contact area came in 1.75 cm sensor steps.
v38.6 uses the ADC value of **every pixel of the picture** – after the ADC threshold, noise floor and gaussian
smoothing, with the session's own threshold and sigma: exactly the number the Mid-Frame Overview shows when you hover
over a picture (`core/render.displayed_adc_map`, now `standing_balance_report.displayed_adc`).

* **Remove background** (Settings → Report, 100 ADC): every heat-map picture in the report is printed with each pixel
  whose per-pixel ADC is below the threshold painted white – a smooth outline that follows the colours, no sensor
  squares. COP points, angle lines, labels and markers are kept as before.
* **Contact area** (Foot Metrics, 100 ADC): the area of the same frame as before (Postural middle eyes-open frame …)
  where the per-pixel ADC is ≥ the threshold – 480 × 480 pixels over 28 × 28 cm, so the value is continuous and the
  smoothing's low halo is still left out. Left / right = picture halves.
* Insole area and Contact / insole are unchanged.

Verified: `tests/test_v38_5.py` (4 passed; the contact area is checked against the Mid-Frame Overview read-out), the
v38.4 / v38.3 / processing suites – see the delivery message.
