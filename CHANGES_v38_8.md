# v38.8 – Area threshold counts only active pixels; the foot type uses that footprint

## 1. Only active pixels count
v38.7 measured the area on the raw frame with only the smoothing, so at 1 ADC every pixel with any reading counted –
idle sensors and the smoothing's tails too, i.e. nearly the whole mat. Now only the **active (coloured) pixels** count:
the per-pixel ADC the picture is drawn from (after the recording's own ADC threshold, noise floor and gaussian – the
value the Mid-Frame Overview reads out) above 0, and of those the ones ≥ the **Area threshold**.

1 ADC = the whole footprint as drawn; higher values shrink it. Demo static snapshot (both feet): 1 ADC → 382.7 cm²,
50 → 189.6, 75 → 151.9, 100 → 120.3, 150 → 56.1. Independent of *Remove background* (that only paints the pictures).

## 2. Foot type on the same footprint, at print time
The **Foot type (arch index)** row is now measured on exactly the footprint the Contact area row counts – the pixels
≥ the Area threshold of the same frame – with that footprint's own heel → toe axis (same Cavanagh–Rodgers rule:
toes = front 20 %, three equal parts, midfoot share; ≤ 0.21 high, 0.21–0.26 mid, ≥ 0.26 flat). So it follows the
Area threshold of the report. Demo snapshot: 1–100 ADC flat foot (0.34 → 0.31), 150 ADC mid arch (0.23).

Frames: Static – the snapshot; Spot Marching – the middle eyes-open frame of its Postural test (else the baseline);
Postural – the middle frame of each recording (eyes open / closed columns). The older picture-based foot type is used
only when no raw frame exists. Length / width are unchanged (the picture's footprint).

## Verified
`tests/test_v38_5.py` (4 passed): idle noise and a foot below the recording threshold never count; 1 ADC = every drawn
pixel; the area shrinks as the threshold rises; the foot type is measured on that footprint and the report uses it.
`tests/test_v38_4.py`, `test_v38_3.py`, the processing suite – see the delivery message.
