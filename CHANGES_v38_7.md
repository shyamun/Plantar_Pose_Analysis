# v38.7 – The contact area has its own Area threshold, with no hidden cut before it

## Why the area did not change
In the three reports only the **picture background** threshold changed (100 → 75 → 1 ADC: the halo around the feet
grows). The contact area uses a separate threshold (Settings → Report → *Contact threshold*), which stayed at 100 –
so the area was the same every time. On top of that, the per-pixel map used for the area applied the picture
pipeline's own cuts *before* the smoothing (the recording's ADC threshold and a noise-floor cut), so even a low area
threshold could not count what those had already removed.

## Now
* **Area threshold** (renamed from *Contact threshold*) is in Settings → Report **and in the Print report dialog**
  (card *Foot Metrics – contact area*). A value chosen in the dialog is remembered: it is used for every report printed
  from then on and Settings → Report shows it. The dialog's background toggle and threshold are remembered the same way.
* The contact area is measured on the **raw frame with only the gaussian smoothing** (the session's sigma, the same
  cubic enlargement as the pictures) – **no other cut** – then everything ≥ the Area threshold counts. 1 ADC = everything
  that has pressure. Demo static snapshot: 150 ADC → 57.6 cm², 100 → 127.9, 75 → 165.9, 50 → 213.3, 1 → 685.5.
* The **picture background** removal is unchanged and fully separate: it only paints the report pictures; it never
  changes the area.

## Verified
`tests/test_v38_5.py` (4 passed): the area grows as the Area threshold falls, a light foot (40 ADC) counts at 1 ADC,
the Print dialog's threshold reaches the report, and changing only the background threshold leaves the area unchanged.
The v38.4 / v38.3 / processing suites – see the delivery message.
