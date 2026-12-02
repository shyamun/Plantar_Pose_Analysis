# v38.9 – Area = normal contact area trimmed by the Area threshold; smoother pipeline

## 1. Contact area (and foot type)
v38.8 counted every coloured pixel with ≥ 1 ADC, so on a real mat the faint blue spread around the feet counted too
(Dhanush k: 353 / 361 cm² per foot instead of ~250). Now the report starts from the app's **normal contact area** of
the frame – the same rule as every other contact area in the app (colour level ≥ the contact level), on the frame's
picture drawn exactly as processing draws it – and the **Area threshold only trims it**: of those pixels, only the ones
whose per-pixel ADC after the gaussian is ≥ the threshold count.

1 ADC = the normal area; higher values shrink it. Demo static snapshot (L / R cm²): 1 ADC → 150.4 / 153.7 (the normal
area; v38.8 gave 382.7 both feet), 50 → 94.9 / 94.7, 100 → 60.2 / 60.1, 150 → 28.0 / 28.1. The foot type (arch index)
is measured on this same footprint.

## 2. Smoother pipeline
* **No worker processes are started when a Postural / Spot Marching test starts.** That was a v37 leftover (processing
  then ran right after the test): up to 8 Python processes started while the live mat and the serial capture were
  running, competing with them for CPU and disk. Nothing is processed while collecting, so they now start when
  **Data Processing is opened** or a session is queued (in the background).
* **The Data Processing bar glides** (`core.processing.SmoothProgress`): it eases to the real progress and, when no
  update comes for a moment (a step without a frame count, writing the plots, the workers starting), keeps creeping
  inside the running step – never past 90 % of it, never backwards – so it does not stand still.

## Verified
`tests/test_v38_5.py` – 1 ADC = the normal area (less than every coloured pixel), the threshold trims it, inactive
pixels never count; `tests/test_v38_processing.py::test_smooth_progress_never_stands_still_or_runs_ahead`; the
v38.4 / v38.3 / processing suites – see the delivery message. In the build sandbox processing never went silent for
more than 0.25 s and the GUI thread was never late by more than 20 ms; the live-test change and the gliding bar need a
look on the PC (no window here).
