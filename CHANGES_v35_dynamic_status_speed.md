# v35 - live status bar, safer settings, multiprocessing, Static fix, new Dynamic test

## 1. Status bar shows what the test is doing
The bottom bar has a new "live" chip, visible on every page (also while you look at Data Retrieval during a test):
`Spot Matching started · 12 s remaining`, `Postural started · Eyes open · 24 s remaining`,
`Postural · Pause · 3 s remaining`, `Postural · Eyes closed · 18 s remaining`, `Dynamic walking started · eyes open · 1.8 s · 102/135 cm`.
Background processing (videos, COP/MAX frames, Dynamic save) shows in a second chip.

## 2. Settings
* Mouse wheel never changes a value: spin boxes, combo boxes, sliders and tab bars ignore it (the wheel scrolls the page instead). `ui/widgets.py: WheelGuard`.
* All "Maximum plotted lines" options removed; trajectories are drawn in full.
  (Visible effect: the COP / MAX images used to show only the last 20 points of the path.)
* "Pixels per cm" removed (and the Dynamic capture duration). Dynamic now uses mat width x mat length in cm (45 x 135).

## 3. Speed (no change to the results)
`core/parallel.py` spreads the per-frame work over worker processes: Spot Matching analysis + angle images, Postural frame rendering / video, COP / MAX images, quadrant COP and Static Info.
Same functions, results collected in input order. Checked against v34.8 on the same recordings: with the old line limit lifted every CSV / JSON / PNG is byte-identical and video frames are identical.
The launcher is guarded with `if __name__ == "__main__"` + `freeze_support()` (required for worker processes). If a pool cannot start, work continues on threads.

## 4. Static test
The saved Static image was drawn with a different renderer plus an extra threshold mask, so contact area / peak pressure disagreed with Postural (e.g. 182 vs 301 cm2). Static now uses the same render pipeline as Postural/Spot; results are computed from the saved heat-map. Overlay markers/labels are scaled to the image and legible (COP, max-pressure, combined CG in its own colour).
Old Static sessions are still decoded the way they were saved.

## 5. Dynamic (walking) test - rebuilt
See the module docstrings of `dynamic_demo.py`, `dynamic_gait.py`, `ui/dynamic_collection.py`.
* Mat 45 x 135 cm, long axis vertical, true proportions everywhere (live view, video, overlay).
* Demo mat: Gaussian foot model (heel, midfoot by arch type, metatarsal heads, toes) with heel-to-toe roll-over, alternating L/R, varying step length / width / foot angle, ~25 Hz, seeded (reproducible), sensor noise, spikes. A 135 cm mat holds only 3-4 footprints.
* Collection: Eyes open only, no duration. Demo ends when the walker reaches the far end; real mat ends automatically after the last step leaves the far end, or with Stop (Save / Discard).
* Analysis: footprints detected / tracked in space-time, noise rejected, L/R from alternation + lateral position (no halves), axis heel->toe, FPA, distal 30 % centroid along the foot's own axis, mid-axis, step / stride length, step width, stance / swing / double support (>= 10 Hz), total path, valid steps.
* Saved under `<patient>/Dynamic_Analysis/<timestamp>/`: `dynamic_walk.mp4`, `raw/` (continuous ADC CSV, npz, timestamps, metadata), `analysis/` (derived results + config), session_info CSV, `dynamic_session.json`.
* Data Retrieval: walking video with frame navigation and overlay toggles, steps & parameters, session info (DEMO / REAL clearly marked). Print report stays disabled (format not defined yet; `DynamicView.report_payload()` is the hook).
* Coordinate convention is documented at the top of `dynamic_gait.py` and stored in every analysis file.

Not verified on hardware: the real-mat serial path (START / rows / END packets of any size) is tested with a simulated feed only. A 16 x 16 sensor grid on a 45 x 135 cm mat gives ~2.8 x 8.4 cm cells - the analysis warns that foot shape / angle are then unreliable.
