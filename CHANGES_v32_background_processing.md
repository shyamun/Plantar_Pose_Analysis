# v32 — Background processing and independent test capture

- Added a persistent **Background processing** panel in the left sidebar, visible while the live view is used for another test.
- Static analysis now releases the capture controls after the snapshot is saved; the worker continues in the background.
- Standalone Postural processing releases the controls after acquisition and tracks completion without taking over a newer test's view.
- Spot Marching + optional Postural processing now releases the controls once all recordings in that session have been captured, while the recorded session is processed in the background.
- Processing completion checks session/run identity before changing the visible results, so an older job does not replace a newer test's view.
- Progress is determinate when the processing function reports frame/analysis progress; otherwise the indicator is indeterminate rather than showing a fabricated percentage.

## Notes

- Only one physical acquisition should run at a time; the change permits the next test after the prior recording has ended, while analysis of the previous recording continues.
- Spot Marching is processed only after its own Spot Marching and optional Postural recordings are complete.
