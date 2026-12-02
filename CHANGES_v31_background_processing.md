# v31 — Background processing

## Changes
- Static snapshot analysis continues on the existing worker pool after the snapshot is saved.
- Static capture controls are re-enabled while analysis runs, so subject inputs can be edited and a subsequent test can be started.
- Postural processing releases the recording controls after acquisition ends, while its existing background processing thread completes.
- Completion callbacks avoid replacing the live view/results of a newer test; completed analyses are saved to their original session folder and the retrieval index is refreshed.
- Closing the app still warns while background processing is pending.

## Notes
- Processing progress is shown as indeterminate for Static because `process_static_image` does not currently expose stage-level progress callbacks.
- The combined Spot Marching → optional Postural session remains locked during its final combined processing stage to protect its shared session state. This is intentionally not unlocked until that workflow is made independent of the active UI session.
- The current v30 UI's phase tracker has four phases (Eyes open, Pause, Eyes closed, Processing); it does not contain eleven processing steps. No fake percentage progress is displayed.
