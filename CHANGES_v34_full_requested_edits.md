# v34 — Settings, subject metadata, and Dynamic capture

## Settings
- Reorganized Settings into five tabs: General, Static & Postural, Spot Matching, Dynamic, and Defaults.
- General contains theme/accent/graph background, data and reports folders, serial port scanning, the universal Demo Mat switch, pressure/length units, and global background removal with a configurable threshold.
- Static/Postural and Spot Matching have per-test background-removal switches/thresholds, configurable phase/capture durations, COP/spot colours, and plotted-line limits.
- Dynamic settings include capture duration, configurable mat dimensions (45 × 180 cm default), pixel density (1 px/cm default), Gaussian sigma (0.6 default), plot colours, and line limits.
- Defaults contains ADC/background thresholds, mirrored default dimensions/resolution/filter settings/durations, and a disorder-list editor. `Other` is enforced as the final condition option.
- Global Remove Background overrides per-test settings. If the global switch is off, the selected test's local switch is used.

## Subject and application branding
- Replaced the app icon and in-app logo with the supplied Gati Centre logo.
- Added a foot/joint condition dropdown beside shoe size. Choosing Other reveals a text field.
- The selected condition is persisted in session-info CSV metadata.
- ADC threshold default is now 50.

## Spot Matching
- UI wording no longer asks the subject to close their eyes or shows an eyes-closed phase for Spot Matching.
- Spot Matching uses the configured duration (15 seconds by default); the optional chained Postural capture has its own configurable duration.
- Spot annotation colours and line count are configurable.

## Dynamic walking
- Replaced the Dynamic placeholder with a capture workflow and a 3-second countdown.
- With Demo Mat enabled, a configurable 45 × 180 cm virtual mat produces variable synthetic gait patterns: UK shoe size 8–11, flat/mid/high arch, walking speed 1–5 km/h, step length, step width, and independent left/right foot angles.
- Every demo run samples a new parameter combination. Synthetic values are explicitly marked as illustrative, not calibrated clinical measurements.
- With Demo Mat disabled, the workflow reads real 16 × 16 serial packets from the selected physical mat and errors if no valid packets arrive; it does not silently substitute synthetic frames.
- Saves raw and processed frame arrays, per-frame metrics CSV, session metadata, frame overview, and COP trajectory plot. Dynamic sessions are discoverable in Data Retrieval.

## Validation
- Python compile check passed.
- Automated tests: 26 passed, including tests for dynamic frame resolution, parameter variety, dynamic session discovery, and condition metadata.

## Important limitations
- Physical-mat dynamic capture has not been hardware-verified in this environment.
- Demo gait data is synthetic and must not be used as clinical evidence or presented as calibrated pressure measurements.
- PDF report generation for Dynamic sessions is not implemented yet; Data Retrieval provides overview, COP trajectory, and frame metrics.
