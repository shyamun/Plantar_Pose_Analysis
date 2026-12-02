# v33 requested-edits groundwork

- Replaced the built-in app icon artwork with the supplied Gati Centre logo (`assets/app.png`, `assets/app.ico`) and updated the icon loader to use it.
- Added a subject-level Foot / joint condition dropdown beside shoe size, populated from configurable `disorders` settings, with a free-text field shown when `Other` is selected.
- Expanded the settings schema for length units, background-removal thresholds per test, configurable postural/spot durations, COP/spot/dynamic plot colors and line limits, dynamic mat dimensions (45 × 180 cm), pixel density (1 px/cm), and Gaussian sigma (0.6).
- Changed the default ADC threshold from 30 to 50.

Important: this is groundwork, not the complete requested feature set. Dynamic walking acquisition and its synthetic 45 × 180 cm gait generator are not yet implemented; the settings dialog has not yet been reorganized into the requested five tabs; per-test settings controls and disorder-list editor are not yet exposed in the UI; and the condition field is not yet persisted into session metadata. These require further implementation before this build should be used for research data collection.
