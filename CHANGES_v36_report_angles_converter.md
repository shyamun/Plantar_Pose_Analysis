# v36

1. **Hover ADC** (all heat-maps): shows the ADC of the pixel as drawn (after the gaussian filter), not the 16x16 cell. CSV files still hold the raw 16x16 values.
2. **Mid-Frame Overview**: Frame toggle is off by default and no empty Frame card appears.
3. **Angle sign**: outward = +, inward = -. Right foot clockwise +, counter-clockwise -; left foot counter-clockwise +, clockwise -. Spot analyses recompute automatically (ANALYSIS_VERSION 6).
4. **Print report**: "Remove background from the heat-map images" toggle + threshold (0-255, same level scale as Settings > Background threshold). Applied to heat-map pictures only, not charts.
5. **Spot report angle pictures**: one left-foot and one right-foot crop; the frame is the one whose foot area is closest to the mean of that foot's per-contact maximum areas.
6. **Spot report baseline picture**: centred, 75 % of the page width.
7. **Spot report foot-distance picture**: frame whose left and right angles are together closest to their averages.
8. **Angle tab**: statistics table fits without scrolling.
9. **New separate app - Plantar Data Converter** (second zip): tabs "Change the data", "Data retrieval 1", "Data retrieval 2". Run copies the original data (continuous_*.csv, snapshot_ADC/Voltage csv, session_info, recording_meta.json) from folder 1 to 2 and regenerates all images, CG plots, COP/MAX, spot analysis with the chosen background removal + threshold. Dynamic sessions are copied unchanged.
