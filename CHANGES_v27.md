# v27 – changes on top of v26

1. **CG Along Frames (Postural and Spot Marching Data Retrieval, and the Spot Marching report)**
   - Titles use the full form: *Antero-Posterior vs Sample*, *Medio-Lateral vs Sample*.
   - The Medio-Lateral plot is transposed: deviation (mm) on the x axis, Sample / Frame on the y axis (running downwards, like the Advanced View's M-L panel).
     Wheel zoom acts on the deviation axis; Lock Zoom links A-P's y with M-L's x.
2. **Report, 4A Foot progression angle:** the specimen diagram is gone. The report prints one random frame with a valid
   *left*-foot angle on the left and one with a valid *right*-foot angle on the right, each annotated with that foot's angle.
   The draw is seeded by the session folder, so re-printing the same session gives the same frames.
3. **Distance between the feet (forefoot / hind foot):** each foot's angle line (P2 -> P1) is extended forwards and backwards
   until the contact ends (gaps <= 3 px are bridged). Forefoot = distance between the two front ends, hind foot = between the two
   back ends (straight line, cm). `ANALYSIS_VERSION` 4: older sessions are re-analysed on first open.
   The report table shows the values of one printed frame (the recorded frame closest to the mean of all valid frames);
   that frame is printed under the table, the note gives the mean ± SD of all valid frames.
