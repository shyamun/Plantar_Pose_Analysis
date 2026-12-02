# v38.11 — fast binary mat firmware

Built on v38.10. Only the way the app reads the pressure mat changed; every saved file keeps its format.

## Why

The old sketch (`Plantar_data_collection.ino`) gave about **7 frames per second**:

| Part of one frame | Time |
|---|---|
| Reading 256 cells (two `analogRead` each at the default 125 kHz ADC clock, plus 4 `digitalWrite` per channel) | ~68 ms |
| Sending ~550–1 300 bytes of text at 115 200 baud | ~50–110 ms |
| `delay(5)` | 5 ms |

Each frame was also timed when it **arrived** at the PC, 15–20 ms after it was measured, plus a random delay.

## The new sketch: `Plantar_data_collection_binary.ino`

Same wiring, same scan order, same ghosting fix (dummy read + 10 µs / 15 µs settling delays). Changed:

1. 1 000 000 baud (exact on the Uno's 16 MHz clock; the Uno's ATmega16U2 USB chip handles it).
2. Binary packets, always 530 bytes:
   `A5 5A | rows | cols | frame no. (u32) | scan start µs (u32) | scan end µs (u32) | 256 × u16 row by row | checksum (u16)`.
3. ADC clock 500 kHz (`FAST_ADC 1`): one `analogRead` ~28 µs instead of ~112 µs. Set `FAST_ADC 0` to go back.
4. Multiplexer channels set by direct port writes instead of 4 `digitalWrite` calls.
5. No `delay(5)`.
6. Every frame carries a frame number and the Arduino's own time (`micros()`).

Expected: **about 35 frames per second** (scan ~22 ms + send ~5 ms). `TEXT_OUTPUT 1` in the sketch gives the old
readable text at 115 200 baud for the Arduino Serial Monitor.

## The app: `core/mat_link.py`

One reader used by the Static, Postural (also after Spot Marching) and Dynamic tests:

- Finds the firmware by itself: tries the binary format at 1 000 000 baud, then the old text format at 115 200 baud,
  and remembers which one worked for the next test. **The old sketch keeps working**; it is just slower.
- Reads on its own thread, checks every packet's checksum, skips damaged ones, and counts frames lost on the way
  (from the frame numbers). Postural and Dynamic report lost frames; Dynamic stores the count in
  `dynamic_session.json` (`mat_link`).
- **Frame times = when the mat measured the frame** (middle of the scan), on the same `time.perf_counter()` clock
  as before. The Arduino's clock is matched to the PC's from the packets themselves: the earliest arrivals per half
  second, minus the known sending time, with a straight-line fit that follows the Arduino clock's small rate
  difference. `micros()` rolling over (every ~71.6 min) and an Arduino restart are handled. With the old text
  firmware frames are timed on arrival, as before.
- A frame measured before a Postural phase or the Dynamic walk began is shown live but not recorded (before, a
  frame that arrived after the start but was measured before it was counted in).
- Clear messages for a wrong COM port, a port in use, an Arduino without the mat program, and a mat that stops
  sending.
- Dynamic: the first-data timeout during the static stance is now 9 s, because opening the port restarts the Uno
  and the format may need detecting.

Saved files are unchanged: `continuous_*` CSVs, `recording_meta.json`, snapshot CSVs and the Dynamic raw arrays have
the same layout; only the times in them are now the measuring times and there are about 5 times more frames.

## Files

| File | Change |
|---|---|
| `core/mat_link.py` | new: the mat reader |
| `static_module.py`, `posturography_module.py`, `ui/dynamic_collection.py` | use `core/mat_link` instead of reading text lines |
| `tests/test_v38_11_binary_mat.py` | new: a simulated Arduino (binary and text) behind a pretend COM port |

## Checked

- The sketch was compiled on a PC against a pretend Arduino (`-Wall -Wextra`, no warnings): packets have the layout
  above, valid checksums, every cell lands at its row/column, the multiplexer port writes select the right channel,
  and the USB serial pins (D0/D1) are never touched. **It has not been compiled with the Arduino IDE or run on the
  board** - do that first (see below).
- Reader against a simulated Arduino whose clock runs 0.3 % fast, with up to 3 ms random USB delay: frame times
  within 1.5 ms of the true measuring time (arrival times were ~19 ms late), ~37 frames per second, lost and
  damaged packets counted, `micros()` rollover crossed, old text firmware found and read.
- A Static capture, a Postural recording and the Dynamic reader ran end to end on the simulated binary mat.
- The existing test suite gives the same result as v38.10.

## First run on the real mat

1. Upload `Plantar_data_collection_binary.ino` with the Arduino IDE (board: Arduino Uno). Close the Serial Monitor.
2. Start a Static test: the status line says *Pressure mat connected: fast binary (1 000 000 baud, Arduino timestamps)*.
3. Compare a pressed foot with the old sketch. If the values look different or noisier, set `FAST_ADC 0` in the
   sketch (slower scan, ~20 fps, same values as before) and tell us.
4. A Postural test's `recording_meta.json` shows the real frame rate (`fps`).
