# In-race HUD times — the lap clock and the ghost delta

Two things the game shows for about three seconds at every lap crossing. Both
are read as DIGITS. Geometry lives in `delta_grid.json`; calibrate it at
`/deltagrid` and score it against `delta_refs/`.

```bash
python livetrial/tests/_delta_harvest.py     # rebuild the reference set
python livetrial/serve.py --port 8779        # then open /deltagrid
python livetrial/tests/_hudtimes_check.py    # score whole clips
```

These are **entertainment-grade**. The result screen remains the only source of
record for lap and total times — nothing here feeds a run's accepted times.

---

## 1. What the game shows

| | where | when | colour |
|---|---|---|---|
| running clock | 1035, 39 · 236×48 | always | white |
| **frozen lap time** | same box | every NON-final crossing, ~3 s | **yellow** |
| total race time | same box | final crossing | white |
| **ghost delta** | 523, 306 · 234×48 (calibrated) | same moments, **ghost races only** | pulses green↔white / red↔white |

The delta never appears on the final lap — the result screen carries that
comparison — and never in a solo run, because there is nothing to compare to.

Sign convention: `+` is BEHIND the ghost, `-` is AHEAD.

---

## 2. Why digits and not template matching

The database ships four delta templates (042–045, ahead/behind × colour/white).
They are useless for detection: the artwork is mostly transparent, so masked
correlation scores **0.87 on empty scenery** and **0.93 on a real delta**. It
cannot discriminate at all. The glyphs themselves are unambiguous, so the
templates are used only as the *geometry source*, exactly as `clock.py` used
`041_timer_clock_zero`.

The delta's spacing is **not** the clock's shifted: the clock puts its colon at
x=36 and dot at 101, the delta at 69 and 129. Reusing the clock's columns with
an offset was the original mistake.

---

## 3. Geometry model (`delta_grid.json`)

* **columns** — a list of `{x, tilt}` per glyph. `x` is the cell's left edge at
  the BOTTOM row; `tilt` is px of x per px of y. A cell is a PARALLELOGRAM:
  horizontal top and bottom, parallel tilted sides, which is what an italic
  7-segment glyph is. One global shear could not express a per-digit lean.
* **separate columns per sign** — `-` is narrower than `+`, so every digit after
  it sits ~3 px further left. Reading the sign wrong selects the wrong columns
  and then nothing decodes at all.
* **SEVEN segments** — `detection.sevenSegment` ships nine boxes, but
  `middle_middle` and `middle_bottom` appear in no digit pattern. Drawing them
  made the calibrator look like an 8-segment display.
* **one bar size** — `segLong` × `segShort`, turned 90° for the verticals. A
  real 7-segment display is one bar shape in two orientations.
* **segOffsets** — a shared `(dx, dy)` per segment, relative to the cell.

### Deciding whether a segment is lit

By **area**, not by a mean: a fraction of the bar (`areaFrac`) must clear a
pixel threshold (`pixelThresh`). A mean over a small box lights up on a faint
grey wash that is visibly not a segment — that is how `+0:03.279` read as
`.278`. Worse, the two 1 ms errors it produced were explained away as "the HUD
truncates where the card sum rounds"; that was **false**, an invented rule that
made a bug look like correct behaviour. Area-based sampling reads both exactly.

### The sign

`+` has a vertical stem above and below the shared bar; `-` is only the bar. So
ink well clear of the bar (top 32%, bottom 32%) is compared against the bar
itself, with `stemRatio` as the knob. The earlier test sampled a vertical band
through the middle, which overlaps the bar and is therefore high for BOTH
glyphs — it was measuring the bar twice, and only appeared to work while the
sign box was misplaced.

`stemRatio` is a wide plateau: every value from **0.10 to 0.38** gives 14/14, so
0.24 sits in the middle. That width is what distinguishes a real separation from
a fit to the reference set.

---

## 4. Triggering — the freeze, not the colour

Colour alone fires on sandy or yellow scenery behind the clock: **Wii Daisy
Circuit produced 17 candidate windows for 2 real deltas**. A window only counts
once the DECODED clock value repeats (`HUD_FREEZE_FRAMES`, 6). A running clock
changes every frame; a reported time does not.

The tint also pulses, so short gaps are bridged (`HUD_WINDOW_GAP`, 12) rather
than splitting one report into fragments that each fall under the threshold —
one lap's report arrived as 13 / 56 / 12 frames before that was added.

Measured freezes hold **41–47** same-value frames, so the threshold has a wide
margin.

**Colour space**: `runner.py` converts to RGB before `Analyzer.feed`, while a
frame read straight from cv2 is BGR. Both entry points take `is_rgb`. Getting it
wrong inverts the yellow test — it fired on ONE frame in sixteen runs and looked
like a control-flow bug for an entire debugging session.

---

## 5. Validation

Ground truth costs nothing: the delta at lap N equals
`player cumulative - ghost cumulative`, and both owners' lap times are already
read off the result card with the lap sum closed. Every recorded ghost run is
its own answer key, on a path independent of the HUD digits.

| check | result |
|---|---|
| `delta_refs/` (14 frames, 8 tracks, both signs, incl. `+2:35.268`) | **14/14** exact |
| same references, clock reader, uncalibrated | **14/14** exact |
| session corpus | 16 lapTime + 16 delta events — exactly what the cards predict |
| `clip_131839` values vs cards | `0:45.998 / +0:01.359`, `0:42.652 / +0:01.760` — exact |

`_delta_harvest.py` selects reference frames using the freeze test and the
player's known lap times, and takes the most legible frame of each window (the
middle often lands in the washed-out phase of the pulse). A clip whose window
count disagrees with the number of predicted deltas is SKIPPED rather than
mapped positionally, since that would file a frame under the wrong lap and sign.
