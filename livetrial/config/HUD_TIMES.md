# In-race HUD times — the lap clock and the ghost delta

Two things the game shows for about three seconds at every lap crossing. Both
are read as DIGITS. Geometry lives in `delta_grid.json` and `clock_grid.json`;
calibrate both at `/deltagrid` (pick the target) and score against `delta_refs/`.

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

## 3. Geometry model (`delta_grid.json`, `clock_grid.json`)

* **columns** — a list of `{x, tilt}` per glyph. `x` is the cell's left edge at
  the BOTTOM row; `tilt` is px of x per px of y. A cell is a PARALLELOGRAM:
  horizontal top and bottom, parallel tilted sides, which is what an italic
  7-segment glyph is. One global shear could not express a per-digit lean.
* **separate columns per sign** (delta only; the clock has one set) — `-` is narrower than `+`, so every digit after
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

`+` has a vertical stem through the cell; `-` is only the bar. So the measure is
the **vertical EXTENT of ink in the centre columns** (`stemExtent`, 0.64): a `-`
occupies a thin band, a `+` spans the cell.

Two earlier attempts failed and are worth knowing. Sampling a vertical band
through the middle measures the bar BOTH glyphs share, so it read every sign the
same. Comparing band means above and below the bar is fooled by anything bright
underneath — on capture-card footage `below` read 0.624 for a plain `-` and
every sign inverted while the digits stayed perfect. Extent is what physically
distinguishes them.

---

## 4. Triggering — the freeze, not the colour

Colour alone fires on sandy or yellow scenery behind the clock: **Wii Daisy
Circuit produced 17 candidate windows for 2 real deltas**. A window only counts
once the DECODED clock value repeats (`HUD_FREEZE_FRAMES`, 6). A running clock
changes every frame; a reported time does not.

The tint also pulses, so gaps are bridged (`HUD_WINDOW_GAP`, 45 frames = 1.5 s)
rather than splitting one report into fragments that each fall under the
threshold. Measured on Baby Park, whose ~10 s laps are the tightest spacing in
the game: laps 2-6 fragment with ~0.2 s gaps, but lap 1 has a 1.3 s
interruption, and at 12 frames its pieces never merged.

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

Both readers are calibrated at `/deltagrid` — pick the target (`ghost delta` or
`race clock`). They share one geometry model and one segment table, served to the
calibrator over an API so the overlay is the decoder's own sampling.

| check | result |
|---|---|
| reference frames, both targets | **exact** |
| **recorded lap times vs the result cards, both corpora** | **60/60** |
| **recorded ghost deltas vs the result cards, both corpora** | **60/60** |
| session corpus | every lapTime and delta the cards predict, and no others |

`_delta_harvest.py` selects reference frames using the freeze test and the
player's known lap times, and takes the most legible frame of each window (the
middle often lands in the washed-out phase of the pulse). A clip whose window
count disagrees with the number of predicted deltas is SKIPPED rather than
mapped positionally, since that would file a frame under the wrong lap and sign.

---

## 6. One implementation, not two

Three separate bugs here were the same mistake: a second copy of the logic that
drifted from the first, and each time the COPY was what lied.

- the delta trigger scanned on colour while production used the freeze
- `_hudtimes_check` re-derived the trigger instead of reading what was recorded
- the calibrator decoded at (0,0) while the readers search +/-1, so a correctly
  placed glyph showed as unreadable

The rule this leaves: anything that judges a reader must consume the reader, not
resemble it. The segment table and digit patterns reach the calibrator over an
API for exactly that reason, and the check reads the events the engine wrote.



---

## The counters got the same treatment (2026-07-29)

The clock and the delta were placed by hand here because it beat any threshold
search. The lap and coin counters had never been, and both were still whole-image
correlation. `config/lap_grid.json` and `config/coins_grid.json` now exist,
placed at the same page (targets **lap counter** and **coins**), and
`hudcounters.py` reads them. See README 4c.

Two things that were learned placing them, and would cost time to rediscover:

**These counters draw '1' in the CENTRE**, where the clock draws it on the
right. `detection.sevenSegment` already shipped the two central verticals and no
digit used them, so the calibrator never received them — they could not be drawn
or nudged. A field opts in through a `digits` override in its own grid, and the
comparison runs only over the segments that field's model uses. Counting the
centred pair against the clock would let one stray lit pixel push a good read
past the reject distance.

**The templates are ~77% transparent**, and `Template.corr` already masks on
alpha, so the "whole box" it compares is really its 23% of HUD. A first attempt
at a coin-counter-style diff region built the mask over raw RGB and let the
meaningless bytes under alpha=0 dominate — 74% of the "discriminating" pixels
for the 3-lap family were that, and it scored 33/40 against the shipped 37/40.
Intersecting the alpha masks to fix it leaves nothing: only lit strokes are
opaque, so a pixel lit in "5" is transparent in "6". NCC across digits cannot
work here at all. What does work is the construction `_build_lap_denominator`
already used for 3-vs-7 — brightness of the strokes only one digit lights,
against ON and OFF references.

## And a rule that keeps proving itself

Section 6 of this file says anything judging a reader must CONSUME the reader,
not resemble it. Two more instances, both mine:

- `_lap_counter_check.py` re-implemented the engine's advance loop and forgot to
  advance its own lap counter, scoring the shipped rule at 7/52. It now imports
  `Analyzer._debounced` and drives a real `RunProcessor`.
- The same harness compared fire times against the card while the fires were in
  WALL time and the card is in RACE time, scoring every clip "wrong" by ~1.7 s.
  Both columns now convert through `engine.race_at`.
