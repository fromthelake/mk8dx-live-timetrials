# Result-card geometry — the single place to look

Every region the analyzer reads off the end-screen result card is defined here.
If you are asking "where is the flag / the lap times / the name", the answer is
`card_grid.json` in this folder, and the way to *see* it is:

```bash
python livetrial/tests/_roi_map.py        # draw every ROI on a real still
python livetrial/serve.py --port 8779     # then open http://127.0.0.1:8779/grid
python livetrial/tests/_grid_check.py     # score the grid against the references
```

This file exists because the geometry was wrong three separate times — the icon
slots, then the name strip's left edge, then its right edge — and each time it
was tuned in isolation, in a different file, against a different assumption.

---

## 1. The scenario matrix — what actually varies

Four things, and only four. Everything else about the card is invariant.

| # | varies | values | changes geometry? |
|---|---|---|---|
| 1 | lap count | 3 or 7 | **yes** — card height, row pitch, `bottomDy` |
| 2 | which owner is on top | player or ghost | **no** — the two slots are fixed; only the card colour changes |
| 3 | solo vs ghost race | 1 or 2 cards | **no** — a solo run uses the **top** slot and draws no second card |
| 4 | a new ghost was saved | normal / new-ghost | **yes** — the whole layout shifts up by **30 px** |

Measured over 164 labelled frames (`MK8D Time Trials.coco`), the card box takes
exactly these placements and no others:

```
3-lap   top    552, 133, 677, 221      7-lap   top    552,  62, 677, 292
        bottom 552, 366, 677, 220              bottom 552, 365, 677, 293
```

Plus one frame at `player y=103` **and** `ghost y=336` — both cards up 30 px
together, which is scenario 4. It is a whole-layout offset, not a per-card one:
`layoutOffsetYNewGhost = -30`.

**Owner is not geometry.** Player-on-top occurs in 19 frames and player-on-bottom
in 136, landing on byte-identical boxes. Do not add a case for it. Which owner
sits where is read per frame (yellow card = player); the 3-lap reference frame
happens to have the ghost on top and the 7-lap reference has the player on top,
which is exactly why the calibrator detects it instead of assuming.

**Solo**: 3 labelled frames, all at `552, 62, 677, 292` — the top 7-lap slot.
No 3-lap solo frame exists in the label set, so "solo uses the top slot" is
verified for 7-lap and assumed by symmetry for 3-lap.

---

## 2. Is the edge included?

**Yes.** The card box starts *on* the card's own bright rim, not inside it.
Measured across the labelled boundary:

```
y-1   mean luminance 169.6    (dark outline, outside the card)
y+0   mean luminance 236.8    <-- the labelled edge: the card's rim
y+1   mean luminance 222.5    (card interior)
```

The corners are rounded, so the extreme corner pixels are background. Digit
boxes are the opposite convention — tight on the glyph, no padding.

---

## 3. The regions

All coordinates in `card_grid.json` are **card-relative**: add the card origin.
That is deliberate — one edit moves both owners and both slots, and the only
absolute numbers in the file are the two card origins.

| region | what it is | rule |
|---|---|---|
| `icons.character` | the character portrait | single box |
| `icons.parts` | body / tire / glider | one `x`, one `w`×`h`, one `pitch`; 3 rows |
| `icons.flag` | country flag | single box |
| `text.name` | player card: the CHARACTER name. ghost card: the other player's PROFILE name | single box |
| `text.partName` | the printed body / tire / glider names | same rows as `icons.parts` |
| `text.lapIndex` | the circled lap numbers | one `x`/`w`/`h`/`pitch`; n rows |
| `text.lapTime` | per-lap times | same rows as `lapIndex` |
| `text.totalTime` | the total | single box |
| `digits.lapTime` | per-glyph slots inside each lap time | see below |
| `digits.totalTime` | per-glyph slots inside the total | see below |

### Icon slots are UNIFORM CELLS, not artwork boxes

This distinction cost real time, so it is worth stating plainly. The database
(`detection.boxSizes` / `anchor.offsets`) defines uniform cells — bodies, tires
and gliders are **all 80×50 at the same x**. The COCO labels are tight boxes
around the *drawn artwork*, and a kart is wide, a tire small and round, a glider
flat, so those boxes differ by up to **43 px in width**.

Both are correct; they describe different objects. The matcher needs the
**cell**. Fitting the equal-size rule to artwork boxes produces residuals of
17–20 px in x and looks like a broken rule when nothing is broken.
`/grid`'s "COCO artwork" toggle draws the artwork boxes in magenta so you can
see the art sitting inside the cell.

### Digit slots

Confirmed against the labels with **0.0 px width spread**:

* one height for every glyph in a system
* one width for all numerals, another for `:` and `.`
* slot *N* shares an x across every row of the same system
* **lap times and the total are independent systems** — different font size,
  different slot positions

Pattern is `n:nn.nnn` (8 glyphs). Slot x positions are stored explicitly rather
than derived from a running sum, because the game kerns `:` and `.` tighter than
a numeral cell. `/grid` gives each slot a nudge field plus ←/→ buttons that
shift that slot *and everything after it*, which is what a separator change
actually requires.

---

## 4. Provenance — where each number came from

| numbers | source | why that source |
|---|---|---|
| icon slot sizes and offsets | `database.json → detection` | the game's own uniform cells |
| card boxes | COCO labels, cross-checked over 164 frames | only 5 distinct placements exist |
| lap index / lap time / total time | COCO labels, group-fitted | residuals 0.0–1.0 px |
| digit heights and widths | COCO labels | width spread 0.0 px |
| digit slot x | COCO labels, then hand-nudged in `/grid` | kerning is not a running sum |
| name / part-name strips | measured by hand in `/grid` | no COCO class exists for them |

Reference frames live in `grid_refs/` (`3lap.jpg`, `7lap.jpg`). Both have two
cards and no new-ghost shift.

> The two label sets disagree with each other by 2–5 px on the same card
> (`552,366,677,220` vs `550,363,680,225`) — different annotation passes. Treat
> COCO as a strong starting point, not ground truth. That is why `/grid` exists.

---

## 5. How this file is used at runtime — PROMOTED

`identity.py` reads the icon slots from here. It supersedes two older layers:
the `detection.anchor.offsets` scaling **and** a hand-tuned per-field Y nudge
table (`_SLOT_Y_CAL`), which now collapse into one set of numbers with one
documented source. Set `MK8_CARD_GRID=0` to fall back to the old path.

**The grid does not replace card localisation, only the offsets inside the
card.** The lap-index probe still finds each card every frame — that is what
absorbs capture jitter and the 30 px new-ghost shift for free. The grid's
offsets ride on top, translated by `productionAnchor`, the measured constant
between the two card conventions (production's box is a fixed 227-px
construction, `yp − HEADER`; the grid's 220 is the visually tight card, and the
difference is padding).

Fixed absolute origins were benchmarked too and **rejected**: without per-frame
localisation any jitter mis-anchors them, and they scored worse than the old
path at the tail (min margin 0.0009 vs 0.0014).

### Benchmark that justified the promotion

`tests/_grid_benchmark.py`, 290 icon slots over 58 real cards, scored on the
cross-base margin (headroom to the nearest genuinely different part — a colour
variant of the same base is not a competitor):

| configuration | slots | margin < 0.03 | mean | median | min | p10 |
|---|---|---|---|---|---|---|
| production (old) | 290 | 73 | 0.0895 | 0.0518 | 0.0014 | 0.0097 |
| **grid on production localisation** | 290 | **7** | **0.1263** | **0.0817** | **0.0133** | **0.0360** |
| grid at fixed origins | 290 | 67 | 0.0992 | 0.0728 | 0.0009 | 0.0126 |

Thin slots fell **73 → 7**; the 10th percentile improved **3.7×** and the worst
case **9.5×**. Headroom is the right metric because a slot a few px out still
identifies an easy part — what it loses is the ability to survive a lookalike.

Correctness was unchanged, which is the point: identity 48/48 + 24/24, scenarios
12/12, goldens 42/0, stills re-read, and **154 identity fields across both
corpora compared before/after with 0 changes**. Same answers, far more margin.

## 6. Re-calibrating

1. `python livetrial/serve.py --port 8779` then open `/grid`
2. Pick 3-lap or 7-lap; **assets overlay** on, blend **difference** — it goes
   black where the cut-out and the frame agree, so a 1 px error is visible
3. Nudge with ↑/↓ (Shift = 10). Groups are rule-bound: one `x`, one `w`×`h`,
   one `pitch` generate every row, so rows cannot drift apart
4. **Save**, then `python livetrial/tests/_grid_check.py --mode both`

`_grid_check` scores icon slots through the real matcher (reporting the margin
over the nearest *genuinely different* part — a colour variant of the same base
is benign) and compares digit slots to the labels per slot in pixels.

A healthy grid: every icon margin **≥ 0.05**, every digit slot `|dx| ≤ 1`.
