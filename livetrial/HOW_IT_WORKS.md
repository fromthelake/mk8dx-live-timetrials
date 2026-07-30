# LiveTrial — how it works

Technical walkthrough of the standalone MK8DX time-trial analyzer: the pipeline,
the regions of interest (ROIs), the 7-segment reading, and every detection rule.
Read alongside the code — file/function references are given throughout.

All existing repo code is imported **read-only**; LiveTrial lives entirely in
`livetrial/` and never modifies `src/`, `scripts/`, or the database.

---

## 1. What it does

Turns a **1280×720 MK8DX feed** — a live capture card *or* a recorded video —
into a complete per-run record:

- context: track, cc class (150/200), solo/ghost, 3/7 laps
- event timeline: coin pickups, mushroom uses, laps, win/lose/record banners,
  aborts, restarts
- lap + total times for player **and** ghost (7-segment, lap-sum-verified)
- both loadouts: character / body / tire / glider / flag + name-strip OCR
- outputs: live web dashboard, `report.json` / `report.txt`, `submissions.json`,
  and (live) auto-recorded MP4 clips per run

The **canvas contract** underpins everything: any source is cropped to its
non-black active area and resized to exactly 1280×720, so every ROI coordinate
in this document is absolute on that canvas.

---

## 2. Pipeline at a glance

```
  ┌────────────┐   BGR 1280×720 frame + timestamp (ms)
  │  Capture   │──────────────┐
  │ (watch /   │              │
  │  analyze)  │              ▼
  └────────────┘   ┌────────────────────────┐
                   │  RunProcessor.feed()    │  runner.py — one entry point
                   └───────────┬────────────┘
                               │
             ┌─────────────────┴──────────────────┐
             ▼                                     ▼
   ┌───────────────────┐               ┌──────────────────────┐
   │ Analyzer (engine) │               │  pending result read │
   │ temporal state    │  on finish →  │ (results + identity) │
   │ machine + events  │               │ sampled +2s..20s     │
   └───────────────────┘               └──────────────────────┘
             │                                     │
             ▼                                     ▼
      per-run dict (context, events)      results{player,ghost} + identity
             └──────────────┬──────────────────────┘
                            ▼
              report.json / submissions.json / dashboard
```

- **`analyze.py`** — video file. Reads frames, strides MENU frames ×3 for speed
  (but always runs the pending result reader), feeds `RunProcessor`.
- **`watch.py`** — live capture. ffmpeg pulls the DirectShow device *by name*,
  a reader thread keeps only the newest frame (drop-when-behind), a separate
  media thread does preview + clip recording at a fixed 30 fps clock so the
  stream stays smooth while the pipeline is busy.
  - **Capture at native 1280×720** (`--dshow-size 1280x720`) so `normalize()` is
    a no-op — 1080p would be down-scaled and doubles the per-frame data.
  - **`-rtbufsize 512M`** on the ffmpeg dshow input. The default (~3 MB) overflows
    on the first CPU spike (menu OCR, a result read, the clip encoder) →
    *"real-time buffer too full, frame dropped"* → the capture **dies** *and* the
    brief 3-2-1 countdown is dropped before the analyzer sees it, so the race
    never arms. The large buffer absorbs those stalls; no frame is lost.
  - **Auto-reconnect**: a capture card can glitch mid-session (USB hiccup, HDMI
    resolution change, the Switch sleeping) → ffmpeg exits with a dshow *"I/O
    error"*. `ffmpeg_stream` respawns ffmpeg and keeps going instead of killing
    the watch; a truly-unplugged device fails ~15× and then gives up.
- **`runner.py` → `RunProcessor`** — the shared per-frame pipeline for both.

---

## 3. Template matching fundamentals (`templates.py`)

Almost every detection is **masked normalized correlation** of a small template
against a fixed ROI (the template's `anchor`), with a tiny ±`search`-px local
sweep. Templates come from `database.json`'s `hudTemplates` collection.

- **Masked**: only the template's opaque pixels (alpha > 128) are compared, so
  the transparent surround never counts.
- **Normalized**: both template and crop are mean-centred and unit-normalized,
  so absolute brightness/contrast doesn't matter — only the pattern.
- **`corr(frame, id, search)`** returns the best correlation over the local
  sweep; **`match(...)`** thresholds it; **`best_state(ids, thr, margin)`**
  returns the best candidate that also beats the runner-up by `margin` (else
  `None` → caller keeps its last value).

> **Colour order — RGB, not BGR.** The templates are built in **RGB**, and
> `RunProcessor.feed` converts every incoming frame `BGR → RGB` before matching.
> A diagnostic that reads frames straight from OpenCV (BGR) and calls `corr`
> without converting will get badly depressed scores on colour-heavy templates —
> e.g. the red countdown "3" measured **1.000 in RGB but 0.000 in BGR**. Always
> `cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)` first when scoring frames by hand.

### Discrimination (`_discriminate`)

For state families (coins, laps, mushrooms) the shared chrome (coin icon, flag,
digit frame) dominates a full-template match and makes all members correlate.
So each family template is **re-sampled only on the pixels where the family
members differ** (`diff` region ∩ that member's ON pixels).

**All-or-nothing per family.** A member whose diff region falls under the
60-pixel floor is not re-sampled — and if its siblings *are*, the family is then
scored on **different pixel sets**, which is exactly what `best_state` compares.
That silently inverted the 3-vs-7 lap decision (§4.1c). So if any member cannot
be discriminated, the whole family keeps its full masks and stays internally
consistent.

> Two families can't be solved this way at all and are read separately:
> the **coin counter** (§5.1 — a two-digit 7-segment counter has a *subset*
> trap) and the **lap denominator** (§4.1c — the diff is mostly pixels where one
> member is transparent, so the alpha mask throws the evidence away). Both are
> read as ON/OFF segment tests instead.

---

## 4. Temporal state machine (`engine.py → Analyzer`)

Three states, ported from the validated `tools/timetrial_analyzer.py` (byte-equal
regression on `docs/example_analysis/`).

```
        cup screen resets context
                 │
     ┌───────────▼──────────────────────────────────┐
     │                  MENU                          │
     │  • cc from banner+badge  (cc badge on-screen)  │
     │  • track OCR + solo/ghost from banner (006/007)│
     │  • countdown 3/2/1 ≥ 0.8 ──────────────────┐   │
     └────────────────────────────────────────────┼───┘
                                                  ▼
     ┌──────────────────────────────────────────────┐
     │                 ARMED                          │
     │  • go_signal ≥ 0.75      → RACING              │
     │  • no countdown 1.5s+HUD → RACING (GO dropped) │
     │  • pause hint            → freeze arm timer    │
     │  • 6 s, no cd, no HUD    → abort (vanished)    │
     └────────────────────────────────────────────┬───┘
                                                   ▼
     ┌──────────────────────────────────────────────┐
     │                RACING                          │
     │  read HUD → pause → finish gate → banners →    │
     │  coin/lap/mushroom events → abort → restart    │
     └────────────────────────────────────────────────┘
```

### 4.1 MENU — context capture

Order per frame (`_menu_frame`):

1. **Cup-screen reset**: `menu_button_l` + `menu_button_r` both match → context
   (track/cc/mode) is wiped. This is the only place the track can change.
2. **cc class** via `_confirm_screen_cc` = agreement of the **cc banner + cc
   badge** with a winner margin. The badge (the on-screen 150↔200 switch) is the
   reliable source and is present in the normal flow.
   *Why not the cc-toggle hint template?* It's right-aligned and shifts with the
   hint count — measured max 0.375 on live captures.
   *Why not banner alone?* The red 200cc banner mis-matches on transition frames
   (150-banner −0.55 / 200-banner 0.72 on Baby Park menus) → it would flip a 150
   run to 200. Regression-proven, so the badge stays in the cc decision.
3. **Track OCR + solo/ghost** run behind `_menu_cc` = the **banner alone**
   (006 blue = 150cc, 007 red = 200cc). The banner (track-name bar) is on **both**
   the cc-confirm screen *and* the ghost menu (where the cc badge disappears), so
   this reads the track on both. The banner is **not** used for cc (see above) —
   only to gate the track read.
   - **Cup-picker guard**: the cup-SELECT banner (005, "Paddenstoelbeker" = the
     *cup* name) sits at the **same position** as the cc track banners and
     cross-matches them at ~0.86 — so on the track-picker the cup label would be
     OCR'd and fuzzy-matched to a track (Mushroom Cup → Wii Mushroom Gorge). Guard:
     `_menu_cc` returns `None` (no read) whenever `menu_banner_cup_select` (005) is
     the stronger match. On the picker 005 wins (0.88–0.92 vs 006 0.85–0.87); on
     the real confirm/ghost screen the cc banner wins (006 0.96–1.00 vs 005 0.70),
     so the ghost-menu read stays intact.
   - **Track OCR** (`_save_ocr_zones`): reads the bottom name bar, ROI **x 310–838,
     y 651**, wide enough to include the console prefix block (`SNES │ Bowser
     Castle 3`, `3DS │ Rosalina's Ice World`) because the database names carry the
     prefix. Rate-limited (700 ms, max 20 reads). **Quality race**: a read only
     replaces the stored name at an equal-or-better fuzzy ratio, ties resolve to
     the latest read (the track actually confirmed); empty reads cost no retry;
     trackId accepted at ratio ≥ 0.70.
   - **solo/ghost**: argmax of the highlighted option-row template at two anchors,
     with a 0.02 margin (both rows can clear 0.7 at once).
4. **Arm**: **any** countdown digit (`countdown_3`/`_2`/`_1`) ≥ 0.8 → `_arm`.
   *Why not just "3"?* The live real-time pipeline can drop the brief "3" (~1 s)
   in the load→race transition, so keying arm on "3" alone silently misses races;
   "2"/"1" are equally valid start evidence (measured 0.975 on a live "2") and the
   race clock still starts on the GO signal, not on the digit.

**Time-trial gate.** A Grand Prix / VS start shows the *same countdown* —
measured on a real GP start (`2026-07-21 14-11-31.mp4`, t≈348 s):
`countdown_1` peaks at **0.95**, far above the 0.8 arm threshold. What keeps
that race out is the HUD corroboration: GP has no 3-mushroom stack and its coin
counter reads only **0.49** against `coins_00`, so it cannot reach 2 of 3. That
is one measurement away from arming, though, so arming *also* requires one
time-trial-exclusive signal: the **3-mushroom stack** (`mushrooms_3` ≥ 0.7)
**or** a known `ctx.mode` (the solo/ghost setup screen was seen). A clip that
starts *at* the countdown has no context, so the mushroom stack alone carries
it — verified on the corpus clips that begin mid-start.

The GP race in that clip is the reference case for "noise that must not become
a record": 72.7 s of live race HUD that is correctly never tracked.

`_arm` corroborates the digit with the race-start HUD, tolerating one miss:
**≥ 2 of the 3** anchors (`coins_00`, `mushrooms_3`, `slot_ring`) ≥ 0.7 — the
coin/lap icons animate in during the countdown and often sit just under threshold
on the exact digit frame (measured `coins_00` 0.66 on a clean live "2"), so
requiring **all** of them made arming as fragile as the single-"3" trigger. The
giant central countdown digit is already highly specific, so 2-of-3 is decisive.
### 4.1c The 3-vs-7 lap decision — four layers

`lapCount` picks the entire result-screen workflow (race3 vs race7), so getting
it wrong costs the times. It is decided, in order of authority:

1. **The counter's denominator** (`TemplateDb.read_lap_count`) at arm time — an
   ON/OFF **segment test**, not a correlation (see below).
2. **A high-confidence track** (fuzzy ratio ≥ 0.9) via `sevenLapTrackIds` —
   Baby Park is the only 7-lap course, so a known track answers it outright.
3. **An early in-race re-check** — the arm frame catches the counter animating
   in, so the same test is re-run at ~2 Hz over the first 10 s (while still on
   lap 1) and corrects the decision on 3 agreeing reads (`lapCountCorrected:
   in_race`).
4. **The result-screen sidebar** at the finish — when `sidebar_laps_3/7` clears
   its gate it does so at 0.96–0.99 against ≤ 0.15 for the other variant
   (12-cell fixture measurement), so it overrules everything before the result
   reader runs (`lapCountCorrected: sidebar`). The runner's alt-lap-count retry
   after 6 s remains the last net.

**Why the counter can't be read by correlation.** `hud_lap3_1` and `hud_lap7_1`
are the same 134×53 image apart from one digit:

- On **full masks** the shared chrome dominates: measured margin 0.001–0.002 —
  the right answer, but far inside the noise.
- `_discriminate`'s diff-region fix *cannot* rescue this pair. The diff is
  mostly pixels where "3" has ink and "7" is **transparent**, and those are
  dropped by lap7_1's own alpha mask — leaving it **28** usable pixels, under
  the 60-pixel floor. So lap7_1 silently kept a different, larger, chrome-heavy
  mask while lap3_1 was resampled onto 146 discriminative pixels, and the two
  were scored on **non-comparable pixel sets**. Measured on clear "1/3"
  footage: lap7 won **40/40 frames** — a constant "7" predictor. This is what
  the "the counter can lie on live captures" note was really describing.

**The segment test instead.** Take the pixels lit in "3" but not in "7", and
ask whether the *frame* is lit there, normalised against the always-lit shared
strokes (ON reference) and the counter background (OFF reference) — the same
idea as the coin last-digit reader, and illumination-invariant. Alignment picks
the offset with the strongest ON/OFF contrast, so it does not depend on the
answer. Calibrated on **800 samples from 10 runs across 5 clips**:

| truth | median | p5 | p95 |
|---|---|---|---|
| 3 laps | 0.868 | 0.835 | 0.887 |
| 7 laps | 0.421 | 0.306 | 0.559 |

Dead band **0.65–0.75** sits in the gap; outside it the read is confident,
inside it `None` is returned and the caller keeps what it had.

### 4.1b ARMED — the race actually starting

`go_signal` ≥ 0.75 is the primary gate and sets the race clock. Two things sit
around it:

- **Pause during the 3-2-1** freezes the arm deadline (it is legal, and the
  overlay hides the countdown — this used to abort the run and record the
  resumed race as a *second* run).
- **GO fallback.** GO is a single ~1 s language-variant template; a dropped
  frame used to cost the entire run (RACING is reachable only through that one
  gate, so the run aborted 6 s later as `countdown_vanished` while the player
  was racing). If the countdown has been gone **1.5 s** and ≥ 2 race-start HUD
  anchors are up, the race starts anyway, flagged `goEstimated`.
  *Calibration (14-clip corpus, in-race clock as ground truth):* the countdown
  digits drop below threshold **409–639 ms before** the real start, and the GO
  template first matches **666–800 ms after that** — i.e. GO itself is
  **161–273 ms late**. A shorter fallback delay therefore pre-empts a perfectly
  good GO and back-dates every event; 1.5 s clears the measured maximum ~2×.
  The recovered start is dated from the **in-race clock** (`ms − clock`), which
  is exact; only if the ms digits are motion-blurred does it fall back to
  `countdown-gone + 470 ms` (the measured median offset).

### 4.2 RACING — in-race events (`_racing_frame`, in strict order)

1. **Read the HUD** — coins / lap counter / item ring. These are the cheap
   per-frame reads *and* the definition of "the race is on screen"
   (`hud_alive`), so everything below keys off them.
2. **Pause** — checked only while `hud_alive` is False (a paused frame has no
   race HUD by definition). A confident hint-bar hit (≥ 0.8) freezes the frame
   and arms a 1.5 s hysteresis hold; see §4.3.
3. **Finish gate** — see §6.
4. **Banners** (won / lost / new_record) ≥ 0.75, 2-frame debounce, once each.
5. **Coins** — see §5.1.
6. **Laps** — only the current + *next* lap template are checked (strict +1
   prior); next ≥ 0.66 with a 3-frame debounce advances the lap.
7. **Mushrooms** — use-triggers ≥ 0.8 (2 frames); count states ≥ 0.78 (only
   decreasing); last mushroom via **ring-exit** (ring lost > 350 ms) — but only
   while the rest of the HUD is alive: at the finish and in any dropout the
   ring disappears because the *whole* HUD does, which fired a phantom "last
   mushroom used" on every run that ended holding one.
8. **Abort checks** (last) — the race is never abandoned on a detection gap
   alone:
   - HUD gone past its budget (**6 s**, 10 s after a finish banner, 25 s after
     a new-record banner — the celebration is long) *and* a finish banner was
     seen → `result_skipped`, and the run is still handed to the result reader
     (§7); a lap-sum-closing read promotes it back to **finished** with
     `finishGateMissed` for provenance.
   - No banner → abort only on **positive menu evidence** (`_menu_evidence`:
     cup banner, L+R bumpers, character select, vehicle select, or the
     single-player mode select — every screen a race can be quit to), and only
     when that evidence **holds for 3 consecutive frames**. A mere HUD dropout
     leaves the run **racing**; leaving RACING here without closing the run
     orphaned it (untracked race, no finish, times lost).

     *Cross-match measurement (6150 frames that are definitely racing, from the
     clip corpus — max correlation per template):*

     | template | max on race frames |
     |---|---|
     | `menu_timetrial_mode_selected` | **0.915** |
     | `menu_banner_cup_select` | **0.865** |
     | `menu_option_row_selected` (ghost anchor) | 0.732 |
     | `menu_timetrial_mode_icon` | 0.662 |
     | `vehicleselect_details_hint` / `_frame` | 0.402 / 0.175 |
     | `menu_button_l` / `_r` | 0.392 / 0.311 |
     | `charselect_roster_top6` | 0.202 |

     Two of them clear the 0.8 gate on scenery, so neither is trusted alone:
     mode-select requires the **icon as well** (0.662 max, nowhere near the
     gate), and the debounce above kills transient peaks — a real menu screen
     stays up for seconds.
   - Nothing recognisable for **120 s** → `lost_track` (console off, capture
     unplugged) so a zombie run can't live for ever.
   - Menu-gate: L+R bumpers, or a 3-frame confirm screen at thr 0.8 **plus the
     solo/ghost option row ≥ 0.8** — the cc banner+badge alone cross-matches
     themed scenery on exactly the dark stretches where the HUD anchors also
     drop, so the row (which exists only on the real track-confirm screen) is
     required as corroboration. The row gate is 0.8, not the 0.7 the menu
     reader uses, because the row itself peaks at 0.732 on race scenery and
     sits at ~0.90 on the real screen.
   - A fresh countdown ≥ 0.85 → restart (closes the current run aborted,
     re-arms). Any of 3/2/1 counts, as at arm time; for 2/1 the coin counter
     must also read a fresh `00`, which pins the digit to a real race start.

**Debounces are time-bounded.** `_debounced` is only called on frames where a
candidate matched, so a plain counter never reset in between and two isolated
noise frames *minutes* apart satisfied a "2-frame" debounce. Sightings must now
fall within **400 ms** of each other (≈ 3 frames at a live-degraded 12 fps).
This matters most for banners: a false banner silently switches the abort
budget from "menu evidence required" to "close after 10 s of HUD loss".

### 4.3 Pause (`pause.hintStates` 052/053/054)

Pausing mid-run is legal — the player resumes and the **same** run continues.
The pause overlay covers the race HUD, which would otherwise read as HUD-loss
and close the run as "returned to the menus". The hint bar is icon-only and
language-independent and never shows during racing. Measured on a real 16 s
paused run: it sits at 0.948 throughout and only dips below 0.8 during the
~1-frame fade-in and ~4-frame (~130 ms) fade-out — exactly the frames where the
HUD is *also* gone, which is why the hold exists. It is dropped the instant the
real HUD returns and lapses on its own, so a genuine quit still aborts.

---

## 5. Reading the coin counter (§5.1) — the 7-segment story

The coin counter is a **coin icon + two 7-segment digits** ("00".."10"),
ROI anchored at **x 39, y 643, 114×54**.

**The subset trap.** In 7-segment, "7" is a *subset* of "3" (every segment of 7
is also lit in 3). Matching the whole counter, coins_07 scored 0.955 vs coins_03
0.951 on a "03" frame → within margin → dropped → **a whole lap of coin 3 was
never detected**. This is not a debounce or crop bug; raw correlation saw "3"
clearly (0.94), but the discriminative match couldn't separate them.

**The fix (last-digit reader, `read_coins` + `_build_coin_last_digit`).** Read
**only the last digit** — columns **78–101** within the counter (`LAST_DIGIT_COLS`).
Dropping the shared icon + leading "0" makes the digit difference dominant, and
the diff-region is sampled across all members so a subset digit is penalised for
the segments it lacks that the frame shows. Result margin ≈ **0.2** (vs 0.09 for
the whole counter). No tie-breaker or hysteresis needed.

- **10 is orange.** The "10" last digit is an orange "0" (hue ≈ 20, sat ≈ 218)
  vs the white "0" of value 0 (sat ≈ 10). coins_10 is included as the 11th
  last-digit template, so the **RGB correlation separates them by colour** — no
  separate colour heuristic (an early one false-triggered on the dark-red counter
  background).
- `read_coins(thr=0.72, margin=0.06)` returns the value or `None`.
- Emitted with a **time-based debounce** of 130 ms (`_debounced_ms`): a value must
  hold 130 ms of wall/stream time, not N frames — under live fps drops N frames
  stretch to 400 ms+ and quick pickups were missed. Gaps don't reset the timer;
  only a *different* candidate does. The value can go up **and** down (real coin
  losses are captured).

Result on the reference video: monotone `0→1→…→10` on every run, zero
oscillation or false positives.

---

## 6. Finish detection (`_racing_frame` + lap-index evidence)

Two independent signals:

1. **Sidebar gate** — the result card's lap-list sidebar (`sidebar_laps_3/7`),
   ≥ 0.72, search 2, 2-frame debounce. Primary and validated.
2. **Lap-index circles** (`config/lapindex/`) — the circled "①" on the result
   card, a second, independent signal used **only while the race HUD is already
   gone** (a result screen is plausible), so it costs nothing during racing. If
   the sidebar misses but the max lap-index correlation ≥ 0.80, the finish still
   fires. Templates are crops from the RF-DETR lap-index dataset
   (`data/mk8dtt_rfdetr_lapindex_owner_split_16class_coco_candidate`); the "1"
   circle sits at a rock-stable **x = 1018**. Calibration: result screens 0.95+,
   race/menu ≤ 0.48 → threshold 0.80.

On finish: the banners on that frame are recorded, the run is closed, and the
**pending result reader** (§7) starts.

---

## 7. Result-screen reading (`results.py`)

Reuses the production `WorkflowOcrEngine` (read-only) with the proven 4-node
capture-card workflows (`FixedMK8Grid` + `SevenSegmentOCRProbe`), chosen per lap
count (race3 / race7).

**Slot-machine animation + per-owner merge.** Digits roll for ~2–5 s after
finish, so sampling runs from **+2 s to ~20 s** (`READ_DELAY_MS`, `READ_BUDGET_MS`),
and a read is **accepted only on an exact lap sum** (`sum(laps) == total`) per
owner. Player and ghost settle/fade at different moments, so reads **merge per
owner**; a lap-sum-closed owner is final. Phantom-ghost rule: no ghost fields →
no ghost result.

**Grid y-shift — where the card physically sits.** The FixedMK8Grid anchors are
baked for one card position (`offset_y −30`, the "new ghost" footer). Other
positions are realigned by shifting the frame:

- **Primary — lap-index probe (`_LapIndexProbe`).** Find the **player's** lap-1
  circle (yellow-card background) and compute the shift **directly**:
  `shift = Y_EXPECTED − y_found`, with `Y_EXPECTED = {3: 208, 7: 392}`. The
  **ghost** circle (grey background) distinguishes solo (< 0.8) from two-card.
  Calibrated on 3 verified frames: race3 two-card y=208 (shift 0), race7 two-card
  y=424 (shift −32), race7 **solo** y=88 (shift +304 — the solo card sits in the
  top slot). One read, no sweep.
- **Fallback — candidate sweep** `Y_SHIFT_CANDIDATES = {3:(0,30,236), 7:(0,-32,304)}`
  when the circle isn't clean yet (mid-animation); the lap sum decides.

`time_to_ms` parses `"1:26.950"` → ms; misreads (`"?"`, bad format) → `None`.

---

## 8. Identity reading (`identity.py`)

Runs on frames where the owner's **time read closed** (settled by definition),
with per-field best-score consensus across a few frames.

### 8.0 Scoring: colour inside the cut-out, aligned PER CANDIDATE

The core match is `1 − mean|ΔRGB|` over the reference's **opaque (alpha) pixels
only** — the icon's cut-out — so the card background never counts. The query is
brightness-aligned first, and *how* that alignment is computed turned out to
matter more than the metric itself.

**The pooled-gain bug (fixed).** The old code computed ONE gain for the whole
candidate pool: the mean of every candidate template divided by the mean of the
**whole crop** — card background included. On a real card that breaks twice
over:

- the crop mean is dominated by the card, not the icon. On the bright yellow
  player card the gain hit its 0.6 floor and darkened the icon ~37%, so it no
  longer matched its own template. Measured on a real Peach card: the true body
  (Koopa Clown) fell to **rank 11** and Master Cycle won at 0.814; the same crop
  with no gain ranks Koopa Clown **#1 at 0.797**. A Funky Monster tyre went the
  same way (rank 5, Ancient won).
- the pooled reference mean depends on **which other candidates are in the
  pool**, so a candidate's score moved when unrelated ones were added or
  removed — measured rank 11 pool-wide vs rank 1 on the character-conditioned
  subset for the *same crop*. A scoring function must not do that.

Gain is now computed **per candidate, inside that candidate's own cut-out on
both sides** (`_per_template_gains`). That is what `_char_achromatic_rerank`
(King Boo) and `_tire_button_rescue` (Button tyre) were already doing by hand as
after-the-fact rescues — doing it in the scorer removes the reason they existed.
Pool-wide self-audit, before → after:

| group | clean | washed |
|---|---|---|
| characters | 79/79 → 79/79 | 79/79 → 79/79 |
| bodies | 223/254 → **245/254** | 211/254 → **242/254** |
| tires | 22/22 → 22/22 | 21/22 → **22/22** |
| gliders | 56/62 → **62/62** | 55/62 → **60/62** |
| flags (whole-box) | 103/110 → **109/110** | 101/110 → **107/110** |

Cross-base misranks went to **0**, and the 12-cell labelled fixtures stayed at
48/48 player + 24/24 ghost.

### 8.0-golden Golden templates: references captured from THIS capture card

Everything the matcher compensates for — brightness gain, colour washes,
lookalike rescues — exists because the reference and the query come from
**different renderers**: the Clean Assets icons are authored art resized into a
detection box, not the pixels the Switch draws. On fixed hardware that gap is
avoidable: capture the icon as the game actually drew it, at the exact slot
size, and matching becomes near-exact instead of approximate.

`livetrial/config/golden/<group>/<part>__<laps>lap__<card>.png` — RGBA, where
RGB is the captured icon and **A is a capture-derived cut-out**. Two properties
make a golden more than a screenshot:

1. **The alpha is recovered where recovery works.** §8.0-shape shows the query
   cut-out is clean on the opaque *player* card (IoU 0.929) and useless through
   a *translucent* ghost card (rank #218). So the cut-out is derived once from a
   player-card capture and reused for that part on both card types — the alpha
   shape finally doing real work. If the recovered shape disagrees with the
   database silhouette (IoU < 0.55) the pixels are kept and the database shape
   is borrowed instead; the harvester and the audit apply the same gate, so a
   harvest can never write something the audit would reject.
2. **It is harvested from a temporal median**, so the moving scene behind a
   translucent card has already been cancelled (§8.0a).

**Nothing is harvested on the matcher's own say-so.** `tests/_golden_harvest.py`
stores a crop only when the card's *printed* name agrees with the icon read
(OCR ≥ 0.80; ≥ 0.85 for the character name strip). Keyed per card type and lap
layout, because a ghost card's translucency and a 7-lap card's slot size both
change the pixels.

**Two gates, both must pass** — that is the point of the design:

| gate | what it proves | command |
|---|---|---|
| `tests/_golden_audit.py` | the captured **assets** are sound: each golden matches itself, out-scores every other golden by ≥ 0.02, still identifies as its own part through the production matcher against the whole Clean Assets pool, and has a sane cut-out | `python livetrial/tests/_golden_audit.py` |
| `tests/_identity_card_audit.py` | the library is right on **real frames**: every read still agrees with the card's printed names | `python livetrial/tests/_identity_card_audit.py runs/_corpus` |

In production `identity._read_card` tries the golden first; a confident hit
(≥ 0.90, clear of the runner-up by 0.03) settles the slot outright and none of
the generic compensations get a chance to be wrong. Anything less falls through
to the normal path, so an empty or partial library simply changes nothing.

### 8.0-shape Why the alpha cut-out is not scored (measured, not assumed)

The reference PNGs are **cut-outs** — a Mario silhouette is not a Yoshi
silhouette — and the colour score only samples *inside* each candidate's own
alpha, so the shape itself is never evidence. That is a real gap, and it was
implemented and measured (`SHAPE_WEIGHT`, `_query_cutout`, `_shape_scores`,
`_edge_scores`). It is **off by default** because the query has no alpha: it
must be recovered from the frame, and that only works on an opaque card.

| card | recovered cut-out | true mask | IoU with truth | rank |
|---|---|---|---|---|
| player (opaque yellow) | 2112 px | 1974 px | **0.929** | **#1** |
| ghost (**translucent**) | **2380 px** | 1582 px | 0.362 | **#218** |

Through a translucent card, "differs from the card colour" also catches the race
scene showing through, so the recovered cut-out over-segments ~50% and the IoU
starts rewarding whichever mask happens to be the right size. End-to-end:

| configuration | real-frame labels | bodies | tires | gliders |
|---|---|---|---|---|
| shape off | **87/87** | **245/254** | **22/22** | **62/62** |
| 30 % blend | 86/87 (Buggybud → GLA) | — | — | — |
| tie-break only | 87/87 | 230/254 | 21/22 + cross-base misrank | 59/62 |

**This is not a dead end.** With *golden* templates captured from the capture
card itself — same renderer, same scale, card blend included — nothing has to be
recovered: the shape is exact and falls out of the pixel comparison for free.
That is the way to use the cut-out, and it needs a harvesting step, not a
scoring tweak. The code stays in place, disabled, so the measurement is not
re-litigated; `MK8_SHAPE_WEIGHT` re-enables it for experiments.

### 8.0-names The name strip: geometry first, then vote

The card's top row holds a name — and which name depends on the owner. The
**player** card prints the CHARACTER name; the **ghost** card prints the other
player's PROFILE name. That asymmetry drives everything below.

**The bug was the crop, not the pixels.** The strip was `11%..58%` of the card
width. Measured against the card, the icon ends at 10%, the name starts at ~10%,
the flag begins at 57%. So 11% sliced through the first glyph — `Isabelle` read
as `sahelle`, and every staff ghost's `Nin★` read as `Vin★` — while 58% ran past
the card into the racetrack. The ghost card is *translucent*, so a trackside
billboard landed inside the crop and `Nin★Sophia` came back as
`Vin;~Sophia GOLDENW`. Moving to `9%..50%` takes exact player-name reads from
**1/27 to 21/27** across every end-screen still, and trackside junk from 1/27 to 0.

> **Thresholding was tried and rejected, with numbers.** The obvious next step is
> to binarise, and the glyph colours were measured to do it properly (ghost font
> `[234,235,230]`, sd 8.5 across 27 strips; the yellow player card `[99,252,239]`)
> — the text is *neutral* and the distractors are *chromatic*, which is a clean
> discriminator. It still loses: that mask scored **15/27** against raw pixels'
> **21/27**, inventing errors like `Yashi` and `Bawse`. easyocr is a CNN over
> natural images, so the anti-aliased sub-pixel edges a binary image destroys are
> exactly what it reads. A plain 2× upsample is the only preprocessing that pays.
> On the *old* crop no variant reached 0.75 — you cannot filter back a pixel that
> was never in the frame.

**Then let the frames vote.** The old rule was `max(names, key=len)` — longest
read wins — which rewards precisely this field's failure mode, since contaminated
reads are *longer*. `merge_identity` now accumulates per-frame candidates and
`_vote_name` takes the majority, breaking ties by **medoid**: the candidate most
similar to all the others. OCR noise scatters in different places on different
frames, so the central reading is the one the frames agree about, and an outlier
carrying junk is far from all of them.

**Both names then snap to a closed vocabulary.**

- *Player* — it is a character name, so it is redundant with the icon, which is
  the stronger reader (79/79, 0 cross-base misranks; real cards score margin
  0.066–0.104, while the strip garbles ~70% of the time). It therefore no longer
  overrules a confident icon; it **confirms** it (`name_strip_confirms`), may
  overrule only an undecided one (margin < 0.04), and a genuine disagreement is
  recorded (`name_strip_conflict`) instead of silently resolved. The displayed
  name becomes the canonical spelling, so `Drv Bowser` shows as `Dry Bowser`.
- *Ghost* — free text, except when it is a **staff ghost**, whose 31 names the
  database already holds in canonical `Nin★X` form. The star has no stable OCR
  (it came back as a space, `k`, `^` and `'` on real cards), so rather than grow
  a regex per glyph the whole string is matched against that set. Measured, the
  correct staff name wins by 0.111–0.363 while real human names (`Volkert`,
  `Bas`, `BAwSer`) top out at 0.353 — far under the gate, so a human ghost is
  never rewritten into a staff one.

**Console language (`switchLanguage`).** The card prints in the *Switch's*
language and the database carries 14 locales, so with no hint the vocabulary is
668 strings, **232** of which sit within the fuzzy gate of a name belonging to a
different character (`aldeana`/`aldeano`, `bewohner`/`bewohnerin`, the whole
Birdo colour set — pairs where the text is near-identical and the icon is
definitive). Naming the language collapses that to 109 strings and 43 collisions
(76/25 for Dutch alone). It is a *preference, not a filter*: a confident hit in
the preferred locales wins, anything else falls back to the full pool, so a wrong
or unset value can never make a name unreadable.

> Note where this lives. Language helps the **lookup**, not the **pixels** —
> measured, adding `nl` alongside `en` in easyocr made character-name reads
> *worse* (21/27 → 18/27), because a second language model competes on the same
> glyphs. The setting is applied to the vocabulary only; easyocr stays on `en`.

End to end through the shipped reader: **27/27** player names now match a locale
spelling of the character the icon read, and every staff ghost resolves to its
canonical name. Covered by `tests/test_names.py` (logic, no easyocr) and
`tests/_endscreen_check.py` (pixels, real stills).

### 8.0a The input, not the matcher: temporal median stacking

A capture card is deterministic — but the result cards are **translucent**, and
the race scene keeps moving behind them. Measured on settled result screens
(same slot, 13–18 consecutive sampled frames):

| card | per-pixel std across frames | frames where the true part wins | margin |
|---|---|---|---|
| player card, static backdrop | **0.97** — the same image every frame | 13/13 | +0.101 constant |
| card over a moving camera | **34–39** | **15/18** | +0.120 … **−0.191** |
| median stack of those frames | — | **6/6 cases** | +0.075 … +0.116 |

So the per-frame reads are not noisy because of the capture — they are noisy
because ~⅙ of the frames genuinely show a different image behind a
semi-transparent card. The icon is the only thing in the slot that does NOT
move, so a per-pixel **median** over the frames the reader already visits
cancels the scene and leaves the icon. `runner._pending_step` stacks the card
band (`STACK_BAND`, both cards) over up to 7 samples and runs identity on that;
57 ms per stack, and only on the result screen. The evidence crop saved for the
dashboard is the stacked image — what the matcher actually saw.

### 8.0b Flags: colour POSITION, not per-pixel colour

Flags are a rectangle, so there is no silhouette to help — and per-pixel |ΔRGB|
punishes exactly the flags that carry the most information. On a 50×32 crop the
Union Jack's diagonals are high-frequency, so a sub-pixel misalignment lands red
on white and the error explodes, while a **flat** flag stays cheap everywhere.
Measured on a real card (`timetrials_tests.mp4`, ghost "Nin★Chris"): Morocco won
at 0.737 with the true `country.gb` ranked **40th at 0.658**.

`_flag_grid_rerank` therefore re-scores the whole pool on a coarse 4×6 grid of
masked mean colours — *where* the colours sit, which ignores sub-pixel shift —
and flips only when it beats the whole-box winner decisively (≥ 0.03). On that
frame: `gb` 0.890 vs Morocco 0.759. It used to run only on pale flags, which is
why it never saw this one. The player's Netherlands flag on the same frame has
the grid agreeing with the whole box (0.934, top-1), so nothing flips.

> The synthetic flag audit was **green before and after** this fix (110/110): it
> composites references perfectly aligned, so it structurally cannot reproduce a
> sub-pixel-misalignment failure. Real frames are the only place it shows.

**Reading the audit's margins.** The audit reports a margin per flag, and for a
while it took that margin from the whole box — which is an *intermediate*, not
the decision, and it produced a claim that made no sense on inspection: "United
States beats Portugal by 0.0116", two flags with nothing in common.

The whole box is exactly where a high-frequency flag does worst. The US is 13
stripes into 36 px (~2.7 px each) plus 50 stars, so it self-matches at **0.796**
— and once the true flag scores that badly, every flat flag in the pool sits at
the same distance behind it: Portugal 0.7943, Zambia 0.7842, Albania 0.7827,
Morocco 0.7779, all inside 0.02. Portugal was not a lookalike, it was
alphabetically-arbitrary noise at the top of a degenerate ranking.

On the grid the US scores **0.942 and Portugal 0.745**, and Portugal is not even
the runner-up — **Malaysia** is (0.898), which is the flag that genuinely
resembles it: red-and-white stripes with a blue canton.

So a pair counts as confusable only when it is close on **both** scores against
the **same** runner-up. Under that rule exactly one pair qualifies (Nicaragua /
El Salvador, grid margin 0.0103 — the blue-white-blue triband family, which also
holds Honduras and Argentina). Flags that are merely weak on the whole box are
reported separately, because "this flag is poorly served by a metric that does
not decide it" is a different fact from "these two flags look alike".

**Localisation — the FIXED grid, not a search.** A capture card from the Switch
has fixed geometry; only 4 things vary: physical slot (top/bottom), lap count,
solo vs ghost, and the 30 px bottom-text offset (see
`docs/capture_card_grid_templates.md`). So identity uses the **same lap-index
probe as the times**: each owner's lap-1 circle (player = yellow card bg, ghost
= grey) gives `y1 = yp − HEADER` (`HEADER = {3:78, 7:59}`), fixed height
(`{3:227, 7:298}`) and fixed x (549…1232). The 30 px offset needs no special
case — `yp` moves with it. `find_player_card` (yellow HSV mask) is a **fallback
only**: on Baby Park with the player on top, the mask bled into the yellow track
background and stretched the box 90 px too wide, misplacing every slot (Toad
read as Wiggler). The fixed grid removes that failure mode entirely.

Steps (`_read_card`), on the fixed box:

1. **Register the card** (`register_card`) — sub-pixel dx/dy/sx/sy from the digit
   strips, correcting any residual.
3. **Deploy slot boxes** (`deploy_slot_boxes`) — character / kart / wheel / glider
   / flag ROIs within the registered card.
4. **Character first** (it conditions body/glider colour variants), then the rest.
   - **Per-(lap × slot × field) Y calibration** (`_SLOT_Y_CAL`): the fixed capture
     card renders the top/bottom cards on slightly different sub-pixel grids, so the
     DB deploy offsets land a few px off per slot. The nominal box is nudged by the
     measured optimum, then **trusted** — a plain ±1 px internal search instead of
     the old ±2 px start-offset grid (which maximised score over 25 offsets and, on
     razor-thin lookalikes, found the offset where the WRONG candidate peaked).
   - **Lookalike tie-breaks** on the calibrated box: `_char_achromatic_rerank`
     recovers a bright chromatic character (King Boo) that a colourless one (Metal
     Mario) beats only via pooled gain normalisation; `_tire_disambiguate` re-scores
     near-tie tires (Monster/Slim/Ancient/Triforce) on their discriminative hub.
   - **Name strip** (`_read_name_strip`): player card strip = the **character
     name** (authoritative override at fuzzy ≥ 0.78 — it beats a lookalike icon
     in the merge); ghost strip = the **user name** ("Nin★Chris"; the Nintendo
     star OCRs as ~/*/# and is normalized to ★).
   - **Flag** — a **no-nationality guard**: a profile without a flag leaves the
     slot as flat card colour. The guard measures **per-channel spatial std**
     (not `crop.std()`, which a saturated flat colour fooled) — real flags score
     std 84–89, an empty/mis-cropped slot ≤ 25, so a **threshold of 50** in that
     gap yields no flag when there is none.
5. **Merge** (`merge_identity`): per field, highest score wins — **except** a
   name-strip override is authoritative and always wins.

---

## 9. Live race clock (`clock.py`) — the italic 7-segment

The running in-race timer (anchor **1035, 39, 236×48**) is a slightly **italic**
7-seg font. Shear measured on the template's own '0' glyphs (−0.138 px/px);
segment boxes from `detection.sevenSegment` are mapped into each glyph cell with
that shear. The '1' is the classic right-side pattern. Motion-blurred fast ms
digits return `None` — the live panel shows the last good read. **Display aid
only; nothing downstream depends on it.**

---

### 9.1 In-race lap time and ghost delta (`hudtimes.py`)

At every non-final lap crossing the clock FREEZES on that lap's time in yellow,
and in a ghost race the signed gap appears centre-screen — both for ~3 s. Both
are now recorded as `lapTime` and `delta` events.

Full reference, including the geometry model and every measured constant:
**[`config/HUD_TIMES.md`](config/HUD_TIMES.md)**. Calibrate at `/deltagrid`.

The three things worth knowing here:

- **Digits, not templates.** The delta templates (042-045) are mostly
  transparent, so masked correlation scores 0.87 on EMPTY SCENERY and 0.93 on a
  real delta — it cannot discriminate. They serve only as the geometry source,
  the way `041_timer_clock_zero` does for the clock.
- **The trigger is the freeze, not the colour.** Colour alone fires on sandy
  scenery behind the clock (17 candidate windows for 2 real deltas on Wii Daisy
  Circuit), so a window counts only once the decoded value repeats. A running
  clock changes every frame; a reported time does not.
- **The engine feeds RGB.** `runner.py` converts before `Analyzer.feed`; a frame
  read straight from cv2 is BGR. Reading the channels the wrong way round
  inverts the yellow test, and it then fires on roughly one frame in a thousand
  — which looks exactly like a control-flow bug and is not one.

These are ENTERTAINMENT-GRADE. The result screen stays the only source of record
for accepted times; nothing here feeds a run's lap or total times. What it adds
is live splits during a race, and a gap reading when a ghost card turns out
unreadable.

## 10. Recording & clips (`watch.py`)

- **Auto-clip per run**: recording starts on ARM/RACING with a **~15 s pre-roll**
  (a JPEG ring buffer flushed into the encoder), runs through the result read
  +2.5 s tail. Filenames `clip_HHMMSS_runNN.mp4`. The clip is **cut when a new
  run starts**, even mid-tail: a restart goes RACING → ARMED with no gap at all,
  so without the cut the second run was recorded into the first run's file,
  still carrying the first run's number, and had no clip of its own.
- **Playback timebase**: `--play-video` feeds the **source** timestamps, not the
  wall clock. At `--speed 3` the wall clock runs 3× faster than the footage
  while the result screen still reports real race times — the run timeline and
  the card ended up in different units, so a mushroom used on lap 3 was binned
  into lap 1 (and the 130 ms coin debounce swallowed intermediate pickups).
  Identical to wall time at speed 1.0, which is what live capture uses.
- **Manual REC button** on the dashboard for ad-hoc recording.
- Encoded H.264 720p30 via an ffmpeg pipe at **CRF 18** (near-transparent — CRF 23
  smeared fine icon detail enough to flip solo-card identities on re-analysis;
  times survive heavy compression, icon-NCC does not), `-threads 2` so the
  encoder never starves the pipeline.
- Clips are **re-analyzable**: `watch.py --play-video clip.mp4` or `analyze.py`.
  Note: a clip that starts at the ghost menu reads the **track** (banner-only OCR)
  but not the **cc** (no cc screen) — acceptable, the live run has both.

---

## 11. Dashboard & export

- **`serve.py`** — stdlib HTTP server: `/` dashboard, `/api/runs` (runs + live
  state + submissions + clip links), `/api/meta` (names/icons/stats/records/cups
  from `database.json`), `/assets/*`, `/runs/*` (evidence crops + clips, range
  requests for video seeking), `/api/preview.jpg`, `/api/stream.mjpg`, `/static/*`.
  Report parsing is mtime-cached; client disconnects are silenced.
- **`dashboard/index.html`** — single file, light/dark, NL/EN, MK8-fan theme
  (cc colours: 150 blue, 200 red; cup emblems; filled outcome banners 070–072).
  Setups panel follows the **APK design language** (yellow YOU / off-white ghost,
  accent-bordered part tiles, stacked stat bars in the tile colours). Live panel:
  MJPEG preview (pauses when the tab is hidden), state-coloured phase chip, event
  ticker, REC button.
### 11.1 Storage & retention (`storage.py`)

Auto-recording writes one CRF-18 clip per run, so a session is measured in
gigabytes and an unattended capture box fills its disk (the reference library
here reached **4.6 GB in 14 clips**). Deleting oldest-first is the wrong policy:
the clips worth keeping are the ones behind a personal best or a new record,
and those are exactly the ones that age out first while a track is practised.

**The end-screen still is not part of this.** Every run that reaches a result
screen also writes `run_NN_endscreen.jpg` — the settled frame, chosen as the one
where the player's time CLOSED (digits no longer rolling), so it carries the
times, both loadouts, the flags and the banner. Measured **~270 KB**, so all 96
courses cost ~26 MB. It is **re-readable, not decoration**: feeding the saved
JPEG back through the pipeline recovers the same lap-sum-verified times and the
same loadout for both owners — verified by `tests/_endscreen_check.py`, which is
what makes the capture parameters testable instead of assumed. Encoding was
chosen by measuring every option against the uncompressed frame (identical ids
in all of them): RAW 2700 KB / min identity score 0.901, PNG 1480 KB / 0.901,
**q90 274 KB / 0.899**, q80 192 KB / 0.897 — so JPEG 90 costs 0.002 of score for
a fifth of PNG's size. It is **never trimmed**: the clip is bulk that a budget
reclaims, the still is the permanent record, and the dashboard shows it as its
own panel — the one that is still there after the video is gone. Aborted runs
(quit or restarted) never reach a result screen, so they have no still to take.

`recordVideo: false` turns off per-run clips entirely and keeps only the
stills — a full 96-course collection then costs **~26 MB instead of 30-269 GB**.
An explicit REC press still records.

**Protect, then trim** — in this order:

1. **pinned** by the user — never touched
2. the **latest new record** per track + cc
3. the **fastest run (PB)** per track + cc
4. the newest **`keepLatest`** clips
5. everything else, oldest first, until the total fits **`maxTotalGb`**

The protected set is never deleted to satisfy the budget. If protection alone
exceeds it, that is a **conflict the user resolves** — reported as a warning,
not silently fixed by throwing away a record. A policy that quietly deletes
what it promised to keep is worse than one that says it cannot comply.

| setting | default | meaning |
|---|---|---|
| `maxTotalGb` | 50 | budget for all clips together |
| `keepLatest` | 20 | newest clips always kept |
| `keepRecords` / `keepBest` | on | protect the record / PB clip per track+cc |
| `minFreeGb` | 5 | warn below this much free disk |
| `autoCleanup` | on | trim after every clip |
| `pauseRecordingWhenLow` | on | refuse to START a clip below the floor |

**Sizing, from the game's own data.** Clip length is not guessed: MK8DX ships
**Nintendo staff-ghost times for all 96 courses**, so per-track clip length is
`staff time x 1.10` (a human is ~10% off a staff ghost) plus the **15 s
pre-roll** and the **~25 s** result-screen read every clip carries. Course
length varies 2:1 across the roster (77-170 s at 150cc), so summing the real
times beats any "clips are about two minutes" average.

At 150cc that is an **average clip of 163 s** and a full one-per-course
collection of **4.4 hours of footage**. Bitrate scales with pixel count at a
constant CRF, anchored on a measured 1080p clip (4.60 MB/s) and checked against
a 720p re-encode at the same settings (1.82 MB/s measured vs 2.04 modelled — the
model is ~12% conservative, so it over-estimates rather than surprises):

| resolution | GB / run | GB / hour | 96 PBs | minimum | recommended |
|---|---|---|---|---|---|
| **720p** (minimum supported) | 0.31 | 6.9 | 30 GB | **40 GB** | 52 GB |
| 1080p (default cap) | 0.70 | 15.4 | 67 GB | **89 GB** | 117 GB |
| 1440p | 1.24 | 27.4 | 119 GB | **159 GB** | 207 GB |
| 2160p (4K) | 2.80 | 61.7 | 269 GB | **357 GB** | 466 GB |

*minimum* = one keeper per course + 15 spare clips, x1.15 safety; *recommended*
adds `keepLatest` and a further 25%. 200cc runs are shorter (avg clip 126 s):
30 GB / 69 GB minimum at 720p / 1080p. Computed live in `requirements()` and
shown on the Storage tab with your current resolution row highlighted.

**Verified against the clips actually recorded** (`scratchpad` check, 14 clips):

| half of the model | result |
|---|---|
| bitrate, race footage | 5 complete runs measure 4.55-5.16 MB/s, median **4.60** — the anchor exactly |
| bitrate, whole library | modelled **+22%** high: the 8 short/aborted clips run 1.0-3.2 MB/s (menus and dark scenes compress far better), so a mixed library always lands under the estimate |
| clip duration | within **-4%** of measured on normal runs (was -12% before `OVERHEAD_S` was corrected from 40 s to the measured 25 s) |
| the outlier | one run where the player idled ~3 min mid-race is **+74%** over the model — the estimate can under-shoot, which is why the margin is explicit rather than removed |

**720p is the floor** — the analysis canvas is 1280x720, so a smaller clip can
no longer be re-analysed. `recordHeight` caps the clip (it never upscales), so
a 4K card can be captured at 4K but recorded at 1080p instead of writing
62 GB/hour; the pre-roll ring and the live frames are both scaled to the clip
size in `Recorder.write`.

Capacity, not just a percentage: a 700 GB budget reads as 0.7 % full, which
tells nobody anything, so the plan also reports **how many more runs and hours
fit** (`capacity.remainingClips` / `remainingSeconds`), derived from the
measured bytes-per-clip and a stdlib mp4 duration read (`mp4_duration`, no
ffprobe). And a budget the disk cannot honour is a setting error, not a state:
`budget_exceeds_disk` fires when the budget exceeds free space plus what the
clips already hold, minus the free-space floor.

Stored in `livetrial/config/storage.json`, editable from the dashboard's
**Storage** tab (usage tiles, budget bar, the per-file keep/delete plan with
its reason, pin buttons, dry-run preview). `watch.py` enforces the budget at
startup and after every clip, and refuses to start a new clip when the disk is
below the floor — recording is the only thing that can fill a disk, and a
half-written clip on a full disk takes the session down with it, so losing the
clip and continuing to analyse is the better trade.

Policy is pure functions over a scanned inventory (`scan` → `plan` → `apply`),
so it is tested without touching a disk: `tests/test_storage.py` (9 cases) pins
the behaviour that matters — a three-month-old PB outliving twenty recent
practice clips, the *latest* record winning over an older one, pins beating the
budget, and both over-budget conflicts being reported rather than resolved.

### 11.2 Cups & tracks overview

The runs list is chronological, so it cannot answer "what have I still not
driven?". The **Cups** tab groups every course in the database by cup and marks
the ones you have a time on, with the latest-run new records called out —
coverage (`n/96`) at a glance.

- **`export.py`** — per finished run one Clean-Assets-namespace submission
  document (mode, trackId, timeMs, loadout, `splits` with lap times / coins /
  mushrooms, ghost block, verification flags).

### 11.3 Category: shortcut vs no-shortcut

Every competitive MK8DX board splits shortcut from no-shortcut, because a
shortcut run is a **different event**, not a faster attempt at the same one.
Aggregating them together would print an SC run as your PB on an NSC board and
quietly corrupt every derived number — median, consistency, theoretical best,
the staff-ghost goal, the gap to WR.

So `category` (`nsc` | `sc`) is part of the key everywhere: PBs, analytics,
goals, rivals and the retention "best run per track" rule are all keyed
`track|cc|category`. It defaults to `nsc`, is stored per run in
`runs/categories.json` (keyed the same way pins are, so re-analysis keeps it),
and is set from the run detail via `/api/category?key=&value=`.

It is **never inferred**. The tool watches the HUD, not the road; nothing on
screen distinguishes a lap that took a shortcut. Guessing would be worse than
asking, because a wrong guess silently rewrites the boards it feeds.

### 11.4 Analytics, goals and the session recap

The result screen answers "what did I just drive". A competitive player needs
"where is the time going" and "what should I drive next", which are different
questions:

- **Analytics panel** (per run, per category): attempts, PB, median,
  consistency as σ, and *theoretical best* — the sum of your best individual
  laps. The gap between theoretical and actual best is the time available
  without driving anything you have not already driven once. Per lap it shows
  this run, your best, the loss, the spread, and the exact gap to the ghost.
- **Ghost splits** come from both owners' result cards, not the in-race HUD
  delta. The HUD delta only gives a *sign* (ahead/behind) and only while you
  are driving; the cards give exact per-lap milliseconds for both owners.
  The in-race delta is still recorded as a `delta` event — one reading per lap,
  within 4 s of the lap crossing, because it flickers per frame otherwise.
- **Goals tab**: every course against the Nintendo staff ghost and the world
  record, both already in `database.json`, sorted **worst gap first** — that
  ordering is the to-do list. Coverage (`n/96`) is a byproduct, not the goal.
- **Session recap**: one line per session day — attempts, finished, PBs set and
  total time gained. A PB here means "beat everything recorded before this
  run", not "equals the all-time best", or a session that improved five times
  would credit only the last one.

  One trap: `capturedAt` is the *session's* clock, so every run in one
  recording shares it to the microsecond. Ordering on it alone makes sibling
  runs mutually "not earlier" and no PB is ever credited within a session. The
  run index breaks the tie (`runOrd` / `before` in `index.html`).

### 11.5 Sharing: overlay, vertical clips, proof packages

- **`/overlay`** — a transparent page for OBS as a Browser Source
  (`?scale=1.4&pos=tl|tr|bl|br`). Polls `/api/live` at 4 Hz for the clock, lap,
  coins and mushrooms, and `/api/runs` every 20 s for the PB on the current
  track. Nothing but the card is drawn, so it composites over gameplay.
- **`/api/export/vertical?file=`** — re-frames a kept clip to true 1080×1920
  9:16 with ffmpeg (`scale` → centre `crop` → `pad`), for phone-shaped
  platforms. Verified 1080×1920 out on a real clip.
- **`/api/export/package?key=`** — a zip holding `run.json`, the submission
  document, the end-screen still and a plain-text `VERIFICATION.txt` that says
  what the tool *did* check (lap times sum exactly to the total, read by
  7-segment decode off the result screen) and, explicitly, what it did not:
  that the recording is unedited, the category, and anything off-screen. A
  claim about your own evidence is worth less than a statement of its limits.
- **`/api/export.csv`** — every finished run, flat, for a spreadsheet.
- **`/api/export.json`** — a share file of your bests; a friend imports it and
  their time appears beside yours on the records panel.

---

## 12. Region-of-interest & constant reference

> **Result-card ROIs live in one place: [`config/CARD_GRID.md`](config/CARD_GRID.md)
> and `config/card_grid.json`.** That covers the scenario matrix (3/7 lap,
> top/bottom, solo, the 30 px new-ghost shift), every ROI's position and size,
> whether the card border is included, and the provenance of each number.
> See it drawn on a real frame with `python livetrial/tests/_roi_map.py`, edit it
> at `/grid`, and score it with `python livetrial/tests/_grid_check.py`.
> The table below is the *rest* of the pipeline's constants — HUD anchors,
> timings, thresholds — not the result card.

| What | ROI / value | File |
|---|---|---|
| Canvas | crop non-black → 1280×720 | watch.py `normalize` |
| Capture | native 1280×720, `-rtbufsize 512M` | watch.py `ffmpeg_stream` |
| Arm (race start) | countdown 3/2/1 ≥ 0.8 + ≥2 of 3 HUD anchors + (mushrooms_3 \| ctx.mode) | engine `_menu_frame`, `_arm` |
| GO fallback | no countdown 1500 ms + ≥2 HUD anchors; start dated from the clock | engine `_armed_frame` |
| Coin counter | x 39, y 643, 114×54 | templates (hud_coins anchor) |
| Coin last digit | cols 78–101 | `LAST_DIGIT_COLS` |
| Coin read | thr 0.72, margin 0.06, debounce 130 ms | `read_coins`, engine |
| Track-name OCR | x 310–838, y 651 | engine `_save_ocr_zones` |
| Menu cc (banner) | banner-only thr 0.72, skip if cup-banner 005 wins | `_menu_cc` |
| Lap advance | next ≥ 0.66, 3-frame | `_racing_frame` |
| Lap count 3 vs 7 | denominator ON/OFF ratio, dead band 0.65–0.75 | `read_lap_count` |
| Mushroom trigger / ring | ≥ 0.8 / lost > 350 ms **while the HUD is alive** | `_racing_frame` |
| Debounce gap | same candidate within 400 ms | `_debounced` |
| Abort HUD-lost budget | 6 s / 10 s after a banner / 25 s after a record | `_racing_frame` |
| Abort without a banner | requires positive menu evidence; else `lost_track` at 120 s | `_menu_evidence` |
| Pause hold | hint ≥ 0.8, 1500 ms hysteresis, only while HUD absent | `PAUSE_HOLD_MS` |
| Finish sidebar / lap-index | ≥ 0.72 / ≥ 0.80 | `_racing_frame`, lapindex |
| Finish escape hatch | HUD "alive" + rel ≥ 30 s + sidebar ≥ 0.85, 5 Hz | `_racing_frame` |
| Lap-index x / Y_EXPECTED | x 1018 / {3:208, 7:392} | `config/lapindex`, results |
| Result y-shift fallback | {3:(0,30,236), 7:(0,-32,304)} | `Y_SHIFT_CANDIDATES` |
| Result sampling | +2 s .. 20 s, accept on lap sum | runner, results |
| Identity slot Y calibration | per lap×slot×field, ±1 px search | `_SLOT_Y_CAL`, `_read_card` |
| Flag no-nationality guard | per-channel std < 50 | `_read_card` |
| Clock | anchor 1035,39,236×48, shear −0.138 | clock.py |
| Clip | H.264 720p30 CRF 18, 15 s pre-roll | watch.py `Recorder` |

---

## 13. Validation discipline

Three suites, all runnable offline. **An engine change lands only when all
three are green.**

| Suite | Covers | Command |
|---|---|---|
| `tests/test_scenarios.py` | result-screen reading: 12 layout cells (3/7 laps × win/lose/solo × new-ghost offset) against frozen frames | `python livetrial/tests/test_scenarios.py` → `12/12 cells pass` |
| `tests/_identity_card_audit.py` | identity on REAL frames: every icon read checked against the card's own printed part/character names | `python livetrial/tests/_identity_card_audit.py runs/_corpus` |
| `tests/_golden_audit.py` | the captured golden ASSETS: self-match, mutual uniqueness, agreement with the Clean Assets pool, sane cut-out | `python livetrial/tests/_golden_audit.py` |
| `tests/test_storage.py` | clip retention: what survives a trim, and that conflicts are reported not resolved | `python livetrial/tests/test_storage.py` → `10/10 cases pass` |
| `tests/_storage_estimate_check.py` | the sizing model vs the clips actually recorded (duration and bitrate halves separately) | `python livetrial/tests/_storage_estimate_check.py` |
| `tests/_endscreen_check.py` | every end-screen still re-reads to the same times and loadout the run recorded | `python livetrial/tests/_endscreen_check.py runs/_corpus` |
| `tests/dashboard_render_check.js` | renders the page's OWN view functions against the real `/api` payloads in both languages (needs node + a running server) | `node livetrial/tests/dashboard_render_check.js 8802` |
| `tests/test_temporal.py` | the trigger layer: arming, pause, quit, restart, dropout, dead feed, missed GO, phantom events — scripted correlation scores, no video | `python livetrial/tests/test_temporal.py` → `31/31 cases pass` |
| `tests/replay_corpus.py` | whole recorded clips through the real pipeline, diffed against a stored baseline | see below |
| `tests/coverage_report.py` | **what none of the above prove** — which cc classes, lap counts, modes and abort reasons have zero samples | `python livetrial/tests/coverage_report.py runs/_corpus_new runs/_cc_new` |

```sh
python livetrial/tests/replay_corpus.py --out runs/_corpus_base --jobs 4   # before
python livetrial/tests/replay_corpus.py --out runs/_corpus_new  --jobs 4   # after
python livetrial/tests/replay_corpus.py --compare runs/_corpus_base runs/_corpus_new
```

**Invariants** (a diff is a regression): per run the context (cc / mode / track
/ lapCount), aborted + reason, and every result time. Event *counts* may
legitimately improve — those print as `~` notes, not failures.

`--audit` additionally reports stretches of **live race HUD that no run
covers** — the only automated way to see a race the state machine never armed,
because a run list cannot show you what is missing from it. On the capture-card
corpus it reports silence everywhere except the Grand Prix race in
`2026-07-21 14-11-31.mp4` (72.7 s), which must *not* be recorded — so read a
hit as "explain this", not "fix this".

Why all of them: the scenario cells prove the reading half but freeze single
frames, so they cannot see a trigger bug; the corpus proves the normal flow on
real footage but only contains what happened to be recorded (the 14-clip corpus
has no HUD dropout longer than **67 ms**, so it cannot exercise the abort
paths); the temporal suite covers exactly those paths deterministically. Every
one of those cases was a live-observed or reasoned failure first.

### 13.1 Knowing what is NOT covered (`coverage_report.py`)

A suite that is green on a corpus of only 150cc 3-lap ghost runs stays green
through a change that breaks 200cc, and nothing in the output says so. Green is
evidence about the footage you have, never about the footage you don't.

`coverage_report.py` walks the replay summaries and prints one line per
dimension the pipeline actually branches on — cc class, lap count, solo/ghost,
finished/aborted, and every `abortReason` string `_close_run` can emit —
marking any bucket with zero samples. The bucket lists come from
`database.json` (95 courses at 3 laps, Baby Park at 7; records exist only for
150cc and 200cc), not from memory, and anything observed but unlisted prints as
`??` so a new game mode cannot slip in unnoticed.

Abort coverage is the interesting half, because real footage under-covers it —
nobody records their own capture-card dropout on purpose. `test_temporal.py`
therefore wraps `Analyzer._close_run` while it runs and writes the reasons it
actually drove to `_temporal_coverage.json`; the report reads that file. Spying
on the single funnel every abort passes through cannot drift out of date the
way a hand-kept list would. That is how `lost_track` was caught as untested:
the P0 fix that added the two-minute dead-feed timeout shipped with no case
driving it, because no clip can reach it (a recording that ends closes as
`video_end`, not `lost_track`).

Zero-sample buckets are **not** failures — they are the list of footage to
capture — so the exit code is 0 unless `--strict` is passed. The report also
prints what no corpus can establish at all: flag ground truth, the
shortcut/no-shortcut category (user-tagged by design), and whether a recording
is unedited.

**Identity has the same split, and it bit.** `_id_scorer.py` (12 frozen frames,
hand-labelled) and the synthetic pool audits (`_identity_self_audit.py`,
`_flag_self_audit.py`) were all green while the live reader was picking Master
Cycle for a Koopa Clown and Morocco for a Union Jack — because frozen and
composited inputs cannot reproduce a real card's lighting or its sub-pixel
placement. `_identity_card_audit.py` closes that gap by checking the icon reads
against the **card's own printed names** on every result screen in a corpus:
that is real-frame ground truth that costs nothing to collect. It scores
body/tire/glider on both cards and the character on the player card (the ghost
strip shows the user name); flags carry no text and are listed for eyeballing.

Rule of thumb learned the hard way: **the normal live flow already has the right
triggers — build clip/edge-case fixes without touching it**, and prove it with
the regression (banner-only-cc looked clever but flipped 150→200 on transition
frames; the regression caught it immediately).
