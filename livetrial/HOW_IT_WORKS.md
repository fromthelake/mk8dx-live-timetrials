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
members differ** (`diff` region ∩ that member's ON pixels). This is what lets
`lap3_1` vs `lap7_1` (differ only in the denominator digit) separate on blurry
live captures.

> The coin family is a special case — it is read separately (see §5.1), because
> two-digit 7-segment counters have a *subset* trap that plain discrimination
> can't solve.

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
     │  • 6 s w/o countdown     → abort (vanished)    │
     └────────────────────────────────────────────┬───┘
                                                   ▼
     ┌──────────────────────────────────────────────┐
     │                RACING                          │
     │  finish gate → banners → coins → laps →        │
     │  mushrooms → abort checks → restart check      │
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

`_arm` corroborates the digit with the race-start HUD, tolerating one miss:
**≥ 2 of the 3** anchors (`coins_00`, `mushrooms_3`, `slot_ring`) ≥ 0.7 — the
coin/lap icons animate in during the countdown and often sit just under threshold
on the exact digit frame (measured `coins_00` 0.66 on a clean live "2"), so
requiring **all** of them made arming as fragile as the single-"3" trigger. The
giant central countdown digit is already highly specific, so 2-of-3 is decisive.
The 3/7-lap decision reads `lap3_1`/`lap7_1` (defaults to 3 if neither is clear);
that counter can lie on live captures (Switch upscaling smears segments), so a
high-confidence track (ratio ≥ 0.9) overrides via `sevenLapTrackIds`, and the
result reader retries the other lap count if nothing closes after 6 s (lap sum
arbitrates).

### 4.2 RACING — in-race events (`_racing_frame`, in strict order)

1. **Finish gate** — see §6.
2. **Banners** (won / lost / new_record) ≥ 0.75, 2-frame debounce, once each.
3. **Coins** — see §5.1.
4. **Laps** — only the current + *next* lap template are checked (strict +1
   prior); next ≥ 0.66 with a 3-frame debounce advances the lap.
5. **Mushrooms** — use-triggers ≥ 0.8 (2 frames); count states ≥ 0.78 (only
   decreasing); last mushroom via **ring-exit** (ring template lost > 350 ms).
6. **Abort checks** (last): HUD gone (no coin/lap/ring) for 3 s → `hud_lost`;
   **but** if a finish banner was already seen, allow 10 s and close as
   `result_skipped` (the result screen builds up over ~3 s); menu-gate (cup
   buttons, or a debounced confirm screen at thr 0.8 for 3 frames); a fresh
   `countdown_3` ≥ 0.85 → restart (closes current run aborted, re-arms).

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

## 10. Recording & clips (`watch.py`)

- **Auto-clip per run**: recording starts on ARM/RACING with a **~15 s pre-roll**
  (a JPEG ring buffer flushed into the encoder), runs through the result read
  +2.5 s tail. Filenames `clip_HHMMSS_runNN.mp4`.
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
- **`export.py`** — per finished run one Clean-Assets-namespace submission
  document (mode, trackId, timeMs, loadout, `splits` with lap times / coins /
  mushrooms, ghost block, verification flags).

---

## 12. Region-of-interest & constant reference

| What | ROI / value | File |
|---|---|---|
| Canvas | crop non-black → 1280×720 | watch.py `normalize` |
| Capture | native 1280×720, `-rtbufsize 512M` | watch.py `ffmpeg_stream` |
| Arm (race start) | countdown 3/2/1 ≥ 0.8 + ≥2 of 3 HUD anchors | engine `_menu_frame`, `_arm` |
| Coin counter | x 39, y 643, 114×54 | templates (hud_coins anchor) |
| Coin last digit | cols 78–101 | `LAST_DIGIT_COLS` |
| Coin read | thr 0.72, margin 0.06, debounce 130 ms | `read_coins`, engine |
| Track-name OCR | x 310–838, y 651 | engine `_save_ocr_zones` |
| Menu cc (banner) | banner-only thr 0.72, skip if cup-banner 005 wins | `_menu_cc` |
| Lap advance | next ≥ 0.66, 3-frame | `_racing_frame` |
| Mushroom trigger / ring | ≥ 0.8 / lost > 350 ms | `_racing_frame` |
| Abort HUD-lost | 3 s (10 s after a banner) | `_racing_frame` |
| Finish sidebar / lap-index | ≥ 0.72 / ≥ 0.80 | `_racing_frame`, lapindex |
| Lap-index x / Y_EXPECTED | x 1018 / {3:208, 7:392} | `config/lapindex`, results |
| Result y-shift fallback | {3:(0,30,236), 7:(0,-32,304)} | `Y_SHIFT_CANDIDATES` |
| Result sampling | +2 s .. 20 s, accept on lap sum | runner, results |
| Identity slot Y calibration | per lap×slot×field, ±1 px search | `_SLOT_Y_CAL`, `_read_card` |
| Flag no-nationality guard | per-channel std < 50 | `_read_card` |
| Clock | anchor 1035,39,236×48, shear −0.138 | clock.py |
| Clip | H.264 720p30 CRF 18, 15 s pre-roll | watch.py `Recorder` |

---

## 13. Validation discipline

**Every engine change is re-validated against the reference video**
(`MK8DX Clean Assets/input video/timetrials_tests.mp4`, 4 runs) before it lands:
tracks, cc, mode, lap counts, and per-owner totals/lap times must stay identical
to the baseline (`livetrial/runs/video_timetrials_tests`). Coin-event *counts*
may legitimately increase (the last-digit reader catches coins the baseline
missed) — but never times or context. The temporal layer additionally holds a
byte-equal regression against `docs/example_analysis/`.

Rule of thumb learned the hard way: **the normal live flow already has the right
triggers — build clip/edge-case fixes without touching it**, and prove it with
the regression (banner-only-cc looked clever but flipped 150→200 on transition
frames; the regression caught it immediately).
