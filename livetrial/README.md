# LiveTrial — standalone MK8DX Time-Trial video/capture analyzer

Self-contained program (own folder; existing repo code is imported **read-only**,
never modified) that turns 1280x720 MK8DX footage — a **capture card (live)** or a
**recorded video** — into a complete per-run record:

- track name, cc class (150/200), solo/ghost mode, 3/7 laps
- full event timeline: coin pickups, mushroom uses (incl. ring-exit), laps,
  win/lose/new-record banners, aborts & restarts
- lap times + total time for player AND ghost (7-segment, lap-sum-verified)
- both loadouts: character / body / tire / glider / flag (Clean-Asset IDs incl.
  color variants) + name-strip OCR (player = character name, ghost = user name)
- output: live web dashboard + `report.json`/`report.txt` + `submissions.json`
  (Clean-Assets-namespace documents, ready to POST to a database/website)

## Quick start

```powershell
# Windows live capture card (DirectShow by NAME) + dashboard
.\.venv\Scripts\python.exe livetrial\watch.py --dshow-name "UGREEN 35287"
.\.venv\Scripts\python.exe livetrial\watch.py --list-devices

# analyze a recorded video
.\.venv\Scripts\python.exe livetrial\analyze.py "path\to\video.mp4" --out livetrial\runs\myrun

# review dashboard over all recorded runs (no capture needed)
.\.venv\Scripts\python.exe livetrial\serve.py
```

Linux/macOS use ffmpeg's generic live input flags:

```sh
# Linux / v4l2
./.venv/bin/python livetrial/watch.py --capture-format v4l2 --capture-input /dev/video0 --capture-size 1280x720 --capture-fps 30

# macOS / AVFoundation
./.venv/bin/python livetrial/watch.py --capture-format avfoundation --capture-input "0" --capture-size 1280x720 --capture-fps 30
```

Dashboard: **http://127.0.0.1:8777/** (watch.py hosts the same page itself; only
one of watch.py/serve.py can hold a port at a time — pass `--port` otherwise).
Add `--lan` to reach it from a phone/tablet on the same network.

> **How it works (full technical walkthrough): [HOW_IT_WORKS.md](HOW_IT_WORKS.md)**
> — the pipeline, every ROI, the 7-segment/last-digit coin reader, the result
> grid y-shift, identity matching, and the constant reference table.

Re-analyze a recorded clip (e.g. to test): the same `analyze.py`, or replay it
live with `watch.py --play-video <clip.mp4> [--speed 2.0]`.

Server endpoints: `/` dashboard · `/overlay` (transparent OBS browser source) ·
`/grid` (result-card geometry calibration — see `config/CARD_GRID.md`) ·
`/deltagrid` (lap-clock + ghost-delta digit calibration — see `config/HUD_TIMES.md`) ·
`/api/staffsplits` (Nintendo staff-ghost lap splits recovered so far) ·
`/api/runs` (runs + live state + submissions) · `/api/meta` (names/icons/stats/
records catalog from database.json) · `/api/archive?key=` · `/api/pin?key=` ·
`/api/storage` · `/api/storage/cleanup` ·
`/api/settings` · `/api/export.csv` · `/api/export.json` (rival share file) ·
`/api/export/package?key=` (zip: run.json + submission + end-screen still +
`/assets/<path>` (Clean Assets images) · `/runs/<path>` (evidence crops and
end-screen stills) · `/api/preview.jpg` · `/api/stream.mjpg` (~15fps MJPEG).

### Competitive features

- **Goals tab** — per-cc board of every course against the Nintendo staff ghost
  or the world record. The world-record goal counts tracks within 10 seconds;
  track rows open the best recorded run for that course.
- **Analytics** — attempts, median, consistency (σ), theoretical best from your
  own best laps, per-lap loss vs your best lap, and exact per-lap gap to the
  ghost taken from both result cards.
- **Session recap** — one line per session day: attempts, finished, PBs set and
  total time gained.
- **Rivals** — `/api/export.json` produces a share file; import a friend's with
  the header button and their time appears beside yours.
- **OBS overlay** — `/overlay?scale=1.4&pos=tl` as a Browser Source.
- **End-screen still** — every finished run keeps `run_NN_endscreen.jpg` even
  when the clip is deleted or video recording is turned off entirely, and the
  still is verified re-readable (see below).
- **Live lap times and ghost delta** — at every non-final lap crossing the game
  freezes the clock on that lap's time and, in a ghost race, shows the signed
  gap. Both are recorded as `lapTime` / `delta` events. These are
  ENTERTAINMENT-GRADE: the result screen remains the only source of record for
  accepted times. See `config/HUD_TIMES.md`.
- **Staff-ghost splits** — the database has Nintendo staff TOTALS for all 192
  entries but no lap splits. Every staff-ghost race you finish recovers one,
  gated on a three-way proof (total, lap sum, loadout). `/api/staffsplits`.

## Folder layout

```
livetrial/
  analyze.py            CLI: video-file analysis
  watch.py              CLI: live capture (ffmpeg input, drop-when-behind,
                        crop-non-black + resize to 1280x720) + live dashboard + narrator
  serve.py              dashboard server (stdlib): /api/runs, /api/meta, /assets/*,
                        /api/preview.jpg, /api/stream.mjpg (~15fps MJPEG)
  dashboard/index.html  single-file web UI (no build step)
  livetrial/
    templates.py        Clean Assets template DB (masked correlation, discriminative
                        pixel families incl. the lap3_1-vs-lap7_1 denominator pair)
    engine.py           temporal state machine MENU -> ARMED -> RACING
    results.py          end-screen lap/total times via the proven 4-node AutoY path
    identity.py         loadout identities + name-strip OCR (APK-rule port)
    runner.py           shared per-frame pipeline (video + live, time-based)
    report.py           report.json / report.txt / submissions.json writer
    export.py           run -> submission document (Clean Assets namespace)
  config/               own-recorded detection geometry (see PROVENANCE.md)
  runs/                 outputs: one folder per analysis / live session
```

## Assets: single baseline

**All game data/imagery comes exclusively from `../MK8DX Clean Assets/`**
(database.json schema 9 — verified byte-identical to the deploy folder).
Reference caches are derived at startup, never shipped as copies. The only
non-Clean-Assets files are own-recorded detection geometry in `config/`
(grid JSON + card-registration templates, provenance documented there) —
long-term candidates for promotion into `database.json` as a detection block
(precedent: schema 8 absorbed `sevenSegment`/`lanResultLayouts`).

The dashboard serves icons/previews straight from the database via `/api/meta`
(names, icon paths, stats per part id) + `/assets/<path>` (traversal-guarded).

## How it works

### 1. Temporal layer (engine.py)
Ported from the validated reference analyzer (`tools/timetrial_analyzer.py`,
byte-equal regression on `docs/example_analysis/`). Masked-correlation HUD
templates (<=1200 px each) drive a state machine with debounced events:
coins need a winner margin + ~150ms hold, laps advance strictly +1, ring-exit
(>350ms) = last mushroom, aborts on HUD-lost (3s) or menu gates, restarts on a
fresh countdown.

**Live-hardened (2026-07-22, all validated against a real capture recording
AND green on the reference regression):**
- The track-confirm gate is the **cc banner+badge agreement with a winner
  margin** — NOT the cc-toggle hint template (that hint measures max 0.375 on
  live captures because the bottom hint bar is right-aligned and shifts with
  the hint count, while banner/badge/buttons all match 0.97+).
- The in-race menu-gate abort requires threshold 0.8 **and 3 consecutive
  frames** (a single Baby Park race frame once false-aborted a run).
- Track OCR runs continuously on gated menu frames (700ms rate limit, max 20
  text reads per context): a read only replaces the stored name at an
  **equal-or-better fuzzy ratio**, ties resolve to the LATEST read — so
  browsing the track grid ends on the track actually confirmed. Empty reads
  (the gate also fires on the track grid) cost no retry. TrackId accepted at
  ratio >= 0.70.
- Lap count: the 1/3-vs-1/7 counter decides (denominator-discriminated), but
  it can lie on live captures (Switch upscaling smears segments: lap7 scored
  0.986 on a clear "1/3"). Two safety layers: a **high-confidence track**
  (ratio >= 0.9) may override via `lapCount.sevenLapTrackIds`, and the result
  reader tries the other lap count if nothing closes after 6s — the lap sum
  arbitrates and corrects `run.lapCount`.

### 2. End-screen times (results.py)
Reuses the production `WorkflowOcrEngine` (read-only import) with the proven
4-node capture-card workflows (`FixedMK8Grid` + `SevenSegmentOCRProbe`,
0/1344-mismatch baseline): `MK8_Capture_Card_Grid_OCR_AutoY_v001` (race3) or
the `7Lap` variant (race7), chosen from the run's lap count.

Result-screen mechanics (all discovered on real footage):
- digits roll a **slot-machine animation** ~2-5s after finish → sampling runs
  from +2s to ~20s, acceptance ONLY on an exact lap sum (`sum(laps)==total`);
- player and ghost cards settle/fade at **different moments** → reads merge
  **per owner**; a lap-sum-closed owner is final;
- the card has two stable vertical positions (ghost-data footer!): race7
  anchors are baked for the footer position and a no-footer card sits exactly
  one lap row (32px) lower → per-race y-shift candidates {race3: 0/+30,
  race7: 0/-32}, lap sum arbitrates;
- phantom-ghost rule: no ghost fields → no ghost result.

### 3. Identities + names (identity.py)
Python matcher (`scripts/clean_assets_matcher.py`, read-only import,
`MK8_CLEAN_ASSETS_ROOT` → repo Clean Assets) + the APK's parity-winning rules:
- owner-by-fill: the **yellow card is the player** wherever it sits; the ghost
  card is found at the grid-anchor delta above/below (edge-NCC registration
  decides), with a size sanity guard (the yellow mask can bleed into bright
  winner-animation scenes → such frames are rejected);
- character-conditioned variant resolution (color follows the character);
- saturation restore for dimmed ghost avatars (sat x min(2, 90/meanSat) when
  meanSat < 80);
- flag slot inset (2px) — the slot is roomier than the flag;
- name-strip OCR per card: player strip = **character name** (authoritative
  override at fuzzy >= 0.78), ghost strip = **user name** (e.g. "Nin★Chris";
  the Nintendo star OCRs as ~/*/# and is normalized to ★);
- identity runs on frames where the owner's TIME read closed (settled by
  definition) — but icons settle LATER than digits, so per-field best-score
  consensus runs over up to 4 frames (correct reads score ~0.84-0.92,
  unsettled/lookalike reads ~0.75-0.82).

### 4. Dashboard (dashboard/index.html + serve.py)
Single-file, no build step, light+dark, validated chart palette, **NL/EN
toggle** (all user-facing strings pass a display map — no internal jargon),
persistent preferences (language, expert mode, theme).

**Design language (2026-07-22 redesign):** playful Mario-Kart-fan theme on a
deep-navy (dark) / warm-cream (light) base — rainbow accent stripe in the
header and panel headers, a whisper-quiet checkered-flag wash at the top of
the page, italic heavyweight display numerals (nod to the game's timer font),
rounded pill chips and buttons with hover lift. **cc classes have fixed
colors** sampled from the game's cc-toggle UI (150cc blue, 200cc red) and used
consistently on every cc chip. **Every track shows its cup emblem** (icon from
`database.json` cups collection, served via `/api/meta`) in the run list,
track list, banner and live chips. Outcome chips are filled (won green, lost
red, record gold with a shine animation). The player setup card shows the
resolved character name (the raw name-strip OCR is expert-mode detail); the
ghost card shows the ghost's username. Identical player/ghost setups collapse
the stat-bar comparison to a single bar set with a note. The idle live panel
shows a 1-2-3 "how to start" empty state; the MJPEG stream pauses when the
tab is hidden.

- **Live panel** (watch.py): MJPEG preview (~15fps), phase line in human
  language, the **live race clock** (italic 7-seg, see below), context chips,
  and a rolling event ticker (incl. friendly abort reasons).
- **Run view (hero layout)**: track-preview banner, character portrait, the
  total time as hero figure (outcome-colored, medal 🏅/🏆 on won/record), a
  natural-language recap sentence, tiles with the DB item icons (Hyrule shows
  the rupee, Animal Crossing the bell).
- **Unified lap table**: per lap — player time (best ★), ghost time,
  **delta and cumulative delta vs ghost** (green/red), coins collected per
  lap, mushroom markers per lap.
- **Records panel**: world record + Nintendo staff ghost from `database.json`
  (per track+cc) with your gap to each; personal best and **theoretical
  best** (best laps across your attempts); WR per-lap splits in expert mode.
- **Tracks view**: PB per track+cc, attempt count, progression sparkline,
  WR gap; click-through to the best run.
- **Setups (loadouts)**: real game icons + MK8 flag + name-strip names;
  uncertain fields get an "unsure" chip and an **evidence crop** (the actual
  card image the identity was read from — click "show evidence"); matcher
  scores only in expert mode. Combined player-vs-ghost stat comparison with
  the 5.75 cap line.
- **Run management & sharing**: archive/restore runs, finished-only filter,
  session grouping by day with capture times, stable selection, copy the
  submission JSON, **download a shareable run-card PNG**, print view.
- `--lan` on watch.py/serve.py exposes the dashboard on the local network
  (phone/tablet); the URL is shown as a chip in the header.

### 4b. Live race clock (clock.py) — the italic 7-segment
The running in-race clock (timer anchor 1035,39) is rendered in a slightly
**italic** 7-seg font. Shear measured on the clock template's own '0' glyphs
(-0.138 px/px ≈ 4.6px over the digit height); segment boxes from
`detection.sevenSegment` are mapped into each glyph cell with that shear.
Validated: template decodes 0:00.000; frozen totals read exactly
(1:48.740, 1:09.240); running values match GO-elapsed to the frame, on the
clean reference AND on live upscaled captures. The '1' is the classic
right-side pattern (not the central verticals). Motion-blurred fast-rolling
ms digits return None — the live panel simply shows the last good read
(display aid only; nothing downstream depends on it).

### 4c. Lap and coin counters (hudcounters.py) — read, not recognised

Both counters used to be matched as whole images, and both paid for it. The lap
counter is flag + digit + "/N", so ~85% of every comparison is pixels that never
change — and of the six adjacent lap pairs exactly one is a segment SUBSET:

    5 vs 6:  lit only in 5:   3 px    lit only in 6:  61 px
    every other pair:        58..310            58..310

A 7-segment "6" is a "5" plus the bottom-left stroke, so on a frame showing 6/7
the "5" template scored 0.914 against the true "6" at 0.850. Lap 6 fired 1.3 s
into lap 5 on Baby Park and the real crossing 8.5 s later was swallowed. The
coin counter hit the same wall earlier and worked around it by reading only its
last digit, with the orange "10" as a colour special case.

A segment reader has neither problem: a subset is simply a different digit, and
"10" is a 1 and a 0 in two columns. Geometry lives in `config/lap_grid.json` and
`config/coins_grid.json`, placed by hand at `/deltagrid` (targets **lap
counter** and **coins**) against real frames. These counters draw '1' CENTRED
where the clock draws it on the right, so their grids carry a `digits` override
naming the two central verticals; no other digit lights them.

The counter FLASHES the new number in after a crossing — present on some frames,
absent on others, on 3-lap and 7-lap tracks alike. So the advance waits for a
STABLE value rather than counting frames: illegible frames are the flash and do
not reset, while seeing the CURRENT lap again does. Both readers keep the old
template path as a fallback; for coins that is not optional, because a legible
coin count is part of the definition of "the HUD is on screen".

### 4d. Where an event happened (engine.py)

Two separate corrections, both visible against the clock on screen.

**Race time, not wall time.** Events are indexed by ms since GO, and the game
clock is not the same thing — it stops while paused and starts a beat before we
detect GO. The engine samples the HUD clock ~8x/second and stores the offset, so
`race = clock + (t - sample)` absorbs a pause without bookkeeping. Frozen frames
are skipped (the clock stops on each lap report) and samples are judged against
their SEGMENT's median: a freeze is ~25 consecutive readings that all agree on
the wrong offset, which outvotes any local window.

**Dated to the evidence, not the conviction.** A debounce is evidence-gathering,
and stamping an event at the END of it dates it wrong by exactly the gathering
time — 130 ms for a coin. Lap crossings against the result card went from
+24..+75 ms to within 2 ms on four of six, worst case 42 ms.

### 4e. Pausing, and what a pause costs

Pausing mid-run is legal: the run continues. Detection already existed (an
icon-only, language-independent controller-hint bar) and is why a 6-minute pause
does not abort a race — but nothing said so, and an unexplained six-minute hole
in the ticker reads as a fault. `pause` and `resume` are now events, and the
resume carries how long it held.

The pause MENU is not worth recording. 2.5 s is kept at each end — you see the
race stop and start again — and the middle is dropped. The tail cannot be known
in advance, so it is buffered as JPEG (~4 MB, against the ~90 MB the same frames
raw would cost) and flushed on resume, and only into the clip it was buffered
for: a RESTART from that same menu ends the run and cuts the clip, and those
frames belong to neither side. Measured: 77.3% of a clip was pause menu, now
2.4%.

### 4f. Is the capture keeping up? (three counters)

Three places can lose a frame and only one of them can make a run wrong.
`/api/live` reports all three under `capture`:

| counter | what it means |
|---|---|
| `captureDropped` | ffmpeg's own real-time buffer overflowed — frames the analyzer never got the chance to see. **The one that matters.** |
| `analysisDropped` | our queue dropped the oldest because the analyzer was behind. Also matters. |
| `recDropped` | the encoder queue refused a frame. Shortens the CLIP; costs no data. |

Measured live: idle 0, four parallel analyses running 0, and 0 across two
complete races (2971 and 2911 frames). Drops do occur in MENU and while reading
a result screen — the track-name OCR and the card reader do not work
frame-by-frame, so a missed frame there costs nothing.

Reading ffmpeg's stderr is not optional now that its log level admits warnings:
an undrained stderr pipe fills and blocks the process writing to it.

### 5. Exports (export.py)
Per finished run one self-contained submission document
(`user_submission.time.livetrial_<ts>_<nn>`): mode, trackId, timeMs, outcome,
loadout (clean IDs incl. variants + countryId), `splits` with `lapTimesMs`,
`coinCountsPerLap`, `mushroomsPerLap` and race-elapsed `coinEvents` /
`mushroomEvents`, ghost block (present/timeMs/laps/loadout/playerName),
verification flags (lap-sum), and source info. Format follows the Clean
Assets README recommendations — POST-ready.

## Validation status

Everything below is a command you can re-run. `easyocr` is required for track-name
reading — use the venv that has it (`..\.venv\Scripts\python.exe`); without it
every track resolves to `None` and the corpus comparison reports false regressions.

| Suite | Command | Result |
|---|---|---|
| Temporal state machine | `tests\test_temporal.py` | 33/33 synthetic cases; abort paths exercised: `menu_gate` `restart` `countdown_vanished` `hud_lost` `lost_track` `result_skipped` |
| Session corpus (18 clips) | `tests\replay_corpus.py --compare runs\_corpus_base runs\_corpus_new` | all invariants hold |
| Capture-card corpus (9 clips) | same, vs `runs\_cc_base` | 13 runs: 10 finished (10/10 lap-sum exact), 3 aborted, 2 noise clips → 0 runs |
| Result-screen scenarios | `tests\test_scenarios.py` | 12/12 cells (3/7 lap × win/lose/solo × slot offsets) |
| Identity self-audit | `tests\_identity_self_audit.py` | characters 79/79, tires 22/22, gliders 62/62, bodies 245/254 clean; **0 cross-base misranks** — the 9 body "misses" are same-base colour variants, which production never has to choose between |
| Identity vs frames | `tests\_id_scorer.py` | player 48/48, ghost parts 24/24 |
| Golden templates | `tests\_golden_audit.py` | 42 goldens, 0 failures |
| Flags | `tests\_flag_self_audit.py` | 110/110 clean, 108/110 washed. One genuinely confusable pair: Nicaragua/El Salvador (close on *both* the whole box and the colour grid). Washed failures: Chad→Romania, Singapore→Indonesia |
| End-screen stills | `tests\_endscreen_check.py <corpus dir>` | 16/16 re-readable — times AND full loadout recovered from the JPEG |
| In-race HUD times | `tests\_hudtimes_check.py` | **38/38 lap times and 36/36 ghost deltas** match the result cards — the cards predict every value independently, so each recorded run is its own answer key |
| Lap counter | `tests\_lap_counter_check.py` | **40/40 crossings**, none spurious, none missed, scored against the cards' cumulative times |
| Lap + coin digits | `tests\_lapcoin_check.py` | **35/35** references decode to what the card says — laps 1..7 in both counter families, coins 00..10 including the orange ten |
| Staff-ghost splits | `tests\test_staffsplits.py` | 10/10 cases; 13 of 192 database entries recovered so far from recorded races |
| Card grid | `tests\test_grid.py` | 10/10 structural rules; geometry documented in `config/CARD_GRID.md`, calibrated at `/grid`, scored by `tests\_grid_check.py` |
| Card names | `tests\test_names.py` | 12/12 logic cases; end to end **56/56** text-verified identity reads pass on the current corpus audit |
| Storage & retention | `tests\test_storage.py` | 11/11 cases |
| Size model vs reality | `tests\_storage_estimate_check.py` | duration median −4%, whole library +22% (conservative) |
| Dashboard views | `tests\dashboard_render_check.js` (needs a server) | every view, both languages, no `undefined`/`NaN`; positive checks on Cups/Goals cc toggles, best-run navigation, analytics, recap and rival restore |
| Coverage gaps | `tests\coverage_report.py runs\_corpus_new runs\_cc_new` | see below |
| Live throughput | — | ~28-30fps real time (temporal layer); reads/identity only post-finish |

### What is NOT validated

`coverage_report.py` exists to say this out loud rather than let a green suite
imply it. It now reports **every required bucket sampled** — 200cc, solo and
7-lap were all empty until they were driven; see "Coverage earned" below. What
remains unproven:

- **`lost_track`** (feed dies mid-race) is covered synthetically only — no
  recording of a real unplugged capture card exists.
- **Flag ids have no ground truth.** The self-audit proves the matcher is
  self-consistent, not that it picked the right country.
- **World-record goals reject suspicious negative gaps**; a local time faster
  than the bundled world record needs the database to be updated, not guessed.

### Coverage earned

Driven live, every value checked against the result card afterwards. These were
the empty buckets, and they are the reason the reader work below could be
trusted rather than merely believed.

| | |
|---|---|
| 200cc | 7 runs over 6 courses (was 1) |
| solo | 1 run — and the assertion that a solo race records NO ghost delta ran for the first time, and held |
| 7 laps, live | GCN Baby Park at 200cc: laps under 8 s, 6/6 lap times, 6/6 deltas, 6/6 crossings |
| pause mid-race | detected, narrated, and cut from the clip: 22.9 s of pause menu became ~3 s |
| new-record banner | four times, including once with no ghost |

## Known limitations

- Aborted runs have **no times/identities** — the source is the result screen,
  which never appears.
- Ghost (dimmed) icons can hit lookalikes at low margin (marked "?").
- Ghost user names are free text → best-effort OCR (star normalized; per-frame
  noise like "3AwSer" possible; longest read wins across frames).
- Ghost user names are free text, so a per-frame misread is possible; the
  vote is a medoid across frames, not longest-wins.
- Yoshi's Island has no course-currency asset in the database → default coin.
- The capture device is exclusive — one program at a time. To stream AND
  analyse, see "Running alongside OBS" below.


## Running alongside OBS

The capture device can only be opened by one program, so LiveTrial and OBS
cannot both take the card. Give it to OBS and let LiveTrial read what OBS
produces:

```
Switch --HDMI--> capture card
                      |
                      v
                     OBS  <-- owns the card, streams the clean signal
                      |
                      +--> OBS Virtual Camera --> LiveTrial (analysis)
                      |                                |
                      +--< Browser Source <------------+   (the overlay, over HTTP)
```

    ..\.venv\Scripts\python.exe livetrial\watch.py --dshow-name "OBS Virtual Camera"

Set the Virtual Camera's **Output Type** to the game capture SOURCE, not
Program. On Program it sends the whole scene — overlay included — and LiveTrial
then analyses frames with its own overlay drawn over the HUD it needs.

Add the overlay in OBS as a **Browser Source**, `http://127.0.0.1:8777/overlay`,
1920x1080, with **"Shutdown source when not visible" OFF** — that setting
freezes the clock the moment you switch scenes. Query params: `?scale=1.4`,
`?pos=tl|tr|bl|br`.

**Measured, because the detour could have cost image quality** — the icon
matcher is sensitive enough that CRF 23 once turned a Toad into a Wiggler. It
does not. Identity confidence on a result card read through the virtual camera,
against the same fields read straight off the card:

| field | direct | via OBS |
|---|---|---|
| character | 0.861 - 0.911 | 0.913 |
| kart | 0.810 - 0.932 | 0.925 |
| wheels | 0.849 - 0.936 | 0.962 |
| glider | 0.882 - 0.936 | 0.938 |
| flag | 0.873 - 0.924 | 0.940 |

Every field through OBS lands above 0.91, where the direct reads started at
0.81 — comfortably clear of the ~0.75 band where a wrong variant can win.
