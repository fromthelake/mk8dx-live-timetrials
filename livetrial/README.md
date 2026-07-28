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
# live capture card (DirectShow by NAME — repo convention) + dashboard
.\.venv\Scripts\python.exe livetrial\watch.py --dshow-name "UGREEN 35287"
.\.venv\Scripts\python.exe livetrial\watch.py --list-devices

# analyze a recorded video
.\.venv\Scripts\python.exe livetrial\analyze.py "path\to\video.mp4" --out livetrial\runs\myrun

# review dashboard over all recorded runs (no capture needed)
.\.venv\Scripts\python.exe livetrial\serve.py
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
`/api/category?key=&value=nsc|sc` · `/api/storage` · `/api/storage/cleanup` ·
`/api/settings` · `/api/export.csv` · `/api/export.json` (rival share file) ·
`/api/export/package?key=` (zip: run.json + submission + end-screen still +
VERIFICATION.txt) · `/api/export/vertical?file=` (9:16 clip via ffmpeg) ·
`/assets/<path>` (Clean Assets images) · `/runs/<path>` (evidence crops and
end-screen stills) · `/api/preview.jpg` · `/api/stream.mjpg` (~15fps MJPEG).

### Competitive features

- **Category** — every run is `nsc` (no shortcut) or `sc` (shortcut), tagged on
  the run detail. It is a separate event, not a variation: PBs, analytics and
  goals are all keyed `track|cc|category` so an SC run never overwrites an NSC
  personal best. Never inferred — the tool cannot see a shortcut.
- **Goals tab** — per-cc/category board of every course against the Nintendo
  staff ghost and the world record, worst gap first (that is the to-do list).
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
  watch.py              CLI: live capture (ffmpeg dshow-by-name, drop-when-behind,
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
colors** (150cc red, 200cc purple, 100cc blue, 50cc green) used consistently
on every cc chip. **Every track shows its cup emblem** (icon from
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
| In-race HUD times | `tests\_hudtimes_check.py` | **60/60 lap times and 60/60 ghost deltas** match the result cards across both corpora — the cards predict every value independently, so each recorded run is its own answer key |
| Staff-ghost splits | `tests\test_staffsplits.py` | 8/8 cases (mostly rejections); 5 of 192 database entries recovered so far from recorded races |
| Card grid | `tests\test_grid.py` | 10/10 structural rules; geometry documented in `config/CARD_GRID.md`, calibrated at `/grid`, scored by `tests\_grid_check.py` |
| Card names | `tests\test_names.py` | 11/11 logic cases; end to end **27/27** player names match the icon's character; staff ghosts resolve to canonical `Nin★X` |
| Storage & retention | `tests\test_storage.py` | 10/10 cases |
| Size model vs reality | `tests\_storage_estimate_check.py` | duration median −4%, whole library +22% (conservative) |
| Dashboard views | `tests\dashboard_render_check.js` (needs a server) | every view, both languages, no `undefined`/`NaN`; positive checks on category toggle, WR combo, analytics, goals, recap, rival restore |
| Coverage gaps | `tests\coverage_report.py runs\_corpus_new runs\_cc_new` | see below |
| Live throughput | — | ~28-30fps real time (temporal layer); reads/identity only post-finish |

### What is NOT validated

`coverage_report.py` exists to say this out loud rather than let a green suite
imply it. As of the last run:

- **200cc: one run.** One live 200cc race has been through the pipeline (badge,
  records lookup and goals board all resolved). One run is not validation.
- **Solo runs: none.** Zero in either corpus, and the code now asserts that a
  solo run records NO ghost delta. That assertion has never been exercised.
- **`lost_track`** (feed dies mid-race) is covered synthetically only — no
  recording of a real unplugged capture card exists.
- **Flag ids have no ground truth.** The self-audit proves the matcher is
  self-consistent, not that it picked the right country.
- **Shortcut vs no-shortcut is user-tagged**, never inferred, by design.
- 50cc/100cc are unseen too, but they carry no records and no competitive
  meaning — the report marks them minor.

## Known limitations

- Aborted runs have **no times/identities** — the source is the result screen,
  which never appears.
- Ghost (dimmed) icons can hit lookalikes at low margin (marked "?").
- Ghost user names are free text → best-effort OCR (star normalized; per-frame
  noise like "3AwSer" possible; longest read wins across frames).
- Live identity quality (1080p-upscaled captures) has not yet been calibrated
  against user ground truth — check the first finished live runs.
- Yoshi's Island has no course-currency asset in the database → default coin.
- The capture device is exclusive: watch.py, serve.py and any recorder cannot
  share the device/port simultaneously.
