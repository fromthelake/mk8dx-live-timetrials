# LiveTrial — standalone MK8DX time-trial analyzer

Reads Mario Kart 8 Deluxe time-trial result screens from an HDMI **capture
card** (or a recorded video): track, cc, laps, lap/total times, kart loadout
and player/ghost identities — live, with a browser dashboard and auto-recorded
clips. Fully self-contained: this folder is copyable/zippable and has no
dependency on the development repo it was extracted from.

## Layout

```
livetrial/        the application
  watch.py          live capture-card entry point (+ dashboard + clip recorder)
  analyze.py        offline: run the pipeline over a recorded video
  serve.py          dashboard HTTP server (started by watch.py)
  livetrial/        core package:
    engine.py         temporal state machine (menu -> arm -> race -> finish)
    runner.py         per-frame pipeline: result read + identity + consensus
    results.py        result-screen reader (grid y-alignment + lap-sum accept)
    ocr.py            minimal 7-segment OCR engine (fixed grid + segment decode)
    identity.py       character/kart/wheel/glider/flag reader
    identity_matcher.py  the icon matcher (masked-RGB against Clean Assets)
    templates.py      HUD template matching (countdown, laps, coins, banners)
    data/             OCR data: 7-seg digit templates, relative grid, kart templates
  dashboard/        the web UI
  config/           lap-index probe anchors
  tests/            result-screen scenarios (frozen fixtures), the temporal
                    trigger regression, and the clip-corpus replay harness
MK8DX Clean Assets/ the standard asset baseline (database.json + icon images)
requirements.txt    Python deps (see notes there re: ffmpeg + easyocr models)
```

Purpose-built and lean: the OCR is a single `ocr.py` (~750 lines) rather than a
generic node-graph framework. Everything the product runs lives under
`livetrial/`; the only bundled data outside it is `MK8DX Clean Assets/`, kept
complete as the standard asset set.

## Setup

```sh
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Windows; use bin/pip on *nix
```

Also install **ffmpeg** and put it on PATH (capture + clip recording). On first
run easyocr downloads its models (~100MB) to `~/.EasyOCR`.

## Run

Live from a capture card (list device names with `--list-devices`):

```sh
.venv/Scripts/python livetrial/watch.py --dshow-name "UGREEN 35287" --port 8777 --lan
```

Then open the dashboard at <http://127.0.0.1:8777/> (the `--lan` flag also
prints a phone/tablet URL). The browser is a pure viewer — the analysis runs in
`watch.py`; closing the tab does not stop it. Clips are written to
`livetrial/runs/<session>/` as crash-safe MKV, remuxed to MP4 on stop.

### Disk space

Recording one clip per run fills a disk quickly, so clips are kept to a budget
(default 20 GB) with a **protect-then-trim** policy: pinned clips, the latest
new record per track, the fastest run per track and the newest N recordings
survive; the rest go oldest-first. Protected clips are never deleted to meet
the budget — if they don't fit, you get a warning instead. Below the free-space
floor (default 5 GB) recording stops rather than filling the disk.

Every run that reaches a result screen also saves a **~270 KB end-screen still**
(`run_NN_endscreen.jpg`) with the times, both loadouts and the banner. It is
never deleted by the retention policy, so it outlives the clip — and
`recordVideo: false` keeps only the stills (all 96 courses ≈ 26 MB instead of
tens of GB).

Everything is on the dashboard's **Storage** tab (usage, per-file plan with the
reason each clip is kept, pin buttons, dry-run preview), stored in
`livetrial/config/storage.json`. The **Cups** tab shows which courses you
already have a time on and where your latest run set a record. See
`livetrial/HOW_IT_WORKS.md` §11.1–11.2.

Offline over a recorded video:

```sh
.venv/Scripts/python livetrial/analyze.py "path/to/run.mp4" --out livetrial/runs/analysis
```

## Verify the install

```sh
.venv/Scripts/python livetrial/tests/test_scenarios.py   # 12/12 cells pass
.venv/Scripts/python livetrial/tests/test_temporal.py    # 29/29 cases pass
```

- **`test_scenarios.py`** — the 12-cell result-screen regression (all layouts:
  3/7 laps × win/lose/solo × new-ghost offset) through the real OCR pipeline
  against frozen frame fixtures.
- **`test_temporal.py`** — the trigger regression: arming, pause/resume, quit,
  restart, HUD dropout, a dropped GO signal, phantom events. Drives the state
  machine with scripted correlation scores, so it needs no video and runs in a
  second.

Both must pass before an engine change lands. For a change that could affect
real footage, also diff the clip corpus:

```sh
python livetrial/tests/replay_corpus.py --out runs/_corpus_base --jobs 4   # before
python livetrial/tests/replay_corpus.py --out runs/_corpus_new  --jobs 4   # after
python livetrial/tests/replay_corpus.py --compare runs/_corpus_base runs/_corpus_new
```

It replays every recorded clip under `livetrial/runs/*/clip_*.mp4` (or any
clips given with `--clips`) through the full pipeline and fails on any change
to context, lap count, abort reason or result times. Add `--audit` to also
report live race HUD that no run covers — a race the state machine never
armed. See `livetrial/HOW_IT_WORKS.md` §13.

Identity has two further gates, both of which must pass:

```sh
python livetrial/tests/_identity_card_audit.py runs/_corpus   # real frames
python livetrial/tests/_golden_audit.py                       # captured assets
```

The first checks every icon read against the **card's own printed names**; the
second audits the **golden templates** (references captured from your capture
card — see §8.0-golden) for self-match, uniqueness, agreement with the Clean
Assets database and a sane cut-out. Grow the golden library with:

```sh
python livetrial/tests/_golden_harvest.py runs/_corpus [--dry-run]
```

which stores a slot crop only when the card's printed name confirms the read.

## Reference docs

- [`docs/IDENTITY_MATCHING.md`](docs/IDENTITY_MATCHING.md) — the identity
  (loadout) matcher: grid geometry (scenarios → card box → slots, scale),
  the masked-RGB core matcher, per-category discriminators, the self-audit
  proof, and the validation gate.
