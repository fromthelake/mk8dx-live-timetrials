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
  tests/            scenario regression test + frozen fixtures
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

Offline over a recorded video:

```sh
.venv/Scripts/python livetrial/analyze.py "path/to/run.mp4" --out livetrial/runs/analysis
```

## Verify the install

```sh
.venv/Scripts/python livetrial/tests/test_scenarios.py
```

Runs the 12-cell scenario regression (all result-screen layouts: 3/7 laps ×
win/lose/solo × new-ghost offset) through the real OCR pipeline against frozen
fixtures. Expect `12/12 cells pass`.

## Reference docs

- [`docs/IDENTITY_MATCHING.md`](docs/IDENTITY_MATCHING.md) — the identity
  (loadout) matcher: grid geometry (scenarios → card box → slots, scale),
  the masked-RGB core matcher, per-category discriminators, the self-audit
  proof, and the validation gate.
