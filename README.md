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
  livetrial/        core package (engine, results, identity, templates, ...)
  dashboard/        the web UI
  config/           lap-index probe anchors
  tests/            scenario regression test + frozen fixtures
MK8DX Clean Assets/ the standard asset baseline (database.json + templates)
src/mk8_production/ the 7-segment OCR engine (workflow runtime)
scripts/            OCR workflow framework (workflow_lab*) + identity matcher
runtime/            OCR data: 7-seg digit templates, relative grid, workflows
benchmarks/         kart-config card templates (grid registration)
requirements.txt    Python deps (see notes there re: ffmpeg + easyocr models)
```

Only the files the pipeline actually loads are included (verified by import +
runtime file-open tracing); the source repo's unused code is left out. The one
exception is `MK8DX Clean Assets/`, bundled complete as the standard asset set.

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
