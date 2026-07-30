# GitHub Release Checklist

Use this checklist before making LiveTrial public or tagging a new release.

## 1. Decide What Ships

- Decide whether `MK8DX Clean Assets/` stays in the repository, ships as a
  separate release asset, or is omitted with clear instructions.
- Confirm `ASSET_NOTICE.md` explains the asset model accurately.
- Confirm `LICENSE` only describes the LiveTrial source code and original docs.
- Do not ship private footage, personal run clips, local logs or temporary
  runtime output.
- If you attach screenshots or demo clips, confirm you are allowed to publish
  that captured media.

## 2. Check Repository Hygiene

Generated and local files should stay out of git:

- `livetrial/runs/`
- `runs/`
- `.EasyOCR/`
- `runtime/`
- local logs
- local screenshots
- temporary corpus output

Before release, inspect:

```sh
git status --short
git diff --check
```

Also search for private machine details:

```sh
rg "C:\\\\Users|/Users/|192\\.168\\.|10\\.0\\.|UGREEN|api[_-]?key|token|secret" .
```

The UGREEN example is allowed in docs only when it is clearly an example.

## 3. Check The README Like A New User

The root `README.md` should answer, in this order:

1. What LiveTrial does.
2. What the user needs before starting.
3. How to download the project.
4. How to install on Windows.
5. How to install on Linux.
6. How to install on macOS.
7. How to start live capture.
8. How to open the dashboard.
9. How to analyze a recorded video.
10. Where to look when something fails.

Read it once as if you have never used Python before. Any missing assumption
should be fixed in the README or `docs/INSTALL.md`.

## 4. Cross-Platform Install Smoke

Windows:

- `python --version` reports Python 3.12 or newer.
- `ffmpeg -version` works.
- `.\.venv\Scripts\python.exe scripts\doctor.py` passes.
- `watch.py --list-devices` lists DirectShow devices.
- `watch.py --dshow-name "<capture card>" --port 8777` starts the dashboard.

Linux:

- `python3 --version` reports Python 3.12 or newer.
- `ffmpeg -version` works.
- `v4l2-ctl --list-devices` sees the capture card.
- `./.venv/bin/python scripts/doctor.py` passes.
- `watch.py --capture-format v4l2 --capture-input /dev/video0` starts.

macOS:

- `python3 --version` reports Python 3.12 or newer.
- `ffmpeg -version` works.
- `watch.py --capture-format avfoundation --list-devices` lists inputs.
- `./.venv/bin/python scripts/doctor.py` passes.
- `watch.py --capture-format avfoundation --capture-input "0"` starts.

Offline analysis:

- `livetrial/analyze.py` works on a recorded MP4.
- `livetrial/serve.py` can open the saved run dashboard without capture.

## 5. Validation Gates

Run these before tagging a release:

Windows:

```powershell
.\.venv\Scripts\python.exe scripts\doctor.py
.\.venv\Scripts\python.exe livetrial\tests\test_temporal.py
.\.venv\Scripts\python.exe livetrial\tests\test_scenarios.py
.\.venv\Scripts\python.exe livetrial\tests\test_storage.py
.\.venv\Scripts\python.exe livetrial\tests\test_grid.py
.\.venv\Scripts\python.exe livetrial\tests\test_names.py
.\.venv\Scripts\python.exe livetrial\tests\test_staffsplits.py
```

Linux/macOS:

```sh
./.venv/bin/python scripts/doctor.py
./.venv/bin/python livetrial/tests/test_temporal.py
./.venv/bin/python livetrial/tests/test_scenarios.py
./.venv/bin/python livetrial/tests/test_storage.py
./.venv/bin/python livetrial/tests/test_grid.py
./.venv/bin/python livetrial/tests/test_names.py
./.venv/bin/python livetrial/tests/test_staffsplits.py
```

For changes touching video/capture, result reading, identity matching or event
timing, also run:

```sh
python livetrial/tests/replay_corpus.py --out runs/_corpus_new --jobs 4
python livetrial/tests/coverage_report.py runs/_corpus_new
python livetrial/tests/_identity_card_audit.py runs/_corpus_new
```

For dashboard changes, run the render check against a local server:

```sh
node livetrial/tests/dashboard_render_check.js 8777
```

## 6. Dashboard Smoke

Start the server and check:

- `/` loads.
- `/api/live` returns JSON.
- `/api/runs` returns saved runs without internal debug sessions.
- The preview image appears when a capture is active.
- Cups shows 150cc and 200cc.
- Goals opens best runs from track rows.
- Storage shows the 50 GB default budget and recommendation text.

## 7. Public Caveats To Keep Visible

The README or linked docs should clearly say:

- Fan project, not affiliated with Nintendo.
- Result screen is the source of record for accepted times.
- Live HUD events are useful context, but final times come from the result card.
- Goals compare against Nintendo staff ghosts and world records; world-record
  goals should not guess when bundled record data looks stale.
- Capture devices are often exclusive.
- OBS Virtual Camera is the recommended route when streaming and analysing at
  the same time.
- EasyOCR downloads models on first run.

## 8. Tag And Release

Before tagging:

```sh
git status --short
git log --oneline -5
```

Suggested tag flow:

```sh
git tag -a vX.Y.Z -m "LiveTrial vX.Y.Z"
git push origin main
git push origin vX.Y.Z
```

GitHub release notes should include:

- What changed for users.
- Any capture or OS-specific notes.
- Required Python version.
- Whether assets are bundled or separate.
- Known limitations.
- Validation commands that passed.

Start from `docs/RELEASE_NOTES_DRAFT.md` and update it with the final tag,
date and validation output.
