# LiveTrial Release Notes Draft

Use this as the starting text for the next GitHub Release.

## Highlights

- Reworked the public README into a beginner-friendly guide with step-by-step
  setup for Windows, Linux and macOS.
- Added clearer capture-card startup commands for DirectShow, v4l2 and
  AVFoundation.
- Added dashboard improvements for Cups and Goals, including 150cc/200cc
  selectors and best-run navigation from track rows.
- Goals now focus on Nintendo staff ghosts and world-record progress.
- Storage defaults now start at 50 GB, matching the measured one-best-run-per-
  course floor for 96 courses.
- Run reports keep a fuller live log around each race for later debugging.
- Staff-ghost lap split harvesting is stricter: name, loadout, total time and
  lap sum must all match before a split is accepted.

## Install Notes

LiveTrial requires:

- Python 3.12 or newer
- ffmpeg on `PATH`
- A 1280x720-or-better capture source or recorded video
- EasyOCR model download on first run

Start with the root `README.md`. Use `docs/INSTALL.md` when a platform-specific
capture device needs extra setup.

## Validation Run

Latest local validation before release:

```text
scripts/doctor.py                                  PASS
livetrial/tests/test_temporal.py                   33/33
livetrial/tests/test_scenarios.py                  12/12
livetrial/tests/test_storage.py                    11/11
livetrial/tests/test_grid.py                       10/10
livetrial/tests/test_names.py                      12/12
livetrial/tests/test_staffsplits.py                10/10
livetrial/tests/dashboard_render_check.js 8777     PASS
git diff --check                                   PASS
```

## Known Notes

- LiveTrial is fan tooling and is not affiliated with Nintendo.
- Result screens are the source of record for accepted times.
- Capture cards are often exclusive; use OBS Virtual Camera when streaming and
  analysing at the same time.
- Review `ASSET_NOTICE.md` before publishing or mirroring game-derived assets.
