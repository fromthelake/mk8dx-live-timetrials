# Contributing

Thanks for helping improve LiveTrial.

## Development Setup

Follow [`docs/INSTALL.md`](docs/INSTALL.md), then run the lightweight gates:

```sh
python livetrial/tests/test_temporal.py
python livetrial/tests/test_scenarios.py
python livetrial/tests/test_storage.py
python livetrial/tests/test_grid.py
python livetrial/tests/test_names.py
python livetrial/tests/test_staffsplits.py
```

## Pull Requests

- Keep changes scoped to one behavior or bug.
- Include the command output for the tests you ran.
- Do not commit local run output, EasyOCR model files, personal recordings or
  per-machine settings.
- For capture, timing, OCR or identity changes, run the relevant corpus/audit
  commands from the release checklist.

## Reporting Data Issues

If a result read, loadout match or track read is wrong, include:

- Platform and capture path: Windows/dshow, Linux/v4l2, macOS/avfoundation,
  OBS Virtual Camera, or offline video.
- Resolution and frame rate.
- The generated `report.json`.
- The end-screen still and evidence crops, when available.

Do not publish private footage unless you have permission to share it.
