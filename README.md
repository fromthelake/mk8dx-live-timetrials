# LiveTrial

LiveTrial reads Mario Kart 8 Deluxe Time Trial races from a capture card or a
recorded video. It creates a browser dashboard with your runs, lap times,
player setup, ghost setup, records, goals, clips and end-screen evidence.

It is meant for players who want to track Time Trial progress locally without
manually typing every result.

LiveTrial is fan tooling. It is not affiliated with Nintendo.

## What You Get

- Live dashboard in your browser at `http://127.0.0.1:8777/`
- Automatic run detection from the game feed
- Track, cc class, lap count, lap times and total time
- Player and ghost loadout detection
- Result-screen stills for every finished run
- Optional video clips per run
- Cups and Goals views for 150cc and 200cc
- Export files for sharing or later database import

## Before You Start

You need:

1. A computer running Windows, Linux or macOS.
2. Python 3.12 or newer.
3. ffmpeg.
4. A Nintendo Switch connected to the computer through an HDMI capture card, or
   a recorded video file.
5. At least 720p video. 1280x720 or higher is required.
6. Enough disk space. The default video budget is 50 GB. If you disable video
   clips, LiveTrial keeps only small end-screen stills.

The first run can download EasyOCR models of about 100 MB. That is normal.

## Download The Project

Choose one of these options.

Option A: Download ZIP from GitHub

1. Open the GitHub repository page.
2. Click `Code`.
3. Click `Download ZIP`.
4. Extract the ZIP somewhere simple, for example:
   - Windows: `C:\LiveTrial`
   - Linux/macOS: `~/LiveTrial`
5. Open a terminal in that folder.

Option B: Use git

```sh
git clone https://github.com/fromthelake/mk8dx-live-timetrials.git LiveTrial
cd LiveTrial
```

All commands below must be run from the project folder.

## Install On Windows

Open PowerShell in the project folder.

1. Install Python and ffmpeg:

```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```

2. Close PowerShell and open it again. This refreshes `PATH`.

3. Check that Python and ffmpeg work:

```powershell
python --version
ffmpeg -version
```

4. Create the local Python environment:

```powershell
python -m venv .venv
```

5. Install LiveTrial's Python packages:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

6. Check the install:

```powershell
.\.venv\Scripts\python.exe scripts\doctor.py
```

If the doctor says `LiveTrial environment looks ready.`, continue below.

## Install On Linux

These commands are for Ubuntu or Debian. Other distributions need equivalent
packages for Python 3.12, venv, ffmpeg and v4l tools.

1. Install system packages:

```sh
sudo apt update
sudo apt install python3 python3-venv ffmpeg v4l-utils
```

2. Check that Python and ffmpeg work:

```sh
python3 --version
ffmpeg -version
```

3. Create the local Python environment:

```sh
python3 -m venv .venv
```

4. Install LiveTrial's Python packages:

```sh
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

5. Check the install:

```sh
./.venv/bin/python scripts/doctor.py
```

If the doctor says `LiveTrial environment looks ready.`, continue below.

## Install On macOS

The easiest route is Homebrew. If you do not have Homebrew yet, install it first
from the Homebrew website, then open Terminal in the project folder.

1. Install Python and ffmpeg:

```sh
brew install python ffmpeg
```

2. Check that Python and ffmpeg work:

```sh
python3 --version
ffmpeg -version
```

3. Create the local Python environment:

```sh
python3 -m venv .venv
```

4. Install LiveTrial's Python packages:

```sh
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

5. Check the install:

```sh
./.venv/bin/python scripts/doctor.py
```

If the doctor says `LiveTrial environment looks ready.`, continue below.

## Start Live Capture

Connect the Switch to the capture card and make sure the game picture is visible
to the computer. Start Mario Kart 8 Deluxe and go to Time Trials.

### Windows Capture Card

1. List video devices:

```powershell
.\.venv\Scripts\python.exe livetrial\watch.py --list-devices
```

2. Find your capture card name in the output.

3. Start LiveTrial. Example for a UGREEN card:

```powershell
.\.venv\Scripts\python.exe livetrial\watch.py --dshow-name "UGREEN 35287" --port 8777 --lan
```

If your card has a different name, replace `UGREEN 35287` with the name from
the device list.

### Linux Capture Card

1. List video devices:

```sh
v4l2-ctl --list-devices
```

2. Pick the matching `/dev/videoX` device.

3. Start LiveTrial:

```sh
./.venv/bin/python livetrial/watch.py --capture-format v4l2 --capture-input /dev/video0 --capture-size 1280x720 --capture-fps 30 --port 8777 --lan
```

If your capture card is not `/dev/video0`, replace it with the right device.

### macOS Capture Card

1. List AVFoundation devices:

```sh
./.venv/bin/python livetrial/watch.py --capture-format avfoundation --list-devices
```

2. Pick the video input number.

3. Start LiveTrial:

```sh
./.venv/bin/python livetrial/watch.py --capture-format avfoundation --capture-input "0" --capture-size 1280x720 --capture-fps 30 --port 8777 --lan
```

If your capture card has another index, replace `"0"` with that index.

## Open The Dashboard

After `watch.py` starts, open:

```text
http://127.0.0.1:8777/
```

Keep the terminal window open. Closing the browser tab does not stop LiveTrial,
but closing the terminal does.

Use the dashboard tabs:

- `Runs`: every detected race and its result card.
- `Cups`: which tracks already have a recorded time.
- `Goals`: Nintendo ghost and world-record progress.
- `Storage`: clip budget, cleanup plan and recording settings.

When a race finishes, keep the result screen visible for a few seconds. LiveTrial
reads the final times and identities from that screen.

## Analyze A Recorded Video Instead

You can use LiveTrial without a live capture card if you already have a video.

Windows:

```powershell
.\.venv\Scripts\python.exe livetrial\analyze.py "C:\path\to\race.mp4" --out livetrial\runs\analysis
```

Linux/macOS:

```sh
./.venv/bin/python livetrial/analyze.py "/path/to/race.mp4" --out livetrial/runs/analysis
```

To review saved runs without opening a capture card:

Windows:

```powershell
.\.venv\Scripts\python.exe livetrial\serve.py --port 8777 --lan
```

Linux/macOS:

```sh
./.venv/bin/python livetrial/serve.py --port 8777 --lan
```

Then open `http://127.0.0.1:8777/`.

## Storage And Clips

By default, LiveTrial records clips and keeps them inside a 50 GB budget. The
cleanup policy protects important clips first:

1. Pinned clips.
2. Latest new-record clip per track and cc.
3. Fastest run per track and cc.
4. Newest clips from recent practice.
5. Older unprotected clips, deleted first when cleanup is needed.

Protected clips are not deleted just to satisfy the budget. If the protected
set is too large, the Storage tab shows a warning.

Every finished run also saves an end-screen still. Those stills are tiny and
are not deleted by clip cleanup.

For all 96 courses, one best run each currently needs about 50 GB with the
measured local clip size. The dashboard recommends about 61 GB when also
keeping recent practice clips.

## Running Together With OBS

Most capture cards can only be opened by one program at a time. If OBS already
uses the card, let OBS own the card and send a clean game feed to LiveTrial
through OBS Virtual Camera.

Use this shape:

```text
Switch -> capture card -> OBS -> OBS Virtual Camera -> LiveTrial
```

Important: send the clean game source, not the full OBS program scene. If the
program scene includes overlays, LiveTrial may read the overlay as part of the
game image.

Windows example:

```powershell
.\.venv\Scripts\python.exe livetrial\watch.py --dshow-name "OBS Virtual Camera" --port 8777 --lan
```

## Common Problems

`python` is not found:

Install Python, then close and reopen the terminal. On Linux/macOS use
`python3` instead of `python`.

`ffmpeg` is not found:

Install ffmpeg and close and reopen the terminal. `ffmpeg -version` must work.

The capture card does not appear:

Try another USB port, close OBS or other capture software, then list devices
again. Capture devices are often exclusive.

The dashboard opens but no race starts:

Make sure the preview shows the game feed, not a menu overlay or black screen.
The game should be in Time Trials. The input should be at least 1280x720.

The first run is slow:

EasyOCR may be downloading or loading its models. This is expected once.

Track names or ghost names are imperfect:

LiveTrial treats the result screen as the source of truth for accepted times.
Names use OCR and icon matching. Keep the result screen visible long enough for
the reader to settle.

## Verify Before A GitHub Release

Run these from a clean environment before tagging or publishing a release.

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

For deeper release checks, use:

- `docs/GITHUB_RELEASE_CHECKLIST.md`
- `docs/RELEASE_NOTES_DRAFT.md`
- `docs/INSTALL.md`
- `livetrial/HOW_IT_WORKS.md`
- `docs/IDENTITY_MATCHING.md`

## Project Layout

```text
livetrial/watch.py          live capture and dashboard server
livetrial/analyze.py        analyze a recorded video
livetrial/serve.py          dashboard-only server for saved runs
livetrial/dashboard/        browser UI
livetrial/livetrial/        core reader and matcher code
livetrial/config/           detection geometry and calibration files
livetrial/tests/            regression tests and audits
MK8DX Clean Assets/         game database and image assets used by the matcher
docs/                       installation, release and technical docs
scripts/doctor.py           install checker
```

## Public Sharing Notes

The LiveTrial source code and original documentation are MIT-licensed. Game
derived assets are separate; read `ASSET_NOTICE.md` before publishing a public
repository, ZIP or release package.

Generated run output should not be committed:

- `livetrial/runs/`
- `runs/`
- `.EasyOCR/`
- local logs and temporary runtime files

Before sharing, check that the repository contains no private footage, usernames,
local paths, API keys or local network addresses.
