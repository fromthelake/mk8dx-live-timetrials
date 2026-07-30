# LiveTrial Install Guide

This guide is the longer version of the root README setup. Use it when a clean
install does not work immediately or when you need platform-specific capture
details.

LiveTrial runs directly from the repository folder. There is no app installer
and no web account. The dashboard is local and opens in your browser.

## What LiveTrial Needs

- Python 3.12 or newer
- ffmpeg available on `PATH`
- Python packages from `requirements.txt`
- The bundled `MK8DX Clean Assets/database.json`
- A 1280x720-or-better video source
- For live capture: an HDMI capture card or OBS Virtual Camera

Run all commands from the project root, the folder that contains `README.md`,
`requirements.txt`, `livetrial/`, `docs/` and `MK8DX Clean Assets/`.

## Windows

### 1. Open PowerShell

Open the project folder in File Explorer. Click the address bar, type
`powershell`, then press Enter. PowerShell should open in the project folder.

### 2. Install Python and ffmpeg

```powershell
winget install Python.Python.3.12
winget install Gyan.FFmpeg
```

Close PowerShell and open it again after installing. This refreshes the command
search path.

Check both tools:

```powershell
python --version
ffmpeg -version
```

Expected:

- Python prints version `3.12` or newer.
- ffmpeg prints a version banner.

### 3. Create the virtual environment

```powershell
python -m venv .venv
```

This creates a local `.venv` folder. It keeps LiveTrial's Python packages
separate from the rest of your computer.

### 4. Install Python packages

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The EasyOCR dependency can take a while because it installs PyTorch.

### 5. Run the doctor

```powershell
.\.venv\Scripts\python.exe scripts\doctor.py
```

Continue when it prints:

```text
LiveTrial environment looks ready.
```

### 6. Find the capture card

```powershell
.\.venv\Scripts\python.exe livetrial\watch.py --list-devices
```

Look for the capture card name in the output.

### 7. Start LiveTrial

Example:

```powershell
.\.venv\Scripts\python.exe livetrial\watch.py --dshow-name "UGREEN 35287" --port 8777 --lan
```

Replace `UGREEN 35287` with the exact name from the device list.

Open:

```text
http://127.0.0.1:8777/
```

## Linux

These examples are for Ubuntu or Debian.

### 1. Install system packages

```sh
sudo apt update
sudo apt install python3 python3-venv ffmpeg v4l-utils
```

Check the tools:

```sh
python3 --version
ffmpeg -version
v4l2-ctl --version
```

### 2. Create the virtual environment

```sh
python3 -m venv .venv
```

### 3. Install Python packages

```sh
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

### 4. Run the doctor

```sh
./.venv/bin/python scripts/doctor.py
```

### 5. Find the capture card

```sh
v4l2-ctl --list-devices
```

Pick the matching device path, usually something like `/dev/video0` or
`/dev/video2`.

### 6. Start LiveTrial

```sh
./.venv/bin/python livetrial/watch.py --capture-format v4l2 --capture-input /dev/video0 --capture-size 1280x720 --capture-fps 30 --port 8777 --lan
```

Replace `/dev/video0` if your device list showed another path.

Open:

```text
http://127.0.0.1:8777/
```

If the capture card is already used by OBS, close OBS or use OBS Virtual Camera
as the input device.

## macOS

### 1. Install Homebrew

If `brew --version` does not work, install Homebrew first. Then open Terminal in
the project folder.

### 2. Install Python and ffmpeg

```sh
brew install python ffmpeg
```

Check the tools:

```sh
python3 --version
ffmpeg -version
```

### 3. Create the virtual environment

```sh
python3 -m venv .venv
```

### 4. Install Python packages

```sh
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

### 5. Run the doctor

```sh
./.venv/bin/python scripts/doctor.py
```

### 6. Find the capture card

```sh
./.venv/bin/python livetrial/watch.py --capture-format avfoundation --list-devices
```

The device list uses numeric indexes. LiveTrial only needs the video input.

### 7. Start LiveTrial

```sh
./.venv/bin/python livetrial/watch.py --capture-format avfoundation --capture-input "0" --capture-size 1280x720 --capture-fps 30 --port 8777 --lan
```

Replace `"0"` with the right video input index if needed.

Open:

```text
http://127.0.0.1:8777/
```

## Offline Video Analysis

Use this when you have an MP4/MKV/MOV file instead of a live capture card.

Windows:

```powershell
.\.venv\Scripts\python.exe livetrial\analyze.py "C:\path\to\race.mp4" --out livetrial\runs\analysis
```

Linux/macOS:

```sh
./.venv/bin/python livetrial/analyze.py "/path/to/race.mp4" --out livetrial/runs/analysis
```

Then open the dashboard without capture:

Windows:

```powershell
.\.venv\Scripts\python.exe livetrial\serve.py --port 8777 --lan
```

Linux/macOS:

```sh
./.venv/bin/python livetrial/serve.py --port 8777 --lan
```

## OBS Virtual Camera

Use OBS Virtual Camera when you want OBS and LiveTrial at the same time.

The clean setup is:

```text
Switch -> capture card -> OBS -> OBS Virtual Camera -> LiveTrial
```

Do not send the full OBS program scene if it includes stream overlays. Send the
clean game source.

Windows example:

```powershell
.\.venv\Scripts\python.exe livetrial\watch.py --dshow-name "OBS Virtual Camera" --port 8777 --lan
```

Linux example:

```sh
v4l2-ctl --list-devices
./.venv/bin/python livetrial/watch.py --capture-format v4l2 --capture-input /dev/videoX --capture-size 1280x720 --capture-fps 30 --port 8777 --lan
```

macOS example:

```sh
./.venv/bin/python livetrial/watch.py --capture-format avfoundation --list-devices
./.venv/bin/python livetrial/watch.py --capture-format avfoundation --capture-input "N" --capture-size 1280x720 --capture-fps 30 --port 8777 --lan
```

Replace `/dev/videoX` or `"N"` with the Virtual Camera device.

## Troubleshooting

### `python` or `python3` is not found

Install Python and reopen the terminal. On Windows, try `py -3.12 --version`.
On Linux/macOS, use `python3`.

### `ffmpeg` is not found

Install ffmpeg and reopen the terminal. `ffmpeg -version` must work before
LiveTrial can capture or record clips.

### The capture card is black

- Check the HDMI cable.
- Check that the Switch is awake.
- Try another USB port.
- Close OBS or any other capture program.
- Confirm the capture device is sending at least 1280x720.

### The device is busy

Capture devices are often exclusive. Only one program can own them. Close the
other program or route through OBS Virtual Camera.

### EasyOCR download fails

Run the install again later or from a network that allows Python package/model
downloads. The models are stored in `~/.EasyOCR`.

### The dashboard opens but no races appear

- Confirm the preview shows the game feed.
- Start from Time Trials.
- Let the game show the result screen after finishing.
- Keep the terminal running.

## Verification Commands

Run these before reporting a release as ready:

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
