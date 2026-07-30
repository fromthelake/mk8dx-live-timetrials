"""Check whether a LiveTrial checkout is ready to run.

This is intentionally dependency-light: it validates imports, ffmpeg, core
assets and entrypoint files without opening a capture device.
"""

from __future__ import annotations

import argparse
import importlib
import json
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "MK8DX Clean Assets"


def ok(label: str, detail: str = "") -> bool:
    print(f"ok   {label}{': ' + detail if detail else ''}")
    return True


def fail(label: str, detail: str) -> bool:
    print(f"FAIL {label}: {detail}")
    return False


def check_python() -> bool:
    v = sys.version_info
    if v >= (3, 12):
        return ok("python", f"{v.major}.{v.minor}.{v.micro}")
    return fail("python", f"need 3.12+, got {v.major}.{v.minor}.{v.micro}")


def check_module(name: str, required: bool = True) -> bool:
    try:
        mod = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001 - diagnostic should show import errors
        if required:
            return fail(name, str(exc))
        print(f"warn {name}: {exc}")
        return True
    version = getattr(mod, "__version__", None)
    return ok(name, str(version) if version else "importable")


def check_ffmpeg() -> bool:
    exe = shutil.which("ffmpeg")
    if not exe:
        return fail("ffmpeg", "not found on PATH")
    try:
        proc = subprocess.run(
            ["ffmpeg", "-version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001
        return fail("ffmpeg", str(exc))
    first = (proc.stdout or proc.stderr).splitlines()[0] if (proc.stdout or proc.stderr) else exe
    return ok("ffmpeg", first)


def check_assets() -> bool:
    db = ASSETS / "database.json"
    if not db.exists():
        return fail("assets", f"missing {db.relative_to(ROOT)}")
    try:
        data = json.loads(db.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001
        return fail("assets", f"database.json is not readable JSON: {exc}")
    version = data.get("schemaVersion")
    tracks = len((data.get("collections") or {}).get("tracks") or [])
    templates = len((data.get("collections") or {}).get("hudTemplates") or [])
    if tracks < 96 or templates < 60:
        return fail("assets", f"unexpected database contents: tracks={tracks}, hudTemplates={templates}")
    return ok("assets", f"schema {version}, {tracks} tracks, {templates} HUD templates")


def check_entrypoints() -> bool:
    missing = [
        p for p in (
            ROOT / "livetrial" / "watch.py",
            ROOT / "livetrial" / "analyze.py",
            ROOT / "livetrial" / "serve.py",
        )
        if not p.exists()
    ]
    if missing:
        return fail("entrypoints", ", ".join(str(p.relative_to(ROOT)) for p in missing))
    return ok("entrypoints", "watch.py, analyze.py, serve.py")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--no-easyocr",
        action="store_true",
        help="skip EasyOCR import; useful for dashboard-only smoke checks",
    )
    args = ap.parse_args()

    checks = [
        check_python(),
        check_module("cv2"),
        check_module("numpy"),
        check_module("PIL"),
        True if args.no_easyocr else check_module("easyocr"),
        check_ffmpeg(),
        check_assets(),
        check_entrypoints(),
    ]
    print()
    if all(checks):
        print("LiveTrial environment looks ready.")
        return 0
    print("LiveTrial environment is incomplete.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
