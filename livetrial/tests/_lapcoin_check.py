"""Does the calibrated lap/coin grid decode the reference frames correctly?

The harvest wrote what each crop SHOULD read; this decodes them with the grid
as saved and prints every disagreement. It calls hudtimes.decode_glyph — the
same function the readers use — rather than a likeness of it, so a pass here
means the placement is right, not that two similar implementations agree.

    python livetrial/tests/_lapcoin_check.py [--target lap|coins]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

CFG = HERE.parent / "config"
REFS = CFG / "lapcoin_refs"


def load_grid(target: str) -> dict:
    return json.loads((CFG / f"{target}_grid.json").read_text(encoding="utf-8"))


def digit_model(g: dict):
    """The per-field glyph model: the canonical seven plus whatever the grid
    overrides. The lap and coin counters draw '1' centred, so they name the two
    central verticals; nothing else lights them."""
    from livetrial import clock as C
    from livetrial import hudtimes as H
    digits = {d: set(p) for d, p in C.DIGITS.items()}
    for d, pat in (g.get("digits") or {}).items():
        digits[d] = set(pat)
    used = set().union(*digits.values())
    segs = {k: v for k, v in H.SEG_ALL.items() if k in used}
    return segs, digits


def read(frame_bgr, g: dict, segs, digits) -> str | None:
    """Every column of one field, at the best of a +-1 nudge — the same search
    the readers do, so a one-pixel capture wobble is not a failure."""
    from livetrial import hudtimes as H
    rx, ry, rw, rh = g["roi"]
    crop = frame_bgr[int(ry):int(ry + rh), int(rx):int(rx + rw)]
    if crop.shape[0] < rh or crop.shape[1] < rw:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    best = None
    for dy in (0, -1, 1):
        for dx in (0, -1, 1):
            out, tot = "", 0
            for col in g["columns"]:
                d, dist, _c = H.decode_glyph(gray, g, col, dx, dy, segs, digits)
                if d is None:
                    out = None
                    break
                out += d
                tot += dist
            if out is not None and (best is None or tot < best[1]):
                best = (out, tot)
    return best[0] if best else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", choices=("lap", "coins", "both"), default="both")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    man = json.loads((REFS / "manifest.json").read_text(encoding="utf-8"))
    targets = ("lap", "coins") if a.target == "both" else (a.target,)
    bad_total = 0
    for target in targets:
        g = load_grid(target)
        segs, digits = digit_model(g)
        rows = [m for m in man if m["target"] == target]
        ok = 0
        print(f"\n  {target}  ({len(g['columns'])} column(s), "
              f"roi {g['roi']}, '1' = {sorted(digits['1'])})\n")
        for m in sorted(rows, key=lambda r: r["expectedText"]):
            f = cv2.imread(str(REFS / m["file"]))
            if f is None:
                print(f"    ??   {m['file']}  unreadable")
                continue
            if f.shape[1] != 1280 or f.shape[0] != 720:
                f = cv2.resize(f, (1280, 720))
            got = read(f, g, segs, digits)
            # the lap counter's expected text carries the denominator ("5/7"),
            # which is a different reader — compare the numerator only
            want = m["expectedText"].split("/")[0] if target == "lap" else m["expectedText"]
            good = got == want
            ok += good
            print(f"    {'ok  ' if good else 'FAIL'} want {want:>3}  got "
                  f"{str(got):>4}   {m['file']}")
        print(f"\n  {target}: {ok}/{len(rows)} decode correctly")
        bad_total += len(rows) - ok
    if bad_total:
        print(f"\n  {bad_total} disagreement(s) — adjust at /deltagrid and re-run")
    else:
        print("\n  every reference decodes to what the card says it should")
    return 1 if bad_total else 0


if __name__ == "__main__":
    sys.exit(main())
