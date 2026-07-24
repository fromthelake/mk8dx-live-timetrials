"""Regenerate the scenario regression fixtures + manifest (test_scenarios.py).

For each cell it extracts one settled result frame from a real capture-card
clip, saves it as scenario_fixtures/<cell>.png, runs the probe + reader, and
freezes the observed slot / offset / times into scenarios.json. It refuses to
freeze a cell whose observed outcome (WIN/LOSE/SOLO) or lap-sum disagrees with
the declared expectation, so a bad frame can't silently poison the baseline.

Add a cell: append one row to CELLS (name, lapCount, expected outcome, clip)
and re-run:  python livetrial/tests/build_scenarios.py

Cells cover lap(3/7) x outcome(WIN/LOSE/SOLO) x offset(0/-30). All 12 reachable
combinations were captured live on 2026-07-23 (offset -30 = a new ghost/record
was created; a LOSE can still be off-30 when you beat your own PB while losing
to a faster loaded ghost).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import livetrial.results as R  # noqa: E402

SLOT_Y = {3: {"top": 208, "bottom": 441}, 7: {"top": 122, "bottom": 424}}

# (cell name, lap count, expected outcome, source clip relative to repo root)
CELLS = [
    ("3lap_win_off0",   3, "WIN",  "livetrial/runs/live_20260723_213155/clip_222232_run04.mp4"),
    ("3lap_win_off30",  3, "WIN",  "livetrial/runs/live_20260722_212017/clip_215757_run02.mp4"),
    ("3lap_lose_off0",  3, "LOSE", "livetrial/runs/live_20260723_200535/clip_202726_run01.mp4"),
    ("3lap_lose_off30", 3, "LOSE", "livetrial/runs/live_20260722_201954/clip_202010.mp4"),
    ("3lap_solo_off0",  3, "SOLO", "livetrial/runs/live_20260723_213155/clip_221924_run03.mp4"),
    ("3lap_solo_off30", 3, "SOLO", "livetrial/runs/live_20260723_213155/clip_215923_run02.mp4"),
    ("7lap_win_off0",   7, "WIN",  "livetrial/runs/live_20260723_171331/clip_174846_run01.mp4"),
    ("7lap_win_off30",  7, "WIN",  "livetrial/runs/live_20260723_200535/clip_203329_run04.mp4"),
    ("7lap_lose_off0",  7, "LOSE", "livetrial/runs/live_20260723_213155/clip_214329_run01.mp4"),
    ("7lap_lose_off30", 7, "LOSE", "livetrial/runs/live_20260723_213155/clip_223604_run06.mp4"),
    ("7lap_solo_off0",  7, "SOLO", "livetrial/runs/live_20260723_213155/clip_223140_run05.mp4"),
    ("7lap_solo_off30", 7, "SOLO", "livetrial/runs/live_20260722_220502/clip_221004_run01.mp4"),
]

REPO = HERE.parent.parent


def _offset_label(y, lc, slot):
    base = SLOT_Y[lc][slot]
    return "off-30" if abs(y - (base - 30)) < abs(y - base) else "off-0"


def _best_frame(clip, lc, probe):
    cap = cv2.VideoCapture(str(REPO / clip))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    best, best_c = None, -1.0
    for frac in (0.995, 0.98, 0.96, 0.94, 0.91, 0.88, 0.84):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * frac))
        ok, f = cap.read()
        if not ok:
            continue
        f = cv2.resize(f, (1280, 720))
        cp, _, _ = probe._match_slot(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), "player", lc)
        if cp > best_c:
            best_c, best = cp, f
    cap.release()
    return best


def main():
    reader = R.ResultReader()
    fx = HERE / "scenario_fixtures"
    fx.mkdir(exist_ok=True)
    manifest, bad = [], 0
    for name, lc, exp, clip in CELLS:
        f = _best_frame(clip, lc, reader._probe)
        if f is None:
            print(f"MISSING {name}: {clip}")
            bad += 1
            continue
        cv2.imwrite(str(fx / f"{name}.png"), f)
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        cp, yp, ps = reader._probe._match_slot(rgb, "player", lc)
        cg, yg, gs = reader._probe._match_slot(rgb, "ghost", lc)
        out = reader.read(f, lc, name)
        p, g = out.get("player") or {}, out.get("ghost") or {}
        got = "SOLO" if cg < 0.7 else ("WIN" if ps == "top" else "LOSE")
        ok = (got == exp and p.get("lapSumOk") and out.get("accepted")
              and (exp == "SOLO" or g.get("lapSumOk")))
        if not ok:
            print(f"!! REFUSING {name}: exp {exp} got {got} "
                  f"psum={p.get('lapSumOk')} gsum={g.get('lapSumOk')} acc={out.get('accepted')}")
            bad += 1
            continue
        manifest.append({
            "cell": name, "lapCount": lc, "outcome": exp,
            "png": f"scenario_fixtures/{name}.png",
            "playerSlot": ps, "playerOffset": _offset_label(yp, lc, ps),
            "ghostSlot": (gs if cg >= 0.7 else None),
            "playerMs": p.get("totalMs"),
            "ghostMs": (g.get("totalMs") if exp != "SOLO" else None),
            "sourceClip": clip,
        })
        print(f"{name:16s} {got:4s} p={p.get('totalMs')} "
              f"g={g.get('totalMs') if exp != 'SOLO' else None} OK")
    (HERE / "scenarios.json").write_text(json.dumps(manifest, indent=1))
    print(f"\n{len(manifest)}/{len(CELLS)} cells frozen, {bad} problems")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
