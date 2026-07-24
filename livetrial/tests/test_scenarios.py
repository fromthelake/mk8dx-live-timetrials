"""Scenario regression test for the result-screen slot detection + reading.

The capture card puts each result card at a FIXED position determined by a
small set of scenario dimensions:

    lap count : 3 (normal) | 7 (Baby Park)
    outcome   : WIN  (player top,  ghost bottom)
                LOSE (player bottom, ghost top)
                SOLO (single player card, no ghost)
    offset    : off-0  (no new ghost)
                off-30 (a NEW ghost / record was created -> footer shifts -30px)

All 12 reachable cells were validated end-to-end on real capture-card clips
(2026-07-23). This test freezes one settled result frame per cell as a PNG
fixture (scenario_fixtures/) plus the expected slot / offset / times
(scenarios.json), and asserts that:

  * the discrete lap-index probe locates the player (and, unless SOLO, the
    ghost) in the expected slot at the expected offset, and
  * ResultReader.read() returns the same lap-sum-closing times, accepted.

A future change to results.py / engine.py that silently breaks scenario
detection (wrong slot, wrong offset, misread time, phantom/dropped ghost)
fails here. Run:  python livetrial/tests/test_scenarios.py

To add a cell: add a row to CELLS in build_scenarios.py and re-run it; it
extracts the frame + refreshes scenarios.json. Do NOT hand-edit the manifest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # livetrial/ (the package root)

import livetrial.results as R  # noqa: E402

# fixed lap-1 circle y per physical slot (mirrors _LapIndexProbe.SLOT_CIRCLE_Y);
# used only to label which offset a matched y corresponds to
SLOT_Y = {3: {"top": 208, "bottom": 441}, 7: {"top": 122, "bottom": 424}}


def _offset_label(y: int, lap_count: int, slot: str) -> str:
    base = SLOT_Y[lap_count][slot]
    return "off-30" if abs(y - (base - 30)) < abs(y - base) else "off-0"


def run() -> int:
    manifest = json.loads((HERE / "scenarios.json").read_text())
    reader = R.ResultReader()
    fails = []
    for c in manifest:
        name, lc, outcome = c["cell"], c["lapCount"], c["outcome"]
        img = cv2.imread(str(HERE / c["png"]))
        if img is None:
            fails.append(f"{name}: fixture missing ({c['png']})")
            continue
        if img.shape[:2] != (720, 1280):
            img = cv2.resize(img, (1280, 720))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        cp, yp, ps = reader._probe._match_slot(rgb, "player", lc)
        cg, yg, gs = reader._probe._match_slot(rgb, "ghost", lc)
        got_outcome = "SOLO" if cg < 0.7 else ("WIN" if ps == "top" else "LOSE")
        out = reader.read(img, lc, name)
        p = out.get("player") or {}
        g = out.get("ghost") or {}

        errs = []
        if got_outcome != outcome:
            errs.append(f"outcome {got_outcome}!={outcome}")
        if ps != c["playerSlot"]:
            errs.append(f"playerSlot {ps}!={c['playerSlot']}")
        if _offset_label(yp, lc, ps) != c["playerOffset"]:
            errs.append(f"offset {_offset_label(yp, lc, ps)}!={c['playerOffset']}")
        if p.get("totalMs") != c["playerMs"]:
            errs.append(f"playerMs {p.get('totalMs')}!={c['playerMs']}")
        if not p.get("lapSumOk"):
            errs.append("player lap-sum not closing")
        if not out.get("accepted"):
            errs.append("not accepted")
        if outcome == "SOLO":
            if g:
                errs.append(f"phantom ghost {g.get('totalMs')}")
        else:
            if gs != c["ghostSlot"]:
                errs.append(f"ghostSlot {gs}!={c['ghostSlot']}")
            if g.get("totalMs") != c["ghostMs"]:
                errs.append(f"ghostMs {g.get('totalMs')}!={c['ghostMs']}")
            if not g.get("lapSumOk"):
                errs.append("ghost lap-sum not closing")

        if errs:
            fails.append(f"{name}: " + "; ".join(errs))
            print(f"  FAIL {name:16s} {'; '.join(errs)}")
        else:
            gtxt = "solo" if outcome == "SOLO" else f"g={g.get('totalMs')}"
            print(f"  ok   {name:16s} {got_outcome:4s} {c['playerOffset']:6s} "
                  f"p={p.get('totalMs')} {gtxt}")

    n = len(manifest)
    print(f"\nscenario regression: {n - len(fails)}/{n} cells pass")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(run())
