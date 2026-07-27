"""Build the editable card-grid proposal, and stage the two reference frames.

Sources, each used for what it is actually authoritative about:

  * ICON SLOTS come from `database.json -> detection.boxSizes / anchor.offsets`.
    They are UNIFORM cells (bodies/tires/gliders all 80x50 at the same x), which
    is what a template matcher needs. The COCO boxes around the same icons are
    tight to the ARTWORK — a kart is wide, a tire small and round, a glider flat
    — so they disagree by up to 43 px in width and must not be used as slots.
  * TEXT + DIGIT geometry comes from the COCO labels, where the group rules hold
    to the pixel (lap index / lap time x-spread 0.0, digit widths spread 0.0).
  * CARD boxes come from COCO, cross-checked against every labelled frame.

Everything is stored CARD-RELATIVE, so one edit moves both owners and both
slots, and the only absolute numbers are the two card origins.

    python livetrial/tests/_grid_propose.py
    -> livetrial/config/card_grid.json   (edit at http://127.0.0.1:8777/grid)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = HERE.parent / "config"
REFS = CFG / "grid_refs"
COCO = Path(r"C:\Ai\MK8TimetrialsLiveFeed\data\MK8D Time Trials.coco")
DB = HERE.parents[1] / "MK8DX Clean Assets" / "database.json"

# Frames with both cards present and NO new-ghost shift (verified against every
# labelled placement), one per lap mode.
REF = {"3lap": "2025062717535900_s_jpg.rf.9bCS6aKazkikfJ14fFXS.jpg",
       "7lap": "2025062312333400-16851BE00BC6068871FE49D98876D6C5_jpg.rf.GS0IEzEORlNgDqxhRUxi.jpg"}

# card origins, from the labelled data (top slot; bottom = top + bottomDy)
CARD = {"3lap": {"x": 552, "y": 133, "w": 677, "h": 221, "bottomDy": 233},
        "7lap": {"x": 552, "y": 62, "w": 677, "h": 292, "bottomDy": 303}}

# COCO-fitted, converted to card-relative. Residuals were 0.0-1.0 px.
TEXT = {
    "3lap": {
        "lapIndex": {"x": 468, "y0": 77, "w": 29, "h": 29, "pitch": 44, "n": 3},
        "lapTime": {"x": 500, "y0": 76, "w": 130, "h": 28, "pitch": 44, "n": 3},
        "totalTime": {"x": 491, "y0": 15, "w": 157, "h": 33, "pitch": 0, "n": 1},
    },
    "7lap": {
        "lapIndex": {"x": 467, "y0": 60, "w": 29, "h": 29, "pitch": 32, "n": 7},
        "lapTime": {"x": 500, "y0": 59, "w": 130, "h": 28, "pitch": 32, "n": 7},
        "totalTime": {"x": 491, "y0": 12, "w": 157, "h": 33, "pitch": 0, "n": 1},
    },
}
# Name and part-name strips have no COCO class; these are the measured values
# the name strip actually ships with (9%..50% of card width) and the part-name
# rows sit on the icon rows.
STRIPS = {"name": {"x": 61, "y": 2, "w": 277, "h": 44},
          "partName": {"x": 125, "w": 227}}

# Digits: constant height, one width for numerals, one for separators, and the
# two systems are independent. "n:nn.nnn" = 8 glyphs, matching the 8 fitted slots.
DIGITS = {
    "lapTime": {"pattern": "n:nn.nnn", "h": 27, "numW": 19, "sepW": 7, "x": 500,
                "slots": [0, 19, 26, 45, 64, 71, 91, 110]},
    "totalTime": {"pattern": "n:nn.nnn", "h": 33, "numW": 22, "sepW": 8, "x": 491,
                  "slots": [0, 24, 33, 56, 79, 89, 112, 135]},
}


def main() -> int:
    if not DB.is_file():
        print(f"  database not found: {DB}")
        return 1
    det = json.loads(DB.read_text(encoding="utf-8"))["detection"]
    sizes, offs = det["boxSizes"], det["anchor"]["offsets"]

    grid = {
        "version": 1,
        "note": ("Card-relative geometry. Icon slots are the database's uniform "
                 "cells; text/digit geometry is fitted from the COCO labels. "
                 "Edit at /grid."),
        "canvas": [1280, 720],
        "layoutOffsetY": 0,
        "layoutOffsetYNewGhost": -30,
        "cards": {},
    }
    for mode in ("3lap", "7lap"):
        o = offs[mode]
        pitch = round((o["gliders"][1] - o["bodies"][1]) / 2, 1)
        grid["cards"][mode] = {
            "reference": REF[mode],
            "card": dict(CARD[mode]),
            "icons": {
                "character": {"x": o["characters"][0], "y": o["characters"][1],
                              "w": sizes["characters"][0], "h": sizes["characters"][1]},
                "flag": {"x": o["flags"][0], "y": o["flags"][1],
                         "w": sizes["flags"][0], "h": sizes["flags"][1]},
                "parts": {"x": o["bodies"][0], "y0": o["bodies"][1],
                          "w": sizes["bodies"][0], "h": sizes["bodies"][1],
                          "pitch": pitch, "n": 3,
                          "order": ["kart", "wheel", "glider"]},
            },
            "text": {
                "name": dict(STRIPS["name"]),
                "partName": {"x": STRIPS["partName"]["x"], "y0": o["bodies"][1],
                             "w": STRIPS["partName"]["w"], "h": sizes["bodies"][1],
                             "pitch": pitch, "n": 3},
                **{k: dict(v) for k, v in TEXT[mode].items()},
            },
            "digits": {k: dict(v, y0=TEXT[mode]["lapTime" if k == "lapTime" else "totalTime"]["y0"],
                               pitch=TEXT[mode]["lapTime" if k == "lapTime" else "totalTime"]["pitch"],
                               n=TEXT[mode]["lapTime" if k == "lapTime" else "totalTime"]["n"])
                       for k, v in DIGITS.items()},
        }

    REFS.mkdir(parents=True, exist_ok=True)
    for mode, name in REF.items():
        for split in ("train", "valid", "test"):
            src = COCO / split / name
            if src.is_file():
                shutil.copy2(src, REFS / f"{mode}.jpg")
                print(f"  reference {mode}: {name}")
                break
        else:
            print(f"  !! reference frame for {mode} not found ({name})")

    out = CFG / "card_grid.json"
    out.write_text(json.dumps(grid, indent=1), encoding="utf-8")
    print(f"\n  wrote {out}")
    for mode, c in grid["cards"].items():
        print(f"\n  {mode}: card {c['card']}")
        print(f"    parts slot  x={c['icons']['parts']['x']} y0={c['icons']['parts']['y0']} "
              f"{c['icons']['parts']['w']}x{c['icons']['parts']['h']} pitch={c['icons']['parts']['pitch']}")
        for k, v in c["text"].items():
            print(f"    text {k:10} x={v['x']:4} y0={v.get('y0', v.get('y')):4} "
                  f"{v['w']:4}x{v['h']:3} pitch={v.get('pitch', 0)} n={v.get('n', 1)}")
    print("\n  open http://127.0.0.1:8777/grid to adjust")
    return 0


if __name__ == "__main__":
    sys.exit(main())
