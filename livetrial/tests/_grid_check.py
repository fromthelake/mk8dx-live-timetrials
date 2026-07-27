"""Score a saved card grid against the reference frames.

Two independent measures, because the grid feeds two different consumers:

  * ICON slots are judged by the MATCHER: crop at the slot, identify, report the
    score and the margin over the runner-up. A slot that is 3 px out still
    identifies correctly on an easy part and fails on a lookalike, so the margin
    matters more than the hit.
  * DIGIT slots are judged against the COCO boxes on the same frame, per slot,
    in pixels. That is the only place a ':' being 2 px left is visible.

    python livetrial/tests/_grid_check.py [--mode 3lap|7lap|both]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
CFG = HERE.parent / "config"
COCO = Path(r"C:\Ai\MK8TimetrialsLiveFeed\data\MK8D Time Trials.coco")
sys.path.insert(0, str(HERE.parent))

from livetrial import identity as I           # noqa: E402
from livetrial import identity_matcher as cam  # noqa: E402

GROUP = {"character": "characters", "kart": "bodies", "wheel": "tires",
         "glider": "gliders", "flag": "flags"}
DIGIT_CATS = tuple(f"digit_{d}" for d in range(10)) + ("digit_colon", "digit_dot")


def coco_boxes(ref_name: str) -> dict:
    out: dict = {}
    for split in ("train", "valid", "test"):
        f = COCO / split / "_annotations.coco.json"
        if not f.is_file():
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in j["categories"]}
        ids = {im["id"]: im["file_name"] for im in j["images"]}
        for a in j["annotations"]:
            if ids.get(a["image_id"]) == ref_name:
                out.setdefault(cats[a["category_id"]], []).append(
                    [float(v) for v in a["bbox"]])
    return out


def rows(g: dict) -> list:
    n = int(g.get("n", 1) or 1)
    y0 = g.get("y0", g.get("y", 0))
    return [{"x": g["x"], "y": y0 + i * g.get("pitch", 0), "w": g["w"], "h": g["h"]}
            for i in range(n)]


def check(mode: str, grid: dict) -> int:
    c = grid["cards"][mode]
    ref = CFG / "grid_refs" / f"{mode}.jpg"
    img = cv2.imread(str(ref))
    if img is None:
        print(f"  no reference frame for {mode}")
        return 1
    laps = 7 if mode == "7lap" else 3
    rd = I.IdentityReader()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # which owner is on top, from the frame itself
    ys = {}
    for owner in ("player", "ghost"):
        _, yv = rd._probe._best_y(rgb, owner)
        if yv is not None:
            ys[owner] = rd._card_box(yv, laps)[1]
    top_owner = min(ys, key=ys.get) if ys else "ghost"
    print(f"\n=== {mode}   reference {ref.name}")
    print(f"    top card = {top_owner}   (card y: "
          + ", ".join(f"{o}={v}" for o, v in sorted(ys.items(), key=lambda t: t[1])) + ")")

    work = cam.prepare_work(img) if hasattr(cam, "prepare_work") else img
    fails = 0
    for slot_i, oy in enumerate([c["card"]["y"], c["card"]["y"] + c["card"]["bottomDy"]]):
        owner = top_owner if slot_i == 0 else ("ghost" if top_owner == "player" else "player")
        ox = c["card"]["x"]
        print(f"\n    -- {owner} card at y={oy}")
        boxes = [("character", c["icons"]["character"])]
        for i, nm in enumerate(c["icons"]["parts"].get("order", ["kart", "wheel", "glider"])):
            boxes.append((nm, rows(c["icons"]["parts"])[i]))
        boxes.append(("flag", c["icons"]["flag"]))
        for field, b in boxes:
            box = (ox + b["x"], oy + b.get("y", b.get("y0", 0)), b["w"], b["h"])
            try:
                r = cam.identify_crop_search(work, box, GROUP[field], search=1, topk=5)
            except Exception as e:  # noqa: BLE001
                print(f"       {field:10} ERROR {e}")
                fails += 1
                continue
            top = r.get("topk") or r.get("top3") or []
            # The margin that matters is against a DIFFERENT part, not against
            # another colour of the same one. Production restricts the pool to
            # one variant per base, so an Inkling Boy losing 0.01 to Inkling Boy
            # (cyan) can never produce a wrong read, while losing 0.01 to Metal
            # Mario would. Same distinction the identity self-audit makes.
            def base(rid: str) -> str:
                t = str(rid or "")
                if ".0" in t:                     # character_variant.x.070_cyan
                    t = t.rsplit(".", 1)[0]
                return t.replace("character_variant.", "").replace("body_variant.", "")                         .replace("character.", "").replace("body.", "")
            mine = base(r.get("id"))
            rival = next(((rid, float(v)) for rid, v in top[1:] if base(rid) != mine), None)
            margin = (float(top[0][1]) - rival[1]) if rival else 1.0
            same = len(top) > 1 and base(top[1][0]) == mine
            flag = "  <-- THIN" if margin < 0.03 else ""
            note = f"   (nearest other: {str(rival[0])[:28]})" if same and rival else ""
            print(f"       {field:10} {str(r.get('id'))[:34]:34} score {r.get('score', 0):.3f} "
                  f"margin {margin:+.3f}{flag}{note}")
            if margin < 0.03:
                fails += 1

    # ---- digits vs the COCO ground truth on this same frame
    ann = coco_boxes(c["reference"])
    dig = [(k, b) for k in DIGIT_CATS for b in ann.get(k, [])]
    if not dig:
        print("\n    (no digit labels for this reference frame)")
        return fails
    for which, key in (("lapTime", "lap_time"), ("totalTime", "total_time")):
        d = (c.get("digits") or {}).get(which)
        base = (c.get("text") or {}).get(which)
        if not d or not base or not ann.get(key):
            continue
        print(f"\n    -- digit slots: {which}  (h={d['h']} numW={d['numW']} sepW={d['sepW']})")
        pat = d["pattern"]
        # ground-truth rows, top to bottom, and the grid's rows
        gt_rows = sorted(ann[key], key=lambda b: b[1])
        gr_rows = rows(base)
        worst = 0.0
        for ri, gt in enumerate(gt_rows[:len(gr_rows)]):
            inside = sorted([(k, b) for k, b in dig
                             if gt[1] - 4 <= b[1] and b[1] + b[3] <= gt[1] + gt[3] + 4
                             and gt[0] - 4 <= b[0] <= gt[0] + gt[2] + 4],
                            key=lambda t: t[1][0])
            if len(inside) != len(pat):
                continue
            for si, (k, b) in enumerate(inside):
                gx = c["card"]["x"] + d["x"] + d["slots"][si]
                dx = gx - b[0]
                gw = d["sepW"] if pat[si] in ":." else d["numW"]
                dw = gw - b[2]
                worst = max(worst, abs(dx))
                if ri == 0:
                    kind = "sep" if pat[si] in ":." else "num"
                    mark = "   <-- off" if abs(dx) >= 2 else ""
                    print(f"       slot {si} {kind} '{pat[si]}'  grid x={gx:7.1f} "
                          f"label x={b[0]:7.1f}  dx {dx:+5.1f}   w {gw:4.1f} vs {b[2]:4.1f} "
                          f"dw {dw:+4.1f}{mark}")
        print(f"       worst |dx| across all rows: {worst:.1f} px")
        if worst >= 2:
            fails += 1
    return fails


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="both", choices=("3lap", "7lap", "both"))
    a = ap.parse_args()
    grid = json.loads((CFG / "card_grid.json").read_text(encoding="utf-8"))
    modes = ("3lap", "7lap") if a.mode == "both" else (a.mode,)
    bad = sum(check(m, grid) for m in modes)
    print(f"\n{'=' * 66}\n  concerns: {bad}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
