"""Seed a card-grid proposal from the COCO labels, fitted to the group rules.

The grid has been wrong three times (icon slots, the name strip's left edge, the
name strip's right edge) because each region was tuned on its own. The labels
already contain ~15k boxes across 164 frames, so instead of guessing we FIT the
structure the layout actually has:

  * body / tire / glider icons      -> left-aligned, equal size, equal pitch
  * the part-name text beside them  -> same rows
  * lap indexes                     -> left-aligned, equal size, equal pitch
  * lap times                       -> same rows
  * digits                          -> constant height; one width for numerals,
                                       another for ':' and '.'; slot N of every
                                       lap time shares an x

Only the TOP card is fitted. The bottom is the same geometry plus a global dy,
which is reported here and stays adjustable in the calibrator.

    python livetrial/tests/_grid_seed.py [--out livetrial/config/card_grid_seed.json]
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COCO = Path(r"C:\Ai\MK8TimetrialsLiveFeed\data\MK8D Time Trials.coco")
OUT = HERE.parent / "config" / "card_grid_seed.json"

ICONS = ("character_icon", "kart_icon", "wheel_icon", "glider_icon", "flag_icon")
DIGITS = tuple(f"digit_{d}" for d in range(10)) + ("digit_colon", "digit_dot")


def load():
    """image key -> {category: [bbox...]}, plus the image's own size."""
    out = {}
    for split in ("train", "valid", "test"):
        f = COCO / split / "_annotations.coco.json"
        if not f.is_file():
            continue
        j = json.loads(f.read_text(encoding="utf-8"))
        cats = {c["id"]: c["name"] for c in j["categories"]}
        meta = {im["id"]: im for im in j["images"]}
        for a in j["annotations"]:
            k = (split, a["image_id"])
            e = out.setdefault(k, {"file": COCO / split / meta[a["image_id"]]["file_name"],
                                   "wh": (meta[a["image_id"]]["width"],
                                          meta[a["image_id"]]["height"]), "b": {}})
            bb = tuple(float(v) for v in a["bbox"])
            e["b"].setdefault(cats[a["category_id"]], []).append(bb)
    return out


def _inside(box, card, slack=6.0):
    x, y, w, h = box
    cx, cy, cw, ch = card
    return (x >= cx - slack and y >= cy - slack
            and x + w <= cx + cw + slack and y + h <= cy + ch + slack)


def _fit_series(boxes):
    """Left-aligned, equal-size, equal-pitch fit over rows sorted by y."""
    if not boxes:
        return None
    bs = sorted(boxes, key=lambda b: b[1])
    xs = [b[0] for b in bs]
    ws = [b[2] for b in bs]
    hs = [b[3] for b in bs]
    ys = [b[1] for b in bs]
    pitch = (st.mean([ys[i + 1] - ys[i] for i in range(len(ys) - 1)])
             if len(ys) > 1 else 0.0)
    return {
        "n": len(bs),
        "x": round(st.mean(xs), 1), "y0": round(ys[0], 1),
        "w": round(st.mean(ws), 1), "h": round(st.mean(hs), 1),
        "pitch": round(pitch, 1),
        "residual": {                       # how well the rule actually holds
            "x_spread": round(max(xs) - min(xs), 1),
            "w_spread": round(max(ws) - min(ws), 1),
            "h_spread": round(max(hs) - min(hs), 1),
            "pitch_spread": round(
                (max(ys[i + 1] - ys[i] for i in range(len(ys) - 1))
                 - min(ys[i + 1] - ys[i] for i in range(len(ys) - 1))), 1) if len(ys) > 2 else 0.0,
        },
    }


def _digit_model(digit_boxes, rows):
    """Constant height; one width for numerals, one for ':'/'.'; per-row the
    slots are ordered left to right and slot N shares an x across rows."""
    num = [b for c, b in digit_boxes if c not in ("digit_colon", "digit_dot")]
    sep = [b for c, b in digit_boxes if c in ("digit_colon", "digit_dot")]
    if not num:
        return None
    by_row = collections.defaultdict(list)
    for c, b in digit_boxes:
        # assign to the nearest row centre
        cy = b[1] + b[3] / 2
        r = min(range(len(rows)), key=lambda i: abs(cy - (rows[i][1] + rows[i][3] / 2)))
        by_row[r].append((c, b))
    slots, cols = [], collections.defaultdict(list)
    for r, items in by_row.items():
        for i, (c, b) in enumerate(sorted(items, key=lambda t: t[1][0])):
            cols[i].append((c, b))
    for i in sorted(cols):
        xs = [b[0] for _, b in cols[i]]
        ws = [b[2] for _, b in cols[i]]
        kinds = {("sep" if c in ("digit_colon", "digit_dot") else "num") for c, _ in cols[i]}
        slots.append({"slot": i, "kind": sorted(kinds)[0] if len(kinds) == 1 else "mixed",
                      "x": round(st.mean(xs), 1), "w": round(st.mean(ws), 1),
                      "x_spread": round(max(xs) - min(xs), 1), "n": len(xs)})
    return {
        "height": round(st.mean([b[3] for b in num]), 1),
        "numeral_w": round(st.mean([b[2] for b in num]), 1),
        "sep_w": round(st.mean([b[2] for b in sep]), 1) if sep else None,
        "numeral_w_spread": round(max(b[2] for b in num) - min(b[2] for b in num), 1),
        "sep_w_spread": (round(max(b[2] for b in sep) - min(b[2] for b in sep), 1)
                         if sep else None),
        "slots": slots,
    }


def build(entry, laps: int):
    b = entry["b"]
    cards = {}
    for owner, key in (("player", "player_timetrail_box"), ("ghost", "ghost_timetrail_box")):
        if b.get(key):
            cards[owner] = b[key][0]
    if len(cards) != 2:
        return None
    top_owner = min(cards, key=lambda o: cards[o][1])
    bot_owner = "ghost" if top_owner == "player" else "player"
    top, bot = cards[top_owner], cards[bot_owner]

    out = {
        "laps": laps, "file": entry["file"].name, "canvas": list(entry["wh"]),
        "topOwner": top_owner,
        "card": {"x": round(top[0], 1), "y": round(top[1], 1),
                 "w": round(top[2], 1), "h": round(top[3], 1)},
        "bottomDy": round(bot[1] - top[1], 1),
        "bottomDx": round(bot[0] - top[0], 1),
        "groups": {}, "digits": {},
    }
    # icons: character and flag are singletons, the other three are the series
    for name in ICONS:
        got = [x for x in b.get(name, []) if _inside(x, top)]
        if not got:
            continue
        if name in ("kart_icon", "wheel_icon", "glider_icon"):
            continue
        x, y, w, h = got[0]
        out["groups"][name] = {"n": 1, "x": round(x, 1), "y0": round(y, 1),
                               "w": round(w, 1), "h": round(h, 1), "pitch": 0.0}
    trio = []
    for name in ("kart_icon", "wheel_icon", "glider_icon"):
        trio += [x for x in b.get(name, []) if _inside(x, top)]
    if trio:
        out["groups"]["part_icons"] = _fit_series(trio)

    idx = [x for x in b.get("lap_index", []) if _inside(x, top)]
    out["groups"]["lap_index"] = _fit_series(idx)
    lt = [x for x in b.get("lap_time", []) if _inside(x, top)]
    out["groups"]["lap_time"] = _fit_series(lt)
    tt = [x for x in b.get("total_time", []) if _inside(x, top)]
    if tt:
        out["groups"]["total_time"] = _fit_series(tt)

    # digits, split into the two independent systems
    dig = [(c, x) for c in DIGITS for x in b.get(c, []) if _inside(x, top)]
    if lt:
        rows = sorted(lt, key=lambda r: r[1])
        lap_d = [(c, x) for c, x in dig if any(_inside(x, r, 4) for r in rows)]
        out["digits"]["lap_time"] = _digit_model(lap_d, rows)
    if tt:
        tot_d = [(c, x) for c, x in dig if _inside(x, tt[0], 4)]
        out["digits"]["total_time"] = _digit_model(tot_d, [tt[0]])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    data = load()
    if not data:
        print(f"  no COCO annotations under {COCO}")
        return 1
    picks = {}
    for k, e in data.items():
        b = e["b"]
        if not (b.get("player_timetrail_box") and b.get("ghost_timetrail_box")):
            continue
        n = len(b.get("lap_index", []))
        laps = 3 if n == 6 else (7 if n == 14 else None)
        if laps is None:
            continue
        # prefer the frame with the most digit annotations — the richest label
        score = sum(len(b.get(c, [])) for c in DIGITS)
        if laps not in picks or score > picks[laps][0]:
            picks[laps] = (score, k)

    seed = {"source": str(COCO), "cards": {}}
    for laps, (score, k) in sorted(picks.items()):
        got = build(data[k], laps)
        if not got:
            continue
        seed["cards"][f"{laps}lap"] = got
        g = got["groups"]
        print(f"\n=== {laps}-lap  {got['file']}   ({score} digit boxes)")
        print(f"    top card {got['card']}   bottom dy {got['bottomDy']}  dx {got['bottomDx']}")
        for nm, v in g.items():
            if not v:
                continue
            r = v.get("residual", {})
            print(f"    {nm:14} n={v['n']} x={v['x']:7.1f} y0={v['y0']:6.1f} "
                  f"{v['w']:6.1f}x{v['h']:5.1f} pitch={v['pitch']:6.1f}"
                  + (f"   spread x{r.get('x_spread',0)} w{r.get('w_spread',0)} "
                     f"h{r.get('h_spread',0)} p{r.get('pitch_spread',0)}" if r else ""))
        for which, d in got["digits"].items():
            if not d:
                continue
            print(f"    digits/{which}: h={d['height']} numeral_w={d['numeral_w']} "
                  f"sep_w={d['sep_w']}  (spread num {d['numeral_w_spread']}, "
                  f"sep {d['sep_w_spread']})  {len(d['slots'])} slots")
            print("       " + "  ".join(f"{s['slot']}:{s['kind'][:3]}@{s['x']:.0f}"
                                        f"w{s['w']:.0f}±{s['x_spread']:.0f}" for s in d["slots"]))

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(seed, indent=1), encoding="utf-8")
    print(f"\n  wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
