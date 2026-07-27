"""Does the calibrated grid beat the geometry in production?

Three configurations, scored on every result card we have:

  A  production   the shipped path: card found per frame by the lap-index probe,
                  within-card slots from database.json detection offsets
  B  hybrid       production's per-frame card localisation, re-anchored to the
                  grid: the constant offset between the two card origins is
                  measured once per (mode, slot) on the reference frames, then
                  added to the grid's own offsets and sizes. TRANSLATION only —
                  a fractional mapping would stretch the grid 3% vertically,
                  because production's box is a fixed 227-px construction
                  (yp - HEADER) while the grid's 220 is the visually tight card,
                  and the 7-px difference is padding, not card.
  C  grid-fixed   the grid's own absolute origins, top slot + bottomDy

The metric is the CROSS-BASE MARGIN, not the score. A slot a few px out still
identifies an easy part correctly; what it loses is headroom, and headroom is
what decides the lookalikes (Monster/Slim/Ancient, King Boo/Metal Mario). A
colour variant of the same base is not a competitor — production restricts the
pool to one variant per base — so the margin is measured to the nearest
genuinely different part.

    python livetrial/tests/_grid_benchmark.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
CFG = HERE.parent / "config"
RUNS = HERE.parent / "runs"
sys.path.insert(0, str(HERE.parent))

from livetrial import identity as I           # noqa: E402
from livetrial import identity_matcher as cam  # noqa: E402

GRID = json.loads((CFG / "card_grid.json").read_text(encoding="utf-8"))
GROUP = {"character": "characters", "kart": "bodies", "wheel": "tires",
         "glider": "gliders", "flag": "flags"}
FIELDS = ("character", "kart", "wheel", "glider", "flag")


def base_of(rid) -> str:
    t = str(rid or "")
    if ".0" in t:
        t = t.rsplit(".", 1)[0]
    for p in ("character_variant.", "body_variant.", "tire_variant.", "glider_variant.",
              "character.", "body.", "tire.", "glider.", "country."):
        t = t.replace(p, "")
    return t


def grid_boxes(mode: str):
    """Card-relative slots from the grid, as (x, y, w, h) per field."""
    c = GRID["cards"][mode]
    p = c["icons"]["parts"]
    out = {"character": (c["icons"]["character"]["x"], c["icons"]["character"]["y"],
                         c["icons"]["character"]["w"], c["icons"]["character"]["h"]),
           "flag": (c["icons"]["flag"]["x"], c["icons"]["flag"]["y"],
                    c["icons"]["flag"]["w"], c["icons"]["flag"]["h"])}
    for i, nm in enumerate(("kart", "wheel", "glider")):
        out[nm] = (p["x"], p["y0"] + i * p["pitch"], p["w"], p["h"])
    return out, c


_ANCHOR: dict = {}


def anchors(rd):
    """Constant (dx, dy) from a production card origin to the grid's, per
    (mode, top|bottom), measured on the reference frames."""
    if _ANCHOR:
        return _ANCHOR
    for mode, laps in (("3lap", 3), ("7lap", 7)):
        ref = CFG / "grid_refs" / f"{mode}.jpg"
        img = cv2.imread(str(ref))
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        c = GRID["cards"][mode]
        for owner in ("player", "ghost"):
            _, yv = rd._probe._best_y(rgb, owner)
            if yv is None:
                continue
            px1, py1 = rd._card_box(yv, laps)[:2]
            cands = {"top": c["card"]["y"],
                     "bottom": c["card"]["y"] + c["card"]["bottomDy"]}
            slot = min(cands, key=lambda k: abs(cands[k] - py1))
            _ANCHOR[(mode, slot)] = (c["card"]["x"] - px1, cands[slot] - py1)
    return _ANCHOR


def slots_for(cfg: str, mode: str, prod_card, rd=None):
    """Absolute (x, y, w, h) per field for one configuration."""
    key = "7laps" if mode == "7lap" else "3laps"
    px1, py1, px2, py2 = prod_card
    pw, ph = px2 - px1, py2 - py1
    if cfg == "A":
        s = cam.deploy_slot_boxes(key, pw, ph)
        fb = I.IdentityReader._FLAG_BOX
        dw, dh = cam.DEPLOY_CARD[key]
        s = dict(s)
        s["flag"] = (fb[0] / dw * pw, fb[1] / dh * ph, fb[2] / dw * pw, fb[3] / dh * ph)
        return {k: (px1 + v[0], py1 + v[1], v[2], v[3]) for k, v in s.items()}
    gb, c = grid_boxes(mode)
    gw, gh = c["card"]["w"], c["card"]["h"]
    if cfg == "B":
        cands = {"top": c["card"]["y"], "bottom": c["card"]["y"] + c["card"]["bottomDy"]}
        slot = min(cands, key=lambda k: abs(cands[k] - py1))
        dx, dy = anchors(rd).get((mode, slot), (0, 0))
        return {k: (px1 + dx + v[0], py1 + dy + v[1], v[2], v[3]) for k, v in gb.items()}
    # C: the grid's own absolute origins — pick the slot nearest this card
    cands = [c["card"]["y"], c["card"]["y"] + c["card"]["bottomDy"]]
    gy = min(cands, key=lambda v: abs(v - py1))
    return {k: (c["card"]["x"] + v[0], gy + v[1], v[2], v[3]) for k, v in gb.items()}


def lap_counts():
    out = {}
    for rp in RUNS.glob("*/report.json"):
        try:
            j = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for r in j.get("runs", []):
            out[(rp.parent, r.get("run"))] = r.get("lapCount", 3)
    for jf in RUNS.glob("_*/*.json"):
        try:
            j = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "runs" in j and "clip" in j:
            for r in j["runs"]:
                out[(jf.parent / jf.stem, r.get("run"))] = r.get("lapCount", 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    rd = I.IdentityReader()
    LAPS = lap_counts()
    frames = []
    for s in sorted(RUNS.glob("**/run_*_endscreen.jpg")):
        run = int(re.search(r"run_(\d+)_", s.name).group(1))
        frames.append((s, LAPS.get((s.parent, run), 3)))
    for m, n in (("3lap", 3), ("7lap", 7)):
        p = CFG / "grid_refs" / f"{m}.jpg"
        if p.is_file():
            frames.append((p, n))
    if a.limit:
        frames = frames[:a.limit]

    res = {c: {"margins": [], "thin": 0, "slots": 0, "ids": {}} for c in "ABC"}
    cards = 0
    for path, laps in frames:
        img = cv2.imread(str(path))
        if img is None:
            continue
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mode = "7lap" if laps == 7 else "3lap"
        for owner in ("player", "ghost"):
            cg, yv = rd._probe._best_y(rgb, owner)
            if yv is None or (owner == "ghost" and cg < 0.8):
                continue
            prod_card = rd._card_box(yv, laps)
            cards += 1
            # production restores saturation on a ghost card before matching;
            # skipping it would depress every ghost slot equally but far below
            # what the pipeline actually achieves
            work = img
            if owner == "ghost":
                x1, y1, x2, y2 = prod_card
                work = img.copy()
                gx1, gy1 = max(0, x1 - 8), max(0, y1 - 8)
                gx2, gy2 = min(img.shape[1], x2 + 8), min(img.shape[0], y2 + 8)
                work[gy1:gy2, gx1:gx2] = I._saturation_restore(img[gy1:gy2, gx1:gx2])
            for cfg in "ABC":
                boxes = slots_for(cfg, mode, prod_card, rd)
                for f in FIELDS:
                    try:
                        r = cam.identify_crop_search(work, boxes[f], GROUP[f],
                                                     search=1, topk=6)
                    except Exception:
                        continue
                    top = r.get("topk") or r.get("top3") or []
                    if not top:
                        continue
                    mine = base_of(r.get("id"))
                    rival = next((float(v) for rid, v in top[1:] if base_of(rid) != mine), None)
                    margin = (float(top[0][1]) - rival) if rival is not None else 1.0
                    res[cfg]["margins"].append(margin)
                    res[cfg]["slots"] += 1
                    res[cfg]["thin"] += (margin < 0.03)
                    res[cfg]["ids"][(str(path), owner, f)] = r.get("id")

    print(f"\n  {cards} cards from {len(frames)} frames\n")
    print(f"  {'cfg':12} {'slots':>6} {'thin<.03':>9} {'mean':>7} {'median':>7} "
          f"{'min':>7} {'p10':>7}")
    for cfg, label in (("A", "A production"), ("B", "B hybrid"), ("C", "C grid-fixed")):
        m = res[cfg]["margins"]
        if not m:
            continue
        sm = sorted(m)
        p10 = sm[max(0, int(len(sm) * 0.10) - 1)]
        print(f"  {label:12} {res[cfg]['slots']:>6} {res[cfg]['thin']:>9} "
              f"{st.mean(m):>7.4f} {st.median(m):>7.4f} {min(m):>7.4f} {p10:>7.4f}")

    # where do the configurations disagree on the ANSWER, not just the margin?
    keys = set(res["A"]["ids"]) & set(res["B"]["ids"]) & set(res["C"]["ids"])
    for cfg in ("B", "C"):
        diff = [k for k in keys if res[cfg]["ids"][k] != res["A"]["ids"][k]]
        print(f"\n  {cfg} disagrees with production on {len(diff)}/{len(keys)} slots")
        for k in diff[:12]:
            print(f"     {Path(k[0]).parent.name[:26]:26} {k[1]:6} {k[2]:9} "
                  f"A={str(res['A']['ids'][k])[:30]:30} {cfg}={res[cfg]['ids'][k]}")

    # paired comparison: per slot, which configuration had more headroom
    for cfg in ("B", "C"):
        wins = sum(1 for i, v in enumerate(res[cfg]["margins"])
                   if i < len(res["A"]["margins"]) and v > res["A"]["margins"][i] + 1e-9)
        loss = sum(1 for i, v in enumerate(res[cfg]["margins"])
                   if i < len(res["A"]["margins"]) and v < res["A"]["margins"][i] - 1e-9)
        print(f"  {cfg} vs A per-slot margin: better {wins}, worse {loss}, "
              f"equal {len(res[cfg]['margins']) - wins - loss}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
