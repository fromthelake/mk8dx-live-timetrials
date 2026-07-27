"""Validate the in-race delta reader against the result cards.

Ground truth costs nothing here: the delta the game shows at lap N is exactly
(player cumulative - ghost cumulative) at that crossing, and both owners' lap
times are already read off the result card with the lap sum closed. So every
recorded ghost run carries its own answer key, on a completely independent
path from the HUD digits.

Confirmed by hand before this was automated: DS Rosalina's Ice World showed
+0:13.772 and +0:16.428, Mario Kart Stadium 200cc showed -0:00.355, and the
cards predict exactly those three.

The final lap is excluded — the game shows no delta there (the result screen
carries that comparison).

    python livetrial/tests/_hudtimes_check.py [--clips ...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
sys.path.insert(0, str(HERE.parent))

from livetrial import hudtimes as H  # noqa: E402

STEP = 2          # every other frame: the window is ~90 frames, so still ~45 votes


def expected(run: dict) -> list:
    """Signed ms the game should show at each NON-final lap crossing."""
    res = run.get("results") or {}
    p = (res.get("player") or {}).get("lapTimesMs")
    g = (res.get("ghost") or {}).get("lapTimesMs")
    if not p or not g or len(p) != len(g) or any(v is None for v in p + g):
        return []
    out, cp, cg = [], 0, 0
    for i in range(len(p) - 1):           # final lap shows no delta
        cp += p[i]
        cg += g[i]
        out.append(cp - cg)
    return out


def scan(clip: Path) -> list:
    """Every delta the clip shows, one per display window.

    TRIGGERED by the frozen yellow lap time, which appears at the same instant
    as the delta and is far easier to detect (the clock reader is exact on every
    clip tested). Blind scanning needed dist == 0 as a stand-in presence test,
    and that rejected real reads: Sunshine Airport's +0:03.278 was decoded
    perfectly on 3 frames and thrown away by a frames >= 4 gate. With the window
    supplying the presence test, near-misses can vote too.
    """
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        return []
    found, cur = [], None
    i = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        i += 1
        if i % STEP:
            continue
        if fr.shape[1] != 1280 or fr.shape[0] != 720:
            fr = cv2.resize(fr, (1280, 720), interpolation=cv2.INTER_AREA)
        if H.clock_is_lap_time(fr):
            if cur is None:
                cur = {"n": 0, "deltas": []}
            cur["n"] += 1
            d = H.read_delta(fr)
            if d and d.get("dist", 9) <= 1:
                cur["deltas"].append(d)
        elif cur is not None:
            if cur["n"] >= 8:                    # a real freeze, not a flicker
                v = H.vote(cur["deltas"], max_dist=1)
                if v:
                    found.append(v)
            cur = None
    if cur and cur["n"] >= 8:
        v = H.vote(cur["deltas"], max_dist=1)
        if v:
            found.append(v)
    cap.release()
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", nargs="*")
    a = ap.parse_args()

    jobs = []
    for rp in sorted(RUNS.glob("live_*/report.json")):
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        by_run = {r.get("run"): r for r in rep.get("runs", [])}
        for clip in sorted(rp.parent.glob("clip_*_run*.mp4")):
            m = re.search(r"_run(\d+)", clip.name)
            if not m:
                continue
            run = by_run.get(int(m.group(1)))
            if run:
                jobs.append((clip, run))
    if a.clips:
        want = {Path(c).name for c in a.clips}
        jobs = [j for j in jobs if j[0].name in want]
    if not jobs:
        print("  no live clips with a report found")
        return 0

    total = hits = misses = 0
    for clip, run in jobs:
        exp = expected(run)
        ctx = run.get("context") or {}
        track = (ctx.get("trackName") or {}).get("trackId") or "?"
        if not exp:
            print(f"  --   {clip.name[:28]:28} {track[:26]:26} solo or unread ghost — skipped")
            continue
        got = scan(clip)
        gv = [g["ms"] for g in got]
        print(f"\n  {clip.name[:28]:28} {track[:26]:26} {ctx.get('cc')}cc")
        print(f"     cards predict : {[f'{v/1000:+.3f}' for v in exp]}")
        print(f"     HUD showed    : {[g['text'] for g in got]}")
        for k, want_ms in enumerate(exp, start=1):
            total += 1
            near = [g for g in got if abs(g["ms"] - want_ms) <= 1]
            if near:
                hits += 1
                print(f"     lap {k}: ok   {near[0]['text']}  "
                      f"({near[0]['frames']}/{near[0]['of']} frames)")
            else:
                misses += 1
                print(f"     lap {k}: MISS expected {want_ms/1000:+.3f}, not found")
        for g in got:
            if not any(abs(g["ms"] - v) <= 1 for v in exp):
                print(f"     extra: {g['text']} — the cards do not predict this")
    print("\n" + "=" * 68)
    print(f"  deltas predicted by the result cards: {total}   read correctly: {hits}   "
          f"missed: {misses}")
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
