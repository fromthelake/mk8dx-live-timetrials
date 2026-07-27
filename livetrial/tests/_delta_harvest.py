"""Collect one representative frame per delta window from every recorded race.

Each frame is saved with the value the RESULT CARDS predict for it, so the
calibrator can show you the right answer beside the decode without that answer
ever feeding back into the geometry.

Frames are grouped by SIGN: '-' is narrower than '+', so every digit after it
sits a few px further left, and the two need their own columns.

    python livetrial/tests/_delta_harvest.py
    -> livetrial/config/delta_refs/{+,-}_<clip>_lap<N>.png + manifest.json
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"
OUT = HERE.parent / "config" / "delta_refs"
sys.path.insert(0, str(HERE.parent))

from livetrial import hudtimes as H  # noqa: E402


def expected(run: dict) -> list:
    res = run.get("results") or {}
    p = (res.get("player") or {}).get("lapTimesMs")
    g = (res.get("ghost") or {}).get("lapTimesMs")
    if not p or not g or len(p) != len(g) or any(v is None for v in p + g):
        return []
    out, cp, cg = [], 0, 0
    for i in range(len(p) - 1):
        cp += p[i]
        cg += g[i]
        out.append(cp - cg)
    return out


def windows(clip: Path) -> list:
    """Middle frame of each frozen-lap-time window — the delta is up then."""
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        return []
    got, cur, i = [], None, 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        i += 1
        if i % 2:
            continue
        if fr.shape[1] != 1280 or fr.shape[0] != 720:
            fr = cv2.resize(fr, (1280, 720), interpolation=cv2.INTER_AREA)
        if H.clock_is_lap_time(fr):
            if cur is None:
                cur = []
            cur.append(fr)
        elif cur is not None:
            if len(cur) >= 8:
                got.append(cur)
            cur = None
    if cur and len(cur) >= 8:
        got.append(cur)
    cap.release()
    return got


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    man = []
    for rp in sorted(RUNS.glob("live_*/report.json")):
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        by_run = {r.get("run"): r for r in rep.get("runs", [])}
        for clip in sorted(rp.parent.glob("clip_*_run*.mp4")):
            m = re.search(r"_run(\d+)", clip.name)
            run = by_run.get(int(m.group(1))) if m else None
            if not run:
                continue
            exp = expected(run)
            if not exp:
                continue
            wins = windows(clip)
            track = ((run.get("context") or {}).get("trackName") or {}).get("trackId") or "?"
            for k, want in enumerate(exp):
                if k >= len(wins):
                    print(f"  {clip.name}: lap {k+1} predicted {want/1000:+.3f} "
                          f"but only {len(wins)} window(s) found")
                    continue
                w = wins[k]
                # a frame from the middle of the window, past the fade-in
                fr = w[len(w) // 2]
                sign = "-" if want < 0 else "+"
                name = f"{'neg' if want < 0 else 'pos'}_{clip.stem}_lap{k+1}.png"
                cv2.imwrite(str(OUT / name), fr)
                man.append({"file": name, "clip": clip.name, "lap": k + 1,
                            "track": track, "cc": (run.get("context") or {}).get("cc"),
                            "sign": sign, "expectedMs": want,
                            "expectedText": f"{sign}{abs(want)//60000}:"
                                            f"{abs(want)%60000//1000:02d}."
                                            f"{abs(want)%1000:03d}",
                            "windowFrames": len(w)})
                print(f"  {name:44} {man[-1]['expectedText']:>12}  {track}")
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    pos = sum(1 for m in man if m["sign"] == "+")
    print(f"\n  {len(man)} reference frames  ({pos} positive, {len(man)-pos} negative)")
    print(f"  -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
