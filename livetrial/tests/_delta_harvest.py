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


def _delta_contrast(frame) -> float:
    """Spread of the delta ROI: high when glyphs are rendered strongly, low in
    the washed-out phase of the pulse or when nothing is on screen."""
    c = frame[H.DELTA_Y:H.DELTA_Y + H.DELTA_H, H.DELTA_X:H.DELTA_X + H.DELTA_W]
    if c.size == 0:
        return 0.0
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
    import numpy as _np
    return float(_np.percentile(g, 95) - _np.percentile(g, 20))


def H_ms(ms: int) -> str:
    return f"{ms // 60000}:{ms % 60000 // 1000:02d}.{ms % 1000:03d}"


def _value_of(frames: list) -> str | None:
    from collections import Counter
    vals = [H.read_clock_time(f) for f in frames]
    vals = [v for v in vals if v]
    return Counter(vals).most_common(1)[0][0] if vals else None


def _frozen(pairs: list, need: int = 8) -> list:
    """Frames of the single most-repeated clock value in this window, if it is
    repeated enough to be a freeze rather than a coincidence."""
    from collections import Counter
    vals = [v for v, _ in pairs if v]
    if not vals:
        return []
    val, n = Counter(vals).most_common(1)[0]
    if n < need:
        return []
    return [f for v, f in pairs if v == val]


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
    """Frames of each genuinely FROZEN lap-time window.

    Colour alone is not enough: the clock sits over the track, and sandy or
    yellow scenery passes the yellow test happily — Wii Daisy Circuit produced
    17 candidate windows for 2 real deltas, which is why harvested cut-outs
    showed no delta and were filed under the wrong lap and sign.

    A running clock changes every frame; a reported lap time does not. So a
    window only counts when the DECODED value is the same across it. That is
    the discriminator, and colour merely narrows the search.
    """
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
            cur.append((H.read_clock_time(fr), fr))
        elif cur is not None:
            w = _frozen(cur)
            if w:
                got.append(w)
            cur = None
    if cur:
        w = _frozen(cur)
        if w:
            got.append(w)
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
            # Keep only windows whose frozen value is one of the player's own LAP
            # times. That drops the final-lap freeze (which shows the TOTAL, not
            # a lap, and carries no delta) and any survivor of the colour test.
            # This selects WHICH frames become references; the digit geometry is
            # never fitted to them, and the clock reader that supplies the value
            # is independent of the delta reader being calibrated.
            laps_ms = ((run.get("results") or {}).get("player") or {}).get("lapTimesMs") or []
            want_clock = {H_ms(v) for v in laps_ms[:-1] if v}
            wins = [w for w in wins if _value_of(w) in want_clock] or wins
            track = ((run.get("context") or {}).get("trackName") or {}).get("trackId") or "?"
            if len(wins) != len(exp):
                # the lap<->window mapping is positional, so a mismatch means a
                # frame would be filed under the wrong lap AND the wrong sign
                print(f"  {clip.name}: {len(wins)} freeze window(s) but {len(exp)} "
                      f"delta(s) predicted — SKIPPED (mapping unsafe)")
                continue
            for k, want in enumerate(exp):
                w = wins[k]
                # The most LEGIBLE frame, not the middle one. The delta pulses,
                # and the middle of a window often lands in the washed-out white
                # phase where the glyphs barely clear the background — several
                # harvested cut-outs showed no delta at all.
                fr = max(w, key=_delta_contrast)
                sign = "-" if want < 0 else "+"
                name = f"{'neg' if want < 0 else 'pos'}_{clip.stem}_lap{k+1}.png"
                cv2.imwrite(str(OUT / name), fr)
                # the SAME frame is a frozen lap time — the clock reader needs
                # its own references and this is where they are, free
                lt = laps_ms[k] if k < len(laps_ms) else None
                if lt:
                    cname = f"clock_{clip.stem}_lap{k+1}.png"
                    cv2.imwrite(str(OUT / cname), fr)
                    man.append({"file": cname, "clip": clip.name, "lap": k + 1,
                                "track": track, "target": "clock",
                                "cc": (run.get("context") or {}).get("cc"),
                                "sign": "", "expectedMs": lt,
                                "expectedText": H_ms(lt), "windowFrames": len(w)})
                man.append({"file": name, "clip": clip.name, "lap": k + 1,
                            "target": "delta",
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
