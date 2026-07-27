"""Do the recorded in-race HUD times match what the result cards say?

Ground truth costs nothing: the delta at lap N is exactly
`player cumulative - ghost cumulative`, and the lap time is the player's own lap
— both already read off the result card with the lap sum closed. So every
recorded ghost run carries its own answer key, on a path completely independent
of the HUD digits.

This checks what the ENGINE RECORDED. It used to re-derive the trigger here,
which was a second implementation that drifted from production: it scanned on
colour alone, and colour fires on sandy scenery (17 candidate windows for 2 real
deltas on Wii Daisy Circuit), so its score described code that does not ship.
Two bugs hid behind that — a lap report labelled with the wrong lap, and every
sign inverted on capture-card footage while the digits were perfect.

    python livetrial/tests/replay_corpus.py --out runs/_corpus --jobs 4
    python livetrial/tests/_hudtimes_check.py runs/_corpus [more dirs...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent / "runs"


def _clock(ms: int) -> str:
    return f"{ms // 60000}:{ms % 60000 // 1000:02d}.{ms % 1000:03d}"


def _signed(ms: int) -> str:
    s = abs(ms)
    return f"{'+' if ms >= 0 else '-'}{s // 60000}:{s % 60000 // 1000:02d}.{s % 1000:03d}"


def expected(run: dict) -> list:
    """(lap, lap time, signed delta) per NON-final crossing. delta is None for a
    solo run — the game shows none, so recording one would be a bug."""
    p = (run.get("player") or {}).get("lapTimesMs") or []
    g = (run.get("ghost") or {}).get("lapTimesMs") or []
    if not p or len(p) < 2 or any(v is None for v in p):
        return []
    has_ghost = bool(g) and len(g) == len(p) and not any(v is None for v in g)
    out, cp, cg = [], 0, 0
    for i in range(len(p) - 1):
        cp += p[i]
        cg += g[i] if has_ghost else 0
        out.append((i + 1, p[i], (cp - cg) if has_ghost else None))
    return out


def recorded(run: dict) -> dict:
    """What the engine actually put in the run, keyed by lap."""
    out: dict = {"lapTime": {}, "delta": {}}
    for e in run.get("hudTimes") or []:
        if e.get("type") in out and e.get("lap") is not None:
            out[e["type"]][e["lap"]] = e
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*", default=[str(RUNS / "_corpus_fin3")])
    a = ap.parse_args()

    lt_ok = lt_n = d_ok = d_n = 0
    problems: list[str] = []
    for d in a.dirs:
        for f in sorted(Path(d).glob("*.json")):
            try:
                j = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "runs" not in j or "clip" not in j:
                continue
            for run in j["runs"]:
                if run.get("aborted"):
                    continue
                exp = expected(run)
                if not exp:
                    continue
                got = recorded(run)
                head = f"{j['clip'][:28]:28} run{run.get('run')}"
                for lap, lap_ms, delta_ms in exp:
                    want = _clock(lap_ms)
                    e = got["lapTime"].get(lap)
                    lt_n += 1
                    if e and e.get("text") == want:
                        lt_ok += 1
                    else:
                        problems.append(f"{head} lap{lap} time {want} -> "
                                        f"{(e or {}).get('text', 'NOT RECORDED')}")
                    if delta_ms is None:
                        continue
                    d_n += 1
                    e = got["delta"].get(lap)
                    if e and e.get("ms") == delta_ms:
                        d_ok += 1
                    else:
                        problems.append(f"{head} lap{lap} delta {_signed(delta_ms)} -> "
                                        f"{(e or {}).get('text', 'NOT RECORDED')}")
                # a delta the cards do NOT predict is worse than a missing one:
                # a solo run, or a lap past the last non-final one, must have none
                for lap in got["delta"]:
                    if lap > len(exp) or (exp and exp[min(lap, len(exp)) - 1][2] is None):
                        problems.append(f"{head} delta on lap{lap}, which shows none")

    print(f"\n  lap times : {lt_ok}/{lt_n} match the result card")
    print(f"  deltas    : {d_ok}/{d_n} match the result card")
    if problems:
        print(f"\n  {len(problems)} disagreement(s):")
        for p in problems:
            print(f"    {p}")
    else:
        print("\n  every recorded HUD time agrees with the result cards")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
