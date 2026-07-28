"""Does the lap counter fire on the laps the result card says it should?

Ground truth is free and independent: the card's cumulative lap times ARE the
moments the line was crossed. So for every clip with a readable card we know
exactly how many crossings there were and when — no labelling, no judgement.

One pass per clip records what BOTH readers saw on every racing frame; the
rules are then replayed offline through the ENGINE's own advance loop
(`Analyzer._debounced`, imported, not imitated) so a rule is scored on what
would actually ship. An earlier version of this file re-implemented that loop
and forgot to advance its own lap counter, which scored the shipped rule at
7/52 — the same "a judge must consume the reader, not resemble it" mistake
this suite exists to catch.

The failure that prompted it: on Baby Park the "5/7" template scored 0.915
against a frame showing 6/7, so lap 6 fired 1.3 s into lap 5 and the real
crossing 8.5 s later was swallowed by the already-advanced counter.

    python livetrial/tests/_lap_counter_check.py [--jobs 4]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

REPO = HERE.parents[1]
DB = REPO / "MK8DX Clean Assets"
# A crossing counts as FOUND when a fire lands within this of the card time.
# Detection lag is real (the counter graphic takes a few frames to settle), so
# this is deliberately generous — the point is WHICH crossings exist; the lag
# is reported separately and judged on its own.
NEAR_MS = 1500
RULES = ([("whole-box thr=0.66 (shipped)", None, 0.66, 0.0)]
         + [(f"shipped + advance ratio >= {a:.2f}", "adv", 0.66, a)
            for a in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80)])

# MEASURED AND REJECTED, so the next attempt starts from a result:
# a coin-counter-style diff-region with a margin scored 33/40 at best against
# the shipped 37/40, on every threshold tried. Two reasons, both real:
#   1. These templates are ~77% TRANSPARENT and Template.corr already masks on
#      alpha, so the shipped "whole box" is really its 23% of HUD. Building the
#      diff over raw RGB let the meaningless bytes under alpha=0 dominate —
#      74% of the "discriminating" pixels for the 3-lap family were that.
#   2. Intersecting the alpha masks to fix (1) leaves NOTHING: only the lit
#      strokes are opaque, so a pixel lit in "5" is transparent in "6". There
#      is no region defined in all templates that also differs, which means
#      NCC across digits cannot work here at all.
# The construction that can work is the one _build_lap_denominator already
# uses for 3-vs-7: per digit, the strokes only IT lights, scored as a
# brightness ratio against ON and OFF references. That is the next attempt.


def _boundaries(run: dict) -> list[int] | None:
    p = ((run.get("results") or {}).get("player") or {})
    lt = p.get("lapTimesMs")
    if not lt or len(lt) < 2 or any(v is None for v in lt) or not p.get("lapSumOk"):
        return None
    out, cum = [], 0
    for v in lt[:-1]:
        cum += v
        out.append(cum)
    return out


def _replay(frames: list, laps: int, rule) -> dict[int, int]:
    """Run one rule through the engine's real advance loop. `frames` is
    [(rel, corrs, diff_read)] — corrs[i] is the whole-box score for lap i+1."""
    from livetrial.engine import Analyzer

    class _Stub:                       # only _debounced is exercised
        stable: dict = {}
    stub = _Stub()
    stub.stable = {}
    _, kind, thr, margin = rule
    cur = 1
    out: dict[int, int] = {}
    for rel, corrs, got in frames:
        if cur >= laps:
            break
        ok = corrs[cur] >= thr              # corrs[cur] is the NEXT lap (0-based)
        if ok and kind == "adv":
            # an ADDITIONAL condition, never a replacement: it can only remove
            # a fire, so validation only has to prove no real crossing is lost
            adv = got[cur - 1] if got else None
            ok = adv is not None and adv >= margin
        if ok and Analyzer._debounced(stub, "lap", cur + 1, 3, rel) is not None:
            cur += 1
            out[cur] = rel
    return out


def one(job: tuple) -> dict:
    """Drive the REAL pipeline over the clip and record what each reader saw.

    Seeking to the report's goAtMs does not work and silently scores every
    rule at zero: for a clip recorded by watch.py that value is SESSION time,
    so it points minutes into the clip (on the 200cc run, into the pause).
    Only stand-alone capture files happen to share the two timelines. Running
    the analyzer is also the only way the shipped rule's column is the
    engine's own output rather than a re-implementation of it."""
    clip, _report, _run_idx = job
    from livetrial.runner import RunProcessor
    from livetrial import engine

    # The card is in RACE time and a fire is in wall time; comparing the two
    # directly scored every clip as "wrong" by ~1.7 s — the same timebase
    # confusion the dashboard had. Keep the engine's clock samples so both
    # columns convert through the engine's own race_at().
    stash: dict = {}
    _orig = engine._stamp_race_time

    def _spy(run):
        stash["keep"] = engine.clean_clock_samples(run.get("_clockSamples"))
        _orig(run)
    engine._stamp_race_time = _spy

    proc = RunProcessor(DB, Path(clip).parent / "_lapcheck", use_easyocr=False)
    db = proc.an.tdb
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    reads: list = []
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ms = int(i / fps * 1000)
        i += 1
        if f.shape[1] != 1280 or f.shape[0] != 720:
            f = cv2.resize(f, (1280, 720))
        was_racing = proc.state == "RACING"
        run = proc.an.run
        laps = run["lapCount"] if (was_racing and run) else None
        if laps:
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
            fam = engine.LAP7 if laps == 7 else engine.LAP3
            reads.append((ms, laps,
                          [db.corr(rgb, fam[k], search=2) for k in range(laps)],
                          [db.lap_advanced(rgb, laps, n) for n in range(1, laps)]))
        proc.feed(f, ms)
    cap.release()
    proc.finalize(int(i / fps * 1000))
    engine._stamp_race_time = _orig

    best = None
    for r in proc.runs:
        if not r.get("aborted") and _boundaries(r):
            best = r
            break
    if best is None:
        return {}
    bounds, laps, go = _boundaries(best), best["lapCount"], best["goAtMs"]
    keep = stash.get("keep") or []
    to_race = (lambda t: engine.race_at(t, keep)) if keep else (lambda t: t)
    frames = [(ms - go, c, g) for ms, lp, c, g in reads if lp == laps and ms >= go]
    out = {"clip": Path(clip).name, "laps": laps, "expected": bounds, "rules": {}}
    # the shipped column is the ENGINE's own lap events, not a replay of them
    out["rules"][RULES[0][0]] = {e["lap"]: e.get("race", e["t"]) for e in best["events"]
                                 if e["type"] == "lap"}
    for r in RULES[1:]:
        out["rules"][r[0]] = {k: to_race(v) for k, v in _replay(frames, laps, r).items()}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()

    jobs = []
    for rep in sorted((HERE.parent / "runs").glob("*/report.json")):
        try:
            j = json.loads(rep.read_text(encoding="utf-8"))
        except Exception:
            continue
        for k, run in enumerate(j.get("runs") or []):
            if run.get("aborted") or not _boundaries(run):
                continue
            src = j.get("video") or ""
            clip = Path(src) if Path(src).is_file() else None
            if clip is None:
                for c in sorted(rep.parent.glob(f"clip_*_run{run.get('run'):02d}.mp4")):
                    clip = c
            if clip and clip.is_file():
                jobs.append((str(clip), str(rep), k))
    if not jobs:
        print("no clip+card pairs found")
        return 1
    print(f"\n  {len(jobs)} run(s) with a clip and a closed result card\n")

    tot: dict[str, list] = {}
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for res in ex.map(one, jobs):
            if not res:
                continue
            exp = res["expected"]
            print(f"  {res['clip'][:34]:34} {res['laps']} laps, {len(exp)} crossing(s)")
            for name, _k, _t, _m in RULES:
                fires = res["rules"][name]
                found, spur, errs = 0, 0, []
                for n, want in enumerate(exp, start=2):
                    got = fires.get(n)
                    if got is None:
                        continue
                    if abs(got - want) <= NEAR_MS:
                        found += 1
                        errs.append(got - want)
                    else:
                        spur += 1
                miss = len(exp) - found - spur
                lag = f"lag {min(errs):+5}..{max(errs):+5} ms" if errs else "—"
                print(f"     {'  ' if found == len(exp) else '<-'} {name:36} "
                      f"found {found}/{len(exp)}  wrong {spur}  missing {miss}   {lag}")
                t = tot.setdefault(name, [0, 0, 0, []])
                t[0] += found; t[1] += spur; t[2] += max(0, miss); t[3] += errs
            print()

    print("=" * 80)
    print(f"  {'rule':38} {'found':>7} {'wrong':>7} {'missing':>8}   worst lag")
    for name, _k, _t, _m in RULES:
        f_, s_, m_, errs = tot.get(name, [0, 0, 0, []])
        print(f"  {name:38} {f_:>7} {s_:>7} {m_:>8}   "
              + (f"{max(errs):+d} ms" if errs else "—"))
    print("\n  A rule is only better if it loses NO real crossing. Fewer wrong")
    print("  fires at the cost of a missed lap is not an improvement.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
