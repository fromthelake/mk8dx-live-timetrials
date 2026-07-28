"""Cut reference frames of the LAP COUNTER and the COIN COUNTER for /deltagrid.

The clock and the ghost delta are placed by hand on real frames because that
is faster and more accurate than any threshold search. These two fields never
got the same treatment: the lap counter is still whole-image correlation,
where a 7-segment "5" is a strict SUBSET of "6" and matches it perfectly, and
the coin counter reads only its last digit.

Ground truth per crop, so the calibrator can show what the decode SHOULD say:
  lap    the lap the engine is on, cross-checked against the result card's
         cumulative times — a crop is only kept when the frame sits safely
         inside one lap, away from both boundaries and from the flash the
         counter shows on a change.
  coins  what the shipping coin reader says. That is not independent, but it
         does not need to be: the digits are legible to a human in the crop,
         which is the whole point of placing a grid by eye.

    python livetrial/tests/_lapcoin_harvest.py [--jobs 4]
    -> livetrial/config/lapcoin_refs/{lap,coins}_<clip>_<value>.png + manifest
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
OUT = HERE.parent / "config" / "lapcoin_refs"
# how far from a lap boundary a crop has to sit: the counter flashes on a
# change (the digit is absent on some frames), and a reference showing a
# half-drawn glyph would be placed against
EDGE_MS = 2500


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


def one(job: tuple) -> list:
    clip, want_laps = job
    from livetrial.runner import RunProcessor
    from livetrial import engine

    stash: dict = {}
    _orig = engine._stamp_race_time

    def _spy(run):
        stash["keep"] = engine.clean_clock_samples(run.get("_clockSamples"))
        _orig(run)
    engine._stamp_race_time = _spy

    proc = RunProcessor(DB, OUT / "_scratch", use_easyocr=False)
    db = proc.an.tdb
    cap = cv2.VideoCapture(str(clip))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames: dict = {}          # ms -> (lap, coins, frame)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        ms = int(i / fps * 1000)
        i += 1
        if f.shape[1] != 1280 or f.shape[0] != 720:
            f = cv2.resize(f, (1280, 720))
        run = proc.an.run
        if proc.state == "RACING" and run and run["lapCount"] == want_laps:
            frames[ms] = (run["lap"], run["coins"], f.copy())
        proc.feed(f, ms)
    cap.release()
    proc.finalize(int(i / fps * 1000))
    engine._stamp_race_time = _orig

    best = next((r for r in proc.runs if not r.get("aborted") and _boundaries(r)), None)
    if best is None:
        return []
    bounds = _boundaries(best)
    go, laps = best["goAtMs"], best["lapCount"]
    keep = stash.get("keep") or []
    race_of = ((lambda t: engine.race_at(t, keep)) if keep else (lambda t: t))
    track = ((best.get("context") or {}).get("trackName") or {}).get("trackId") or "?"
    cc = (best.get("context") or {}).get("cc")
    stem = Path(clip).stem

    def far_from_edges(race: int) -> bool:
        return all(abs(race - b) > EDGE_MS for b in bounds) and race > EDGE_MS

    OUT.mkdir(parents=True, exist_ok=True)
    man, seen_lap, seen_coin = [], set(), set()
    for ms in sorted(frames):
        lap, coins, f = frames[ms]
        race = race_of(ms - go)
        if not far_from_edges(race):
            continue
        # the lap the CARD says we are on at this instant — the engine's own
        # counter is the thing being replaced, so it cannot be the truth here
        true_lap = 1 + sum(1 for b in bounds if race >= b)
        if true_lap <= laps and (laps, true_lap) not in seen_lap:
            seen_lap.add((laps, true_lap))
            name = f"lap{laps}_{stem}_{true_lap}.png"
            cv2.imwrite(str(OUT / name), f)
            man.append({"file": name, "clip": Path(clip).name, "target": "lap",
                        "track": track, "cc": cc, "lap": true_lap, "sign": "",
                        "lapCount": laps, "expectedText": f"{true_lap}/{laps}"})
        got, _score = db.read_coins(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        if got is not None and got not in seen_coin:
            seen_coin.add(got)
            name = f"coins{laps}_{stem}_{got:02d}.png"
            cv2.imwrite(str(OUT / name), f)
            man.append({"file": name, "clip": Path(clip).name, "target": "coins",
                        "track": track, "cc": cc, "lap": lap, "sign": "",
                        "expectedText": f"{got:02d}"})
    return man


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--per-value", type=int, default=2,
                    help="keep at most N references per distinct value (default 2)")
    a = ap.parse_args()

    # one 7-lap source and a spread of 3-lap ones: the 3-lap and 7-lap counters
    # are different template families and each needs its own references
    jobs = []
    seen = set()
    for rep in sorted((HERE.parent / "runs").glob("*/report.json")):
        try:
            j = json.loads(rep.read_text(encoding="utf-8"))
        except Exception:
            continue
        for run in j.get("runs") or []:
            if run.get("aborted") or not _boundaries(run):
                continue
            src = j.get("video") or ""
            clip = Path(src) if Path(src).is_file() else None
            if clip is None:
                clip = next(iter(sorted(rep.parent.glob(
                    f"clip_*_run{run.get('run'):02d}.mp4"))), None)
            key = (str(clip), run.get("lapCount"))
            if clip and clip.is_file() and key not in seen:
                seen.add(key)
                jobs.append((str(clip), run.get("lapCount")))
    # Enough sources to cover both counter families and a few backgrounds —
    # not every run we own. Each clip is a full re-analysis, and every extra
    # one only produces references that the per-value cap then deletes.
    by_family: dict = {}
    picked = []
    for j in jobs:
        n = by_family.get(j[1], 0)
        if n < 3:
            by_family[j[1]] = n + 1
            picked.append(j)
    jobs = picked
    if not jobs:
        print("no clip+card pairs found")
        return 1
    print(f"\n  harvesting from {len(jobs)} run(s)\n")

    # Cap per distinct VALUE across every clip, not per clip. Without this each
    # of 16 runs contributed all 11 coin values: 176 full frames, 184 MB, and a
    # calibrator page that loads every one of them into the browser at once. A
    # couple of examples per digit is what placing a grid by eye needs.
    man: list = []
    kept: dict = {}
    drop: set = set()
    with ProcessPoolExecutor(max_workers=a.jobs) as ex:
        for got in ex.map(one, jobs):
            for m in got:
                key = (m["target"], m.get("lapCount"), m["expectedText"])
                if kept.get(key, 0) >= a.per_value:
                    drop.add(m["file"])
                    continue
                kept[key] = kept.get(key, 0) + 1
                man.append(m)
                print(f"    {m['target']:5} {m['expectedText']:>5}  {m['file']}")
    # AFTER the pool closes: a worker still holds its output open on Windows,
    # and unlinking mid-run raised PermissionError. Never drop a file a KEPT
    # entry points at — the same clip is harvested once per counter family.
    for f in drop - {m["file"] for m in man}:
        try:
            (OUT / f).unlink(missing_ok=True)
        except OSError:
            pass
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "manifest.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    laps = sum(1 for m in man if m["target"] == "lap")
    print(f"\n  {laps} lap reference(s), {len(man) - laps} coin reference(s)")
    print(f"  wrote {OUT / 'manifest.json'}")
    print("\n  Now open /deltagrid and pick target 'lap counter' or 'coins'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
