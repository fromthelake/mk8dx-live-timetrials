"""Replay recorded clips through the FULL live pipeline and dump a compact
per-clip summary — the corpus regression for the temporal/trigger layer.

The 12-cell scenario test (test_scenarios.py) freezes single result FRAMES, so
it proves the reading half only. This harness replays whole clips (menus ->
countdown -> race -> result screen) so an engine change that breaks arming,
abort, pause, restart or finish detection shows up as a diff.

    # baseline before a change
    python livetrial/tests/replay_corpus.py --out runs/_corpus_base --jobs 4
    # after the change
    python livetrial/tests/replay_corpus.py --out runs/_corpus_new  --jobs 4
    python livetrial/tests/replay_corpus.py --compare runs/_corpus_base runs/_corpus_new

INVARIANTS (a diff here is a regression): per run the context (cc / mode /
track / lapCount), aborted+reason, pausedMs, and every result time. Event COUNTS may
legitimately improve (more coins seen, a lap event recovered) — those are
printed as ~ lines, not failures.

Frame handling mirrors analyze.py exactly (menu stride 3, pending reader every
frame) so a summary is reproducible from the same clip.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # livetrial/ (the package root)

REPO_ROOT = HERE.parents[1]
DEFAULT_DB = REPO_ROOT / "MK8DX Clean Assets"
DEFAULT_CLIPS = sorted((HERE.parent / "runs").glob("*/clip_*.mp4"))


def _owner(res: dict | None, who: str) -> dict | None:
    o = (res or {}).get(who)
    if not o:
        return None
    return {"totalMs": o.get("totalMs"), "lapSumOk": bool(o.get("lapSumOk")),
            "lapTimesMs": o.get("lapTimesMs")}


def summarize(runs: list, clip: str, frames: int, path: str = "") -> dict:
    out = []
    for r in runs:
        ctx = r.get("context") or {}
        tn = ctx.get("trackName") or {}
        counts: dict = {}
        for e in r.get("events") or []:
            counts[e["type"]] = counts.get(e["type"], 0) + 1
        ident = {}
        for who, i in (r.get("identity") or {}).items():
            ident[who] = {k: (i[k] or {}).get("id") for k in
                          ("character", "kart", "wheel", "glider", "flag") if i.get(k)}
            if i.get("name"):
                ident[who]["name"] = i["name"]
        out.append({
            "run": r.get("run"),
            "cc": ctx.get("cc"), "mode": ctx.get("mode"),
            "track": tn.get("trackId"), "trackRatio": tn.get("ratio"),
            "lapCount": r.get("lapCount"),
            "aborted": bool(r.get("aborted")), "reason": r.get("abortReason"),
            # a pause is invisible in every other field a run carries: the card
            # is unaffected, the event COUNTS are unaffected, and the lap sum
            # still closes. Losing pause detection therefore passed all 84
            # tests silently — and it did, when the lap-digit reader started
            # satisfying `hud_alive` straight through a pause overlay.
            "pausedMs": r.get("pausedMs"),
            "armedAtMs": r.get("armedAtMs"), "goAtMs": r.get("goAtMs"), "endMs": r.get("endMs"),
            "player": _owner(r.get("results"), "player"),
            "ghost": _owner(r.get("results"), "ghost"),
            "eventCounts": counts,
            "events": [[e["type"], e["t"]] for e in (r.get("events") or [])],
            # lapTime/delta carry a VALUE, and a bare [type, t] pair hides it —
            # which is how a whole run of inverted signs stayed invisible in the
            # corpus while every count looked right
            "hudTimes": [{k: e.get(k) for k in ("type", "lap", "text", "ms")}
                         for e in (r.get("events") or [])
                         if e["type"] in ("lapTime", "delta")],
            "identity": ident,
        })
    return {"clip": clip, "path": path, "frames": frames, "runs": out}


def replay(clip: Path, out_dir: Path, db: Path, easyocr: bool = True,
           audit: bool = False) -> dict:
    from livetrial.runner import RunProcessor

    work = out_dir / clip.stem
    work.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {clip}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    proc = RunProcessor(db, work, use_easyocr=easyocr)
    strides = {"MENU": 3, "ARMED": 1, "RACING": 1}
    laps_ids = [f"hud_template.hud_lap3_{i}" for i in (1, 2, 3)] + \
               [f"hud_template.hud_lap7_{i}" for i in range(1, 8)]
    fno, untracked, cur = 0, [], None
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        ms = int(fno / fps * 1000)
        if fno % strides[proc.state] == 0 or proc.pending is not None:
            proc.feed(bgr, ms)
        # MISSED-RACE AUDIT: an unmistakable race HUD (readable coin counter AND
        # a lap counter) on a frame where no run is being tracked. Silence here
        # is the only positive evidence that no race was skipped entirely —
        # the run list alone cannot show you what is absent from it.
        if audit and fno % 5 == 0:
            frame = bgr if bgr.shape[:2] == (720, 1280) else cv2.resize(bgr, (1280, 720))
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            coins, _ = proc.tdb.read_coins(rgb)
            hud = coins is not None and max(proc.tdb.corr(rgb, i, 2) for i in laps_ids) >= 0.75
            if hud and proc.state == "MENU" and proc.pending is None:
                cur = ((cur[0] if cur else ms), ms)
            elif cur:
                untracked.append(cur)
                cur = None
        fno += 1
    if cur:
        untracked.append(cur)
    cap.release()
    proc.finalize(int(fno / fps * 1000))
    s = summarize(proc.runs, clip.name, fno, str(clip))
    if audit:
        s["untrackedHud"] = [[a, b] for a, b in untracked if b - a >= 3000]
    (out_dir / f"{clip.stem}.json").write_text(json.dumps(s, indent=1), encoding="utf-8")
    return s


# -- comparison -------------------------------------------------------------
INVARIANTS = ("cc", "mode", "track", "lapCount", "aborted", "reason", "pausedMs")


def _fmt_run(r: dict) -> str:
    res = r.get("player") or {}
    return (f"run{r['run']} {r.get('cc')}cc/{r.get('mode')}/{r.get('track')} "
            f"laps={r.get('lapCount')} "
            f"{'ABORT:' + str(r.get('reason')) if r['aborted'] else 'FINISHED'} "
            f"total={res.get('totalMs')}")


def compare(base_dir: Path, new_dir: Path) -> int:
    fails, notes = [], []
    for bf in sorted(base_dir.glob("*.json")):
        nf = new_dir / bf.name
        if not nf.exists():
            fails.append(f"{bf.stem}: missing in new")
            continue
        b, n = json.loads(bf.read_text()), json.loads(nf.read_text())
        br, nr = b["runs"], n["runs"]
        print(f"\n=== {bf.stem}  base {len(br)} run(s) -> new {len(nr)} run(s)")
        if len(br) != len(nr):
            notes.append(f"{bf.stem}: run count {len(br)} -> {len(nr)}")
        for i in range(max(len(br), len(nr))):
            rb = br[i] if i < len(br) else None
            rn = nr[i] if i < len(nr) else None
            if rb is None:
                print(f"  + NEW  {_fmt_run(rn)}")
                notes.append(f"{bf.stem}: extra run {_fmt_run(rn)}")
                continue
            if rn is None:
                print(f"  - GONE {_fmt_run(rb)}")
                fails.append(f"{bf.stem}: run disappeared {_fmt_run(rb)}")
                continue
            diffs = [f"{k}: {rb.get(k)!r} -> {rn.get(k)!r}"
                     for k in INVARIANTS if rb.get(k) != rn.get(k)]
            for who in ("player", "ghost"):
                ob, on = rb.get(who), rn.get(who)
                if (ob or {}).get("totalMs") != (on or {}).get("totalMs") or \
                        (ob or {}).get("lapTimesMs") != (on or {}).get("lapTimesMs"):
                    diffs.append(f"{who} times: {ob} -> {on}")
            evb, evn = rb.get("eventCounts", {}), rn.get("eventCounts", {})
            ev = [f"{k}: {evb.get(k, 0)}->{evn.get(k, 0)}"
                  for k in sorted(set(evb) | set(evn)) if evb.get(k, 0) != evn.get(k, 0)]
            status = "OK " if not diffs else "DIFF"
            print(f"  {status} {_fmt_run(rn)}")
            if diffs:
                for d in diffs:
                    print(f"       ! {d}")
                    fails.append(f"{bf.stem} run{rn['run']}: {d}")
            if ev:
                print(f"       ~ events {', '.join(ev)}")
                notes.append(f"{bf.stem} run{rn['run']}: events {', '.join(ev)}")
    print("\n" + "=" * 70)
    if notes:
        print(f"{len(notes)} allowed change(s) (event counts / extra runs) — review:")
        for x in notes:
            print(f"  ~ {x}")
    if fails:
        print(f"\n{len(fails)} INVARIANT BREAK(S):")
        for x in fails:
            print(f"  ! {x}")
        return 1
    print("corpus regression: all invariants hold")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", help="directory for the per-clip summaries")
    ap.add_argument("--clips", nargs="*", help="clip paths (default: livetrial/runs/*/clip_*.mp4)")
    ap.add_argument("--db", default=str(DEFAULT_DB))
    ap.add_argument("--jobs", type=int, default=1, help="parallel clip processes")
    ap.add_argument("--no-easyocr", action="store_true")
    ap.add_argument("--audit", action="store_true",
                    help="also report stretches of live race HUD that no run covers "
                         "(a race the state machine never armed). Costs ~1 extra "
                         "template pass per 5th frame.")
    ap.add_argument("--one", help="internal: replay a single clip (worker mode)")
    ap.add_argument("--compare", nargs=2, metavar=("BASE", "NEW"))
    args = ap.parse_args()

    if args.compare:
        return compare(Path(args.compare[0]), Path(args.compare[1]))
    if not args.out:
        ap.error("--out is required (or --compare)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    db = Path(args.db)

    if args.one:
        s = replay(Path(args.one), out, db, easyocr=not args.no_easyocr, audit=args.audit)
        print(f"{Path(args.one).name}: {len(s['runs'])} run(s)"
              + (f" | untracked race HUD: {s.get('untrackedHud')}" if args.audit else ""))
        return 0

    clips = [Path(c) for c in (args.clips or DEFAULT_CLIPS)]
    if not clips:
        print("no clips found")
        return 1
    if args.jobs <= 1:
        for c in clips:
            s = replay(c, out, db, easyocr=not args.no_easyocr, audit=args.audit)
            print(f"{c.name}: {len(s['runs'])} run(s)"
                  + (f" | untracked race HUD: {s.get('untrackedHud')}" if args.audit else ""),
                  flush=True)
        return 0

    # fan out: one process per clip (easyocr/torch are per-process heavy)
    pend, running = list(clips), []
    while pend or running:
        while pend and len(running) < args.jobs:
            c = pend.pop(0)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--out", str(out),
                   "--one", str(c), "--db", str(db)]
            if args.no_easyocr:
                cmd.append("--no-easyocr")
            if args.audit:
                cmd.append("--audit")
            print(f"start {c.name}", flush=True)
            running.append((c, subprocess.Popen(cmd)))
        for item in list(running):
            c, p = item
            if p.poll() is not None:
                running.remove(item)
                print(f"done  {c.name} (exit {p.returncode})", flush=True)
        if running:
            import time
            time.sleep(1.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
