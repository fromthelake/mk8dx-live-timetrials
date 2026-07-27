"""Every end-screen still must be RE-READABLE, not just look right.

The still is what survives once the clip is trimmed, so it is the archive: if
it cannot be fed back through the reader it is decoration, not evidence. This
loads each `run_NN_endscreen.jpg` and checks that the pipeline recovers from it
exactly what the live run recorded — the times (lap-sum verified) and the whole
loadout for both owners.

That makes the still-capture parameters testable rather than assumed. Measured
when they were chosen (one settled result frame, all encodings compared against
the uncompressed original):

    RAW 2700 KB  min identity score 0.901
    q95  382 KB  0.900      q90 274 KB 0.899      q80 192 KB 0.897
    PNG 1480 KB  0.901

Identical ids at every quality and the times accepted in all of them, so JPEG 90
costs 0.002 of score for a fifth of PNG's size. If a future change picks a worse
frame (mid-animation, digits still rolling) or over-compresses, this fails.

    python livetrial/tests/replay_corpus.py --out runs/_corpus --jobs 4
    python livetrial/tests/_endscreen_check.py runs/_corpus
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from livetrial.identity import IdentityReader   # noqa: E402
from livetrial.results import ResultReader, ms_to_time  # noqa: E402

FIELDS = ("character", "kart", "wheel", "glider", "flag")


def _sources(root: Path):
    """(still, run) pairs from either layout: a live SESSION dir (report.json
    beside the stills) or a replay_corpus OUT dir (one summary per clip, stills
    in a per-clip subdir)."""
    for rp in sorted(root.glob("*/report.json")):
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for r in rep.get("runs", []):
            yield rp.parent / f"run_{r.get('run', 0):02d}_endscreen.jpg", r, rp.parent.name
    for jf in sorted(root.glob("*.json")):
        try:
            rep = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "clip" not in rep:                     # not a corpus summary
            continue
        d = root / jf.stem
        for r in rep.get("runs", []):
            # the summary keeps identity as bare ids; normalise to the report shape
            r = dict(r, results={"player": r.get("player"), "ghost": r.get("ghost")},
                     identity={w: {f: {"id": v} for f, v in (i or {}).items() if f in FIELDS}
                               for w, i in (r.get("identity") or {}).items()})
            yield d / f"run_{r.get('run', 0):02d}_endscreen.jpg", r, jf.stem


def run(root: Path) -> int:
    reader, ident = ResultReader(), IdentityReader()
    checked = fails = 0
    problems: list[str] = []
    for still, r, where in _sources(root):
        if not still.is_file():
            continue
        checked += 1
        img = cv2.imread(str(still))
        if img is None:
            problems.append(f"{still.name}: unreadable file")
            fails += 1
            continue
        errs = []
        # --- times: must reproduce what the run recorded, lap sum closed
        want = ((r.get("results") or {}).get("player") or {})
        got = (reader.read(img, r.get("lapCount", 3), label="still").get("player") or {})
        if want.get("totalMs"):
            if got.get("totalMs") != want.get("totalMs"):
                errs.append(f"total {ms_to_time(got['totalMs']) if got.get('totalMs') else None}"
                            f" != {ms_to_time(want['totalMs'])}")
            elif not got.get("lapSumOk"):
                errs.append("lap sum does not close on the still")
        # --- identity: same ids for every owner the run recorded
        ids = ident.read(img, r.get("lapCount", 3))
        for owner, rec in (r.get("identity") or {}).items():
            cur = ids.get(owner) or {}
            for f in FIELDS:
                a = (rec.get(f) or {}).get("id")
                b = (cur.get(f) or {}).get("id")
                if a and a != b:
                    errs.append(f"{owner}.{f} {b} != {a}")
        mark = "ok  " if not errs else "FAIL"
        print(f"  {mark} {where[:24]:24s} run{r.get('run')} "
              f"{still.stat().st_size / 1024:5.0f} KB"
              + ("" if not errs else "  " + "; ".join(errs)))
        if errs:
            fails += 1
            problems += [f"{where} run{r.get('run')}: {e}" for e in errs]
    print("\n" + "=" * 70)
    if not checked:
        print("  no end-screen stills found — record a session or replay a corpus first")
        return 0
    print(f"  stills checked: {checked}   re-readable and matching: {checked - fails}")
    for p in problems:
        print(f"    {p}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1] if len(sys.argv) > 1 else HERE.parent / "runs")))
