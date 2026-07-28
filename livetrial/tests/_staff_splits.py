"""Scan recorded sessions for Nintendo staff-ghost lap splits.

    python livetrial/tests/_staff_splits.py           # report only
    python livetrial/tests/_staff_splits.py --write   # write runs/staff_splits.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from livetrial import identity_matcher as cam   # noqa: E402
from livetrial import staffsplits as S          # noqa: E402

RUNS = HERE.parent / "runs"


def main() -> int:
    # staff ghosts are named "Nin★Yuya" — the star is not decoration, it is
    # part of the name we match on, and a cp1252 console kills the report on it
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()

    db = cam._load_db()
    res = S.scan(Path(a.runs), db)
    found, conflicts, rejected = res["contributions"], res["conflicts"], res["rejected"]

    print(f"\n  {len(found)} verified staff-ghost entr(y/ies)\n")
    for k in sorted(found):
        c = found[k]
        laps = " ".join(S._fmt(v) for v in c["splits"]["lapTimesMs"])
        print(f"    {c['trackId'].replace('track.', ''):30} {c['mode']}cc "
              f"{S._fmt(c['timeMs'])}  {c['playerName']}")
        print(f"      {c['splits']['lapCount']} laps: {laps}")

    cov = S.coverage(found)
    print(f"\n  coverage {cov['have']}/{cov['total']} ({cov['pct']}%)   "
          + "   ".join(f"{cc}cc {n}/96" for cc, n in cov["perClass"].items()))

    if conflicts:
        print(f"\n  {len(conflicts)} CONFLICT(S) — a staff ghost is fixed data, so "
              f"two different split sets mean one read is wrong:")
        for c in conflicts:
            print(f"    {c['key']}: {c['a']} vs {c['b']}   ({', '.join(c['runs'])})")

    if rejected:
        print(f"\n  {len(rejected)} run(s) not contributed:")
        seen: dict = {}
        for r in rejected:
            seen[r["_reject"]] = seen.get(r["_reject"], 0) + 1
        for why, n in sorted(seen.items(), key=lambda kv: -kv[1]):
            print(f"    {n:3}  {why}")

    if a.write:
        out = RUNS / "staff_splits.json"
        out.write_text(json.dumps(S.document(found), indent=1), encoding="utf-8")
        print(f"\n  wrote {out}")
    else:
        print("\n  (--write to save runs/staff_splits.json)")
    return 1 if conflicts else 0


if __name__ == "__main__":
    sys.exit(main())
