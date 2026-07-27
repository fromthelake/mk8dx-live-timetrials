"""What the corpora actually prove — and, more usefully, what they do not.

Every other test in this folder answers "did the code do the right thing on the
footage we have". None of them answer "what have we never seen". A suite that is
green on a corpus containing only 150cc 3-lap no-shortcut runs will stay green
through a change that breaks 200cc, and nothing in the output says so.

This walks the replay summaries plus the synthetic scenarios and prints one line
per dimension the analyzer branches on, marking any bucket with zero samples.
Zero-sample buckets are not failures — they are the list of footage to capture,
so the exit code is 0 unless --strict is passed.

    python livetrial/tests/replay_corpus.py --out runs/_corpus --jobs 4
    python livetrial/tests/coverage_report.py runs/_corpus [more dirs...]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

# Dimensions the pipeline genuinely branches on, with the buckets taken from
# the database rather than from memory: 95 courses are 3 laps and Baby Park is
# 7, and the record tables only carry 150cc and 200cc, so those are the two
# classes a competitive time is ever compared in. 50/100cc are legal in-game
# and the HUD reader must not choke on them, but a gap there is cosmetic —
# hence the two tiers. Anything observed but unlisted prints as "??" so a new
# game mode cannot slip in unnoticed.
#   {dimension: (must-have buckets, nice-to-have buckets)}
EXPECTED = {
    # Time trials are 150cc and 200cc ONLY — 50/100cc do not exist in the
    # mode, so they are not a gap to fill, they are not a bucket at all.
    "cc":        (["150", "200"], []),
    "lapCount":  ([3, 7], []),
    "mode":      (["ghost", "solo"], []),      # ghost-race vs lone time trial
    "outcome":   (["finished", "aborted"], []),
    "ghost":     (["ghost", "no-ghost"], []),  # a lone run has no ghost column
}
# Every reason string the engine can close a run with (grepped from engine.py —
# if one is added there and not here it shows up below as "not in the expected
# set", which is the point). Each needs at least one real or synthetic case.
ABORTS = ["menu_gate", "restart", "countdown_vanished", "hud_lost",
          "lost_track", "result_skipped", "video_end"]


def _summaries(dirs: list[Path]):
    for d in dirs:
        if d.is_file() and d.suffix == ".json":
            files = [d]
        else:
            files = sorted(d.glob("*.json"))
        for f in files:
            try:
                j = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if "runs" not in j:
                continue
            src = j.get("clip") or f.stem
            for r in j["runs"]:
                yield src, r


def _synthetic_aborts() -> list[str]:
    """The synthetic suite covers what no clip can: dropouts, quits, resets.
    test_temporal.py writes this by spying on _close_run, so it reflects what
    the cases really drove rather than what their names suggest."""
    p = HERE / "_temporal_coverage.json"
    if not p.is_file():
        return []
    try:
        return list(json.loads(p.read_text(encoding="utf-8")).get("abortReasons") or [])
    except Exception:
        return []


def run(dirs: list[Path], strict: bool) -> int:
    seen = {k: Counter() for k in EXPECTED}
    aborts = Counter()
    tracks: set[str] = set()
    examples: dict[tuple[str, str], str] = {}
    n = 0

    for src, r in _summaries(dirs):
        n += 1
        vals = {
            "cc": str(r.get("cc")),
            "lapCount": r.get("lapCount"),
            "mode": r.get("mode"),
            "outcome": "aborted" if r.get("aborted") else "finished",
            "ghost": "ghost" if (r.get("ghost") or {}).get("totalMs") else "no-ghost",
        }
        for k, v in vals.items():
            seen[k][v] += 1
            examples.setdefault((k, str(v)), f"{src} run{r.get('run')}")
        if r.get("aborted"):
            aborts[str(r.get("reason"))] += 1
            examples.setdefault(("abort", str(r.get("reason"))), f"{src} run{r.get('run')}")
        if r.get("track"):
            tracks.add(r["track"])

    # the synthetic suite covers the part real footage under-covers: nobody
    # records their own capture-card dropout on purpose
    syn = _synthetic_aborts()
    if not syn:
        print("  (run test_temporal.py first — synthetic abort coverage unknown)\n")
    for reason in syn:
        aborts[reason] += 1
        examples.setdefault(("abort", reason), "synthetic (test_temporal)")

    gaps: list[str] = []
    minor: list[str] = []
    print(f"\n  {n} replayed runs from {len(dirs)} location(s), "
          f"{len(tracks)} distinct course(s)\n")
    for key, (must, nice) in EXPECTED.items():
        print(f"  {key}")
        for b, required in [(b, True) for b in must] + [(b, False) for b in nice]:
            c = seen[key][b]
            ex = examples.get((key, str(b)), "")
            tag = "ok  " if c else ("GAP " if required else "gap ")
            print(f"    {tag} {str(b):<12} {c:>3} run(s)"
                  + ("" if required else "  (minor)")
                  + (f"   e.g. {ex}" if ex else ""))
            if not c:
                (gaps if required else minor).append(f"{key}={b}")
        known = [str(x) for x in must + nice]
        for b, c in seen[key].items():
            if str(b) not in known:
                # None just means the clip started mid-race with no menu to read
                note = "clip starts mid-race" if b in (None, "None") else "not in the expected set"
                print(f"    --   {str(b):<12} {c:>3} run(s)   {note}")
        print()

    print("  abortReason")
    for b in ABORTS:
        c = aborts[b]
        ex = examples.get(("abort", b), "")
        print(f"    {'ok  ' if c else 'GAP '} {b:<12} {c:>3} case(s)"
              + (f"   e.g. {ex}" if ex else ""))
        if not c:
            gaps.append(f"abortReason={b}")
    for b, c in aborts.items():
        if b not in ABORTS and b != "None":
            print(f"    ??   {b:<12} {c:>3} case(s)   not in the expected set")

    print("\n" + "=" * 72)
    # Things no automated check can establish from the footage itself. Listing
    # them beats a green suite that quietly implies they were verified.
    print("  NOT machine-verifiable from this corpus (needs a human or new footage):")
    print("    - flag ids: no ground truth exists. The self-audit only proves the")
    print("      matcher is self-consistent, not that it picked the right country.")
    print("    - shortcut vs no-shortcut: user-tagged by design, never inferred.")
    print("    - that a recording is unedited.")
    if gaps:
        print(f"\n  {len(gaps)} UNCOVERED bucket(s): " + ", ".join(gaps))
        print("  Capture footage for these before trusting the suite on them.")
    else:
        print("\n  every required bucket has at least one sample")
    if minor:
        print(f"  {len(minor)} minor gap(s): " + ", ".join(minor))
    return 1 if (strict and gaps) else 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*", default=["runs/_corpus"],
                    help="replay_corpus --out directories (or single summary json files)")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero when a bucket has no samples")
    a = ap.parse_args()
    sys.exit(run([Path(d) for d in a.dirs], a.strict))
