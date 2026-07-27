"""Self-audit of the GOLDEN template library (the captured assets folder).

A golden is a reference the matcher will trust above everything else, so a bad
one is worse than none. This is the gate it has to pass before it is allowed to
matter — the assets-side counterpart to `_identity_card_audit.py`, which checks
the same library against real frames.

Four checks per golden:

  SELF     it matches ITSELF (sanity: the file is readable, the alpha is sane)
  UNIQUE   it out-scores every OTHER golden in its group by a clear margin —
           two parts must not be interchangeable
  DB-AGREE fed through the PRODUCTION matcher against the whole Clean Assets
           pool, it still identifies as its own part. A golden that the database
           disagrees with means the harvest label was wrong, and it would then
           teach the matcher an error at maximum confidence
  ALPHA    the cut-out covers a sane fraction of the slot and, when it was
           derived from a capture, agrees with the database silhouette

Run:  python livetrial/tests/_golden_audit.py
Exit code 1 if any golden fails — this is a commit gate, not a report.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from livetrial import golden as G            # noqa: E402
from livetrial import identity_matcher as M  # noqa: E402

GROUPS = ("characters", "bodies", "tires", "gliders")
UNIQUE_MARGIN = 0.02     # a golden must beat every other golden by this much
ALPHA_MIN, ALPHA_MAX = 0.04, 0.90
ALPHA_IOU_MIN = 0.55     # capture-derived cut-out vs the database silhouette


def run() -> int:
    if not G.MANIFEST.exists():
        print("no golden library yet — run tests/_golden_harvest.py first")
        return 0
    man = json.loads(G.MANIFEST.read_text())
    st = M._ensure_loaded()
    fails: list[str] = []
    total = 0
    for group in GROUPS:
        lib = G.load(group)
        if not lib:
            continue
        print(f"\n=== {group}: {len(lib)} golden(s)")
        ids = st["groups"][group]["ids"]
        for g in lib:
            total += 1
            name = g["file"]
            meta = man.get(f"{group}/{name}", {})
            q = cv2.cvtColor((g["rgb"] * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            problems = []

            # SELF + UNIQUE: score this crop against every golden in the group
            q01 = g["rgb"]
            scored = sorted(((G._score(q01, o), o) for o in lib), key=lambda t: -t[0])
            if scored[0][1]["file"] != name:
                problems.append(f"SELF: out-scored by {scored[0][1]['file']}")
            other = next((s for s, o in scored if o["id"] != g["id"]), None)
            if other is not None:
                self_s = next(s for s, o in scored if o["file"] == name)
                if self_s - other < UNIQUE_MARGIN:
                    nm = next(o["id"] for s, o in scored if o["id"] != g["id"])
                    problems.append(f"UNIQUE: only {self_s - other:+.3f} over {nm}")

            # DB-AGREE: the production matcher, whole Clean Assets pool
            got = M.identify_crop(q, group, offsets=[(0, 0)])
            if M._family_of(str(got.get("id"))) != M._family_of(g["id"]):
                problems.append(f"DB-AGREE: pool says {got.get('id')} ({got.get('score')})")

            # ALPHA sanity + agreement with the database silhouette
            frac = float((g["alpha"] > 0.5).mean())
            if not (ALPHA_MIN <= frac <= ALPHA_MAX):
                problems.append(f"ALPHA: covers {frac:.2f} of the slot")
            elif meta.get("alphaFrom") == "capture" and g["id"] in ids:
                i = ids.index(g["id"])
                dbm = cv2.resize(st["groups"][group]["mask"][i],
                                 (g["alpha"].shape[1], g["alpha"].shape[0]),
                                 interpolation=cv2.INTER_AREA) > 0.5
                a = g["alpha"] > 0.5
                iou = float((a & dbm).sum()) / float(max((a | dbm).sum(), 1))
                if iou < ALPHA_IOU_MIN:
                    problems.append(f"ALPHA: capture cut-out vs database IoU {iou:.2f}")

            mark = "ok  " if not problems else "FAIL"
            print(f"  {mark} {name:54s} {meta.get('alphaFrom', '?'):8s} ocr={meta.get('ocrRatio')}")
            for p in problems:
                print(f"        {p}")
                fails.append(f"{group}/{name}: {p}")

    print("\n" + "=" * 70)
    print(f"  goldens audited: {total}   failures: {len(fails)}")
    for f in fails:
        print(f"    {f}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(run())
