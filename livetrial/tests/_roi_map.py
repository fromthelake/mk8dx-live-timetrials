"""Draw every region the reader uses onto a real end-screen still.

The card geometry is the one thing you cannot review by reading code — the
numbers are fractions of a card whose box is itself derived at runtime. This
renders them onto an actual frame so the boxes can be AGREED rather than
assumed. It exists because the name strip was wrong at both ends for months
(11%..58%: clipping the first glyph, and reaching past the card into the
racetrack, where a trackside billboard OCR'd as part of the ghost's name) and
nothing in the test suite could see it — every suite compared a read against
another read, and both used the same bad box.

    python livetrial/tests/_roi_map.py                 # newest still, auto
    python livetrial/tests/_roi_map.py <still.jpg> [--laps 7]

Writes livetrial/runs/_roi_map.png, which the dashboard already serves:

    http://127.0.0.1:8777/runs/_roi_map.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from livetrial import identity as I          # noqa: E402
from livetrial import identity_matcher as cam  # noqa: E402

RUNS = HERE.parent / "runs"
OUT = RUNS / "_roi_map.png"

RED, MAG, GRN, ORG, CYAN, LIME = ((60, 60, 255), (255, 80, 255), (80, 255, 80),
                                  (0, 165, 255), (255, 220, 0), (60, 200, 60))

# x extents as a fraction of the card's own width. The name strip is the one in
# production; the others are drawn so they can be checked against real cards.
NAME_X = (0.09, 0.50)     # in use
TOTAL_X = (0.695, 1.00)
PART_X = (0.185, 0.52)
LAP_X = (0.655, 0.975)
NAME_Y = (2, 46)          # in use


def newest_still() -> Path | None:
    stills = sorted(RUNS.glob("**/run_*_endscreen.jpg"),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    return stills[0] if stills else None


def draw(img, laps: int):
    rd = I.IdentityReader()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    vis = img.copy()
    rows = []
    key = "7laps" if laps == 7 else "3laps"
    for owner in ("ghost", "player"):
        _, yv = rd._probe._best_y(rgb, owner)
        if yv is None:
            continue
        x1, y1, x2, y2 = rd._card_box(yv, laps)
        cw, ch = x2 - x1, y2 - y1
        cv2.rectangle(vis, (x1, y1), (x2, y2), GRN, 2)
        cv2.putText(vis, f"{owner} card {cw}x{ch}", (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, GRN, 1, cv2.LINE_AA)

        def box(fx, fy0, fy1, col, label):
            a = (x1 + int(cw * fx[0]), y1 + int(fy0))
            b = (x1 + int(cw * fx[1]), y1 + int(fy1))
            cv2.rectangle(vis, a, b, col, 2)
            cv2.putText(vis, label, (a[0] + 3, a[1] + 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, col, 1, cv2.LINE_AA)
            rows.append((owner, label, f"{fx[0] * 100:.1f}-{fx[1] * 100:.1f}%",
                         f"{int(fy0)}-{int(fy1)}", b[0] - a[0], int(fy1 - fy0)))

        box(NAME_X, NAME_Y[0], NAME_Y[1], RED, "1 name")
        box(TOTAL_X, 2, 48, MAG, "2 total")
        slots = cam.deploy_slot_boxes(key, cw, ch)
        fb = rd._FLAG_BOX
        dw, dh = cam.DEPLOY_CARD[key]
        slots["flag"] = (fb[0] / dw * cw, fb[1] / dh * ch, fb[2] / dw * cw, fb[3] / dh * ch)
        for k, (sx, sy, sw, sh) in slots.items():
            cv2.rectangle(vis, (x1 + int(sx), y1 + int(sy)),
                          (x1 + int(sx + sw), y1 + int(sy + sh)), CYAN, 1)
        # part-name and lap-time rows share the icon rows, which are calibrated
        for i, k in enumerate(("kart", "wheel", "glider"), start=1):
            _, sy, _, sh = slots[k]
            box(PART_X, sy, sy + sh, LIME, f"3.{i} part name")
            box(LAP_X, sy, sy + sh, ORG, f"4.{i} lap {i}")

    cv2.rectangle(vis, (8, 8), (510, 108), (24, 24, 24), -1)
    legend = [(RED, f"1 name       {NAME_X[0]*100:.1f}-{NAME_X[1]*100:.1f}%   IN USE"),
              (MAG, f"2 total time {TOTAL_X[0]*100:.1f}-{TOTAL_X[1]*100:.0f}%   proposed"),
              (LIME, f"3 part names {PART_X[0]*100:.1f}-{PART_X[1]*100:.1f}%   proposed"),
              (ORG, f"4 lap times  {LAP_X[0]*100:.1f}-{LAP_X[1]*100:.1f}%   proposed"),
              (CYAN, "cyan = icon slots (in use)   green = card box")]
    for i, (c, t) in enumerate(legend):
        cv2.putText(vis, t, (16, 28 + i * 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c, 1, cv2.LINE_AA)
    return vis, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("still", nargs="?", help="end-screen jpg (default: the newest one)")
    ap.add_argument("--laps", type=int, default=3, choices=(3, 7))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    src = Path(a.still) if a.still else newest_still()
    if src is None or not src.is_file():
        print("  no end-screen still found — record a run or replay a corpus first")
        return 1
    img = cv2.imread(str(src))
    if img is None:
        print(f"  cannot read {src}")
        return 1
    vis, rows = draw(img, a.laps)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, vis)
    print(f"  source: {src}\n")
    print(f"  {'owner':7} {'field':16} {'x of card':>13} {'y':>10} {'w':>5} {'h':>4}")
    for r in rows:
        print(f"  {r[0]:7} {r[1]:16} {r[2]:>13} {r[3]:>10} {r[4]:>5} {r[5]:>4}")
    print(f"\n  wrote {a.out}")
    print("  view it at  http://127.0.0.1:8777/runs/_roi_map.png  (while watch.py/serve.py runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
