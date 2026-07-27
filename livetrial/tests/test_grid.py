"""The calibrated card grid: structural rules and live-source guarantees.

`config/card_grid.json` is THE source for every result-card ROI (documented in
`config/CARD_GRID.md`), and since the benchmark promotion `identity.py` reads
its icon slots from it — superseding both the database offset scaling and the
old hand-tuned per-field Y nudge table.

That makes the risk different from when it was only a reference. The numbers are
now load-bearing, so this guards:

  * the grid's own rules (one x / one size / one pitch per group, digit systems
    independent, both lap modes present, rows that neither overlap nor gap)
  * that it is actually wired in, with the anchor that maps it onto production's
    per-frame card box — lose that and every slot shifts a few px while every
    other test still passes, silently giving back the benchmark gain

No easyocr, no frames, no matcher — pure geometry, runs in milliseconds.

    python livetrial/tests/test_grid.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = HERE.parent / "config"
sys.path.insert(0, str(HERE.parent))

GRID = json.loads((CFG / "card_grid.json").read_text(encoding="utf-8"))
MODES = ("3lap", "7lap")
# Measured 2026-07-27 with tests/_grid_check.py + the production geometry.
# These are ceilings, not targets: production localises each card per frame from
# the lap-index probe, the grid uses fixed origins, so a few px is expected.
MAX_ICON_DX = 2.0
MAX_ICON_DY = 5.0
MAX_ICON_DSIZE = 1.0


def both_modes_present():
    missing = [m for m in MODES if m not in GRID.get("cards", {})]
    return [f"missing lap mode(s): {missing}"] if missing else []


def new_ghost_offset_is_declared():
    """Scenario 4 (a new ghost was saved) shifts the WHOLE layout up 30 px. It
    is in the labelled data exactly once, and the two reference frames cannot
    show it, so it has to be carried explicitly or it will be forgotten."""
    v = GRID.get("layoutOffsetYNewGhost")
    return [] if v == -30 else [f"layoutOffsetYNewGhost is {v!r}, expected -30"]


def groups_are_rule_bound():
    """Every multi-row group must be ONE x, ONE w/h and ONE pitch. If a group
    ever grows per-row boxes the rule has been abandoned and rows can drift."""
    errs = []
    for m in MODES:
        c = GRID["cards"][m]
        groups = {"icons.parts": c["icons"]["parts"]}
        groups.update({f"text.{k}": v for k, v in c["text"].items()})
        for name, g in groups.items():
            n = g.get("n", 1)
            for k in ("x", "w", "h"):
                if not isinstance(g.get(k), (int, float)):
                    errs.append(f"{m} {name}: {k} is not a single number")
            if n > 1 and not isinstance(g.get("pitch"), (int, float)):
                errs.append(f"{m} {name}: {n} rows but no single pitch")
            if n > 1 and not g.get("pitch"):
                errs.append(f"{m} {name}: {n} rows with pitch 0 — rows would overlap")
    return errs


def row_counts_match_the_lap_mode():
    errs = []
    for m, want in (("3lap", 3), ("7lap", 7)):
        c = GRID["cards"][m]
        for name in ("lapIndex", "lapTime"):
            got = c["text"][name].get("n")
            if got != want:
                errs.append(f"{m} text.{name}: n={got}, expected {want}")
        if c["icons"]["parts"].get("n") != 3:
            errs.append(f"{m} icons.parts: n={c['icons']['parts'].get('n')}, expected 3")
        if c["text"]["totalTime"].get("n", 1) != 1:
            errs.append(f"{m} totalTime should be a single box")
    return errs


def rows_do_not_overlap_or_gap():
    """pitch >= height, and not absurdly larger — a row that overlaps its
    neighbour reads two lines at once, which is how 'GOLDEN W' got into a name."""
    errs = []
    for m in MODES:
        c = GRID["cards"][m]
        for name, g in [("icons.parts", c["icons"]["parts"])] + \
                       [(f"text.{k}", v) for k, v in c["text"].items()]:
            if g.get("n", 1) < 2:
                continue
            pitch, h = g["pitch"], g["h"]
            if pitch < h - 0.5:
                errs.append(f"{m} {name}: pitch {pitch} < height {h} — rows overlap")
            if pitch > h * 2:
                errs.append(f"{m} {name}: pitch {pitch} vs height {h} — suspicious gap")
    return errs


def groups_stay_inside_the_card():
    errs = []
    for m in MODES:
        c = GRID["cards"][m]
        cw, ch = c["card"]["w"], c["card"]["h"]
        items = [("icons.character", c["icons"]["character"]),
                 ("icons.flag", c["icons"]["flag"]),
                 ("icons.parts", c["icons"]["parts"])]
        items += [(f"text.{k}", v) for k, v in c["text"].items()]
        for name, g in items:
            n = g.get("n", 1)
            y0 = g.get("y0", g.get("y", 0))
            bottom = y0 + (n - 1) * g.get("pitch", 0) + g["h"]
            if g["x"] < 0 or g["x"] + g["w"] > cw + 1:
                errs.append(f"{m} {name}: x {g['x']}..{g['x'] + g['w']} outside card width {cw}")
            if y0 < 0 or bottom > ch + 1:
                errs.append(f"{m} {name}: y {y0}..{bottom} outside card height {ch}")
    return errs


def digit_systems_are_independent_and_consistent():
    """lap times and the total are different font sizes — they must not be
    collapsed into one system, and each must have one numeral width, one
    separator width and one slot per pattern character."""
    errs = []
    for m in MODES:
        d = GRID["cards"][m]["digits"]
        for k in ("lapTime", "totalTime"):
            if k not in d:
                errs.append(f"{m}: digits.{k} missing")
                continue
            s = d[k]
            pat = s.get("pattern", "")
            if len(s.get("slots", [])) != len(pat):
                errs.append(f"{m} digits.{k}: {len(s.get('slots', []))} slots "
                            f"for pattern {pat!r} ({len(pat)} glyphs)")
            for f in ("numW", "sepW", "h"):
                if not isinstance(s.get(f), (int, float)) or s[f] <= 0:
                    errs.append(f"{m} digits.{k}: {f} is {s.get(f)!r}")
            slots = s.get("slots") or []
            if slots != sorted(slots):
                errs.append(f"{m} digits.{k}: slots not left-to-right: {slots}")
        if d.get("lapTime", {}).get("h") == d.get("totalTime", {}).get("h") and \
                d.get("lapTime", {}).get("numW") == d.get("totalTime", {}).get("numW"):
            errs.append(f"{m}: lap and total digit systems are identical — the total "
                        f"is drawn in a larger font, so this is almost certainly wrong")
    return errs


def digit_slots_span_their_row():
    """The glyph run must fit inside the time box it lives in."""
    errs = []
    for m in MODES:
        c = GRID["cards"][m]
        for k in ("lapTime", "totalTime"):
            d, t = c["digits"][k], c["text"][k]
            pat = d["pattern"]
            last = d["slots"][-1] + (d["sepW"] if pat[-1] in ":." else d["numW"])
            span = (d["x"] - t["x"]) + last
            if span > t["w"] + 2:
                errs.append(f"{m} digits.{k}: glyphs span {span:.1f} px but the "
                            f"{k} box is {t['w']} px wide")
            if d["h"] > t["h"] + 2:
                errs.append(f"{m} digits.{k}: glyph height {d['h']} > box height {t['h']}")
    return errs


def grid_is_the_live_source():
    """The grid is what identity.py reads (MK8_CARD_GRID, default on), and the
    anchor that maps it onto production's per-frame card box must be present —
    without it every slot silently shifts by a few px and the benchmark gain
    (thin slots 73 -> 7) is lost with no test noticing."""
    import livetrial.identity as ident
    errs = []
    if not getattr(ident, "USE_CARD_GRID", False):
        errs.append("USE_CARD_GRID is off by default")
    anchor = GRID.get("productionAnchor") or {}
    for m in MODES:
        for slot in ("top", "bottom"):
            v = (anchor.get(m) or {}).get(slot)
            if not (isinstance(v, (list, tuple)) and len(v) == 2):
                errs.append(f"productionAnchor[{m}][{slot}] missing or malformed: {v!r}")
        got = ident._grid_slots("7laps" if m == "7lap" else "3laps", "top")
        if not got or set(got) != {"character", "kart", "wheel", "glider", "flag"}:
            errs.append(f"{m}: _grid_slots returned {sorted(got or [])}")
    return errs


def slot_sizes_stay_sane():
    """The grid supersedes the database's uniform cells, so its sizes must stay
    close to them — a body slot that drifts to 60x40 would still 'pass' every
    structural rule while quietly cropping the artwork."""
    try:
        from livetrial import identity_matcher as cam
    except Exception as e:  # noqa: BLE001
        return [f"cannot import matcher: {e}"]
    errs = []
    for m in MODES:
        c = GRID["cards"][m]
        key = "7laps" if m == "7lap" else "3laps"
        # production expresses slots against ITS card size; compare the shapes
        pw, ph = cam.DEPLOY_CARD[key]
        slots = cam.deploy_slot_boxes(key, pw, ph)
        gi = c["icons"]
        pairs = [("character", slots["character"], gi["character"]),
                 ("kart", slots["kart"], {"x": gi["parts"]["x"], "y": gi["parts"]["y0"],
                                          "w": gi["parts"]["w"], "h": gi["parts"]["h"]})]
        for name, ps, gb in pairs:
            if abs(ps[2] - gb["w"]) > MAX_ICON_DSIZE or abs(ps[3] - gb["h"]) > MAX_ICON_DSIZE:
                errs.append(f"{m} {name}: size {gb['w']}x{gb['h']} vs production "
                            f"{ps[2]:.1f}x{ps[3]:.1f} — beyond {MAX_ICON_DSIZE} px")
    return errs


CASES = [both_modes_present, new_ghost_offset_is_declared, groups_are_rule_bound,
         row_counts_match_the_lap_mode, rows_do_not_overlap_or_gap,
         groups_stay_inside_the_card, digit_systems_are_independent_and_consistent,
         digit_slots_span_their_row, grid_is_the_live_source, slot_sizes_stay_sane]


def run() -> int:
    failed = 0
    for fn in CASES:
        try:
            errs = fn()
        except Exception as e:  # noqa: BLE001
            import traceback
            errs = [f"exception: {e!r}", traceback.format_exc().splitlines()[-3].strip()]
        if errs:
            failed += 1
            print(f"  FAIL {fn.__name__}")
            for e in errs:
                print(f"         {e}")
        else:
            print(f"  ok   {fn.__name__}")
    print(f"\ncard grid: {len(CASES) - failed}/{len(CASES)} cases pass")
    print("  geometry reference: livetrial/config/CARD_GRID.md")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
