"""Staff-ghost split extraction: what must contribute, and what must not.

This writes into a shared database, so the interesting cases are the REJECTIONS.
A wrong split set is worse than a missing one: it is indistinguishable from real
data once published.

    python livetrial/tests/test_staffsplits.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from livetrial import staffsplits as S  # noqa: E402

TRACK, CC, TOTAL = "track.mario_kart_stadium", "200", 81984
LAPS = [28960, 26813, 26211]
LOAD = {"characterId": "character.gold_mario", "bodyId": "body.gold_kart",
        "tireId": "tire.gold_wheels", "gliderId": "glider.gold_glider"}
STAFF = {(TRACK, CC): {"id": "nintendo_staff.time.200cc.mario_kart_stadium",
                       "timeMs": TOTAL, "playerName": "Nin★Sophia",
                       "countryId": "country.de", "loadout": dict(LOAD)}}


def _run(total=TOTAL, laps=None, load=None, track=TRACK, cc=CC, name="Nin★Sophia"):
    laps = LAPS if laps is None else laps
    load = LOAD if load is None else load
    ghost = {k: {"id": v} for k, v in
             (("character", load.get("characterId")),
              ("kart", load.get("bodyId")),
              ("wheel", load.get("tireId")),
              ("glider", load.get("gliderId"))) if v}
    if name is not None:
        ghost["name"] = name
    return {"context": {"cc": cc, "trackName": {"trackId": track}},
            "results": {"ghost": {"totalMs": total, "lapTimesMs": laps}},
            "identity": {"ghost": ghost}}


def genuine_staff_ghost_contributes():
    c = S.contribution(_run(), STAFF, "t")
    if not c or "_reject" in c:
        return [f"rejected a genuine staff ghost: {c}"]
    errs = []
    if c["splits"]["lapTimesMs"] != LAPS:
        errs.append(f"splits {c['splits']['lapTimesMs']} != {LAPS}")
    if c["playerName"] != "Nin★Sophia":
        errs.append("name not taken from the database")
    if c["mode"] != 200:
        errs.append(f"mode {c['mode']} != 200")
    return errs


def a_players_own_ghost_never_contributes():
    """The common case by far: racing your own PB ghost. Its total will not be
    the staff time, and nothing else may let it through."""
    c = S.contribution(_run(total=76561, laps=[26000, 25000, 25561]), STAFF, "t")
    return [] if c and "_reject" in c else ["a non-staff total was accepted"]


def laps_that_do_not_sum_are_rejected():
    c = S.contribution(_run(laps=[28960, 26813, 26210]), STAFF, "t")
    return [] if c and "_reject" in c else ["laps not summing to the total were accepted"]


def an_unread_lap_is_rejected():
    c = S.contribution(_run(laps=[28960, None, 26211]), STAFF, "t")
    return [] if c and "_reject" in c else ["an unread lap was accepted"]


def a_different_loadout_is_rejected():
    c = S.contribution(_run(load=dict(LOAD, characterId="character.mario")), STAFF, "t")
    return [] if c and "_reject" in c else ["a disagreeing loadout was accepted"]


def a_missing_staff_name_is_rejected():
    c = S.contribution(_run(name=None), STAFF, "t")
    return [] if c and "_reject" in c else ["a missing staff name was accepted"]


def a_different_staff_name_is_rejected():
    c = S.contribution(_run(name="Nin★Rie"), STAFF, "t")
    return [] if c and "_reject" in c else ["a disagreeing staff name was accepted"]


def a_colour_variant_still_contributes():
    """The database stores the BASE part; the matcher reports the variant it saw.
    `body_variant.sport_bike.001_orange` and `body.sport_bike` are the same kart,
    and demanding an exact id rejected a genuine staff ghost."""
    c = S.contribution(_run(load=dict(LOAD, bodyId="body_variant.gold_kart.001_x")),
                       STAFF, "t")
    return [] if c and "_reject" not in c else [f"a colour variant was rejected: {c}"]


def the_wrong_class_is_rejected():
    c = S.contribution(_run(cc="150"), STAFF, "t")
    return [] if c and "_reject" in c else ["the 200cc time was accepted as 150cc"]


def conflicting_splits_are_reported_not_overwritten():
    """A staff ghost is fixed data. Two different split sets for one entry means
    one read is wrong, and picking either silently would publish it."""
    import json
    import tempfile
    d = Path(tempfile.mkdtemp())
    for i, laps in enumerate((LAPS, [28960, 26814, 26210]), start=1):
        s = d / f"live_{i}"
        s.mkdir()
        (s / "report.json").write_text(json.dumps(
            {"runs": [dict(_run(laps=laps), run=1)]}), encoding="utf-8")
    res = S.scan(d, {"collections": {"nintendoStaffTimes": [
        {"trackId": TRACK, "mode": 200, "timeMs": TOTAL,
         "playerName": "Nin★Sophia", "loadout": dict(LOAD)}]}})
    if not res["conflicts"]:
        return ["disagreeing split sets did not raise a conflict"]
    if len(res["contributions"]) != 1:
        return [f"expected the first to stand, got {len(res['contributions'])}"]
    return []


CASES = [genuine_staff_ghost_contributes, a_players_own_ghost_never_contributes,
         laps_that_do_not_sum_are_rejected, an_unread_lap_is_rejected,
         a_different_loadout_is_rejected, a_missing_staff_name_is_rejected,
         a_different_staff_name_is_rejected, a_colour_variant_still_contributes,
         the_wrong_class_is_rejected, conflicting_splits_are_reported_not_overwritten]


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
    print(f"\nstaff splits: {len(CASES) - failed}/{len(CASES)} cases pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
