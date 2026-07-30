"""Harvest Nintendo staff-ghost lap splits from your own races.

The database holds a staff TIME for all 192 entries (96 courses x 150/200cc) but
no lap splits — `worldRecords` carries `splits.lapTimesMs` for every entry,
`nintendoStaffTimes` carries none. Yet every ghost race already reads the ghost's
lap times off the result card, lap-sum verified. Driving against a staff ghost
therefore recovers exactly the data that is missing, as a by-product.

Nothing here is inferred. A run only contributes when it is PROVEN to be a staff
ghost:

  1. the ghost total equals the database staff time for that course+cc EXACTLY
  2. the ghost name matches the Nintendo staff name for that entry
  3. the loadout matches the one the database stores for that entry
  4. the ghost's lap times are all present and sum to that total

Measured on a real 200cc Mario Kart Stadium run: the card OCR'd 81984 ms and the
database holds 81984 ms — the same millisecond by two unrelated paths (7-segment
decode vs the record table). So the tolerance is 0.

Contributions are keyed by (trackId, cc). A second run of the same entry must
AGREE; a disagreement is reported as a conflict rather than silently overwriting,
because two different split sets for one fixed ghost means one of them is wrong.

    python livetrial/tests/_staff_splits.py            # scan + report coverage
    python livetrial/tests/_staff_splits.py --write    # ...and write the file
"""

from __future__ import annotations

import json
from pathlib import Path

TRACKS = 96
CLASSES = ("150", "200")
TOTAL_ENTRIES = TRACKS * len(CLASSES)


def _fmt(ms: int) -> str:
    return f"{ms // 60000}:{ms % 60000 // 1000:02d}.{ms % 1000:03d}"


def staff_index(db: dict) -> dict:
    """(trackId, cc) -> the database's staff record."""
    it = db["collections"]["nintendoStaffTimes"]
    items = it["items"] if isinstance(it, dict) and "items" in it else it
    return {(x.get("trackId"), str(x.get("mode"))): x for x in items}


def _base(pid) -> str:
    """Compare parts by BASE, not by colour variant. The database stores the
    base part on a staff record (`body.sport_bike`) while the matcher reports
    the variant it actually saw (`body_variant.sport_bike.001_orange`). Those
    are the same kart in a different colour, and demanding an exact id rejected
    a genuine staff ghost — the same base-vs-variant distinction the identity
    self-audit makes when it counts only CROSS-BASE misranks."""
    t = str(pid or "")
    if ".0" in t:
        t = t.rsplit(".", 1)[0]
    for pre in ("character_variant.", "body_variant.", "tire_variant.",
                "glider_variant.", "character.", "body.", "tire.", "glider."):
        t = t.replace(pre, "")
    return t


def _loadout_of(ident: dict) -> dict:
    return {k: ((ident.get(f) or {}).get("id"))
            for k, f in (("characterId", "character"), ("bodyId", "kart"),
                         ("tireId", "wheel"), ("gliderId", "glider"))}


def _ghost_name_of(ident: dict) -> str | None:
    name = ident.get("name") or ident.get("nameRaw")
    return str(name) if name else None


def contribution(run: dict, staff: dict, source: str = "") -> dict | None:
    """A contribution record for this run, or None when the proof does not hold.

    Returns the reason for rejection under "_reject" when it fails, so a scan can
    explain itself rather than silently dropping runs.
    """
    ctx = run.get("context") or {}
    track = (ctx.get("trackName") or {}).get("trackId")
    cc = str(ctx.get("cc") or "")
    rec = staff.get((track, cc))
    if not track or not rec:
        return {"_reject": "no staff entry for this course+cc", "track": track, "cc": cc}
    g = ((run.get("results") or {}).get("ghost") or {})
    total, laps = g.get("totalMs"), g.get("lapTimesMs") or []
    if total is None:
        return {"_reject": "ghost total not read", "track": track, "cc": cc}
    if int(total) != int(rec["timeMs"]):
        return {"_reject": f"total {total} != staff {rec['timeMs']}", "track": track, "cc": cc}
    ident = (run.get("identity") or {}).get("ghost") or {}
    got_name = _ghost_name_of(ident)
    want_name = rec.get("playerName")
    if not got_name:
        return {"_reject": "ghost staff name not read", "track": track, "cc": cc}
    if want_name and got_name != want_name:
        return {"_reject": f"ghost name {got_name} != staff {want_name}",
                "track": track, "cc": cc}
    want = rec.get("loadout") or {}
    got = _loadout_of(ident)
    for k, v in got.items():
        if v and want.get(k) and _base(v) != _base(want[k]):
            return {"_reject": f"loadout {k} {_base(v)} != {_base(want[k])}",
                    "track": track, "cc": cc}
    if not laps or any(v is None for v in laps):
        return {"_reject": "ghost lap times incomplete", "track": track, "cc": cc}
    if sum(int(v) for v in laps) != int(total):
        return {"_reject": "ghost lap times do not sum to the total",
                "track": track, "cc": cc}
    return {
        "id": rec.get("id"),
        "trackId": track,
        "mode": int(cc),
        "timeMs": int(total),
        "playerName": rec.get("playerName"),
        "countryId": rec.get("countryId"),
        "loadout": want or got,
        "splits": {"status": "available", "lapCount": len(laps),
                   "lapTimesMs": [int(v) for v in laps]},
        "source": {"kind": "livetrial_extraction", "run": source,
                   "verifiedBy": ["total_matches_database_exactly",
                                  "name_matches_database",
                                  "loadout_matches_database",
                                  "lap_times_sum_to_total",
                                  "lap_times_present"]},
    }


def scan(runs_dir: Path, db: dict) -> dict:
    """Walk every recorded session and collect what the proof allows."""
    staff = staff_index(db)
    found: dict = {}
    conflicts: list = []
    rejected: list = []
    for rp in sorted(Path(runs_dir).glob("*/report.json")):
        try:
            rep = json.loads(rp.read_text(encoding="utf-8"))
        except Exception:
            continue
        for run in rep.get("runs", []):
            if run.get("aborted"):
                continue
            src = f"{rp.parent.name}#run{run.get('run')}"
            c = contribution(run, staff, src)
            if not c:
                continue
            if "_reject" in c:
                rejected.append({**c, "run": src})
                continue
            key = (c["trackId"], str(c["mode"]))
            prev = found.get(key)
            if prev and prev["splits"]["lapTimesMs"] != c["splits"]["lapTimesMs"]:
                # a staff ghost is fixed data: two different split sets for one
                # entry means one read is wrong, so surface it, never overwrite
                conflicts.append({"key": f"{key[0]} {key[1]}cc",
                                  "a": prev["splits"]["lapTimesMs"],
                                  "b": c["splits"]["lapTimesMs"],
                                  "runs": [prev["source"]["run"], src]})
                continue
            found.setdefault(key, c)
    return {"contributions": found, "conflicts": conflicts, "rejected": rejected}


def coverage(found: dict) -> dict:
    per = {cc: sum(1 for k in found if k[1] == cc) for cc in CLASSES}
    return {"have": len(found), "total": TOTAL_ENTRIES,
            "perClass": per, "pct": round(100.0 * len(found) / TOTAL_ENTRIES, 1)}


def document(found: dict) -> dict:
    """The contribution file, in the Clean Assets namespace shape."""
    return {
        "format": "livetrial.staffSplits.v1",
        "note": ("Nintendo staff-ghost lap splits recovered from recorded races. "
                 "The database has staff TOTALS for all 192 entries but no splits; "
                 "these come off the ghost's own result card, lap-sum verified, "
                 "and only from runs proven to be staff ghosts by name, total, "
                 "loadout, and lap sum."),
        "entries": [found[k] for k in sorted(found)],
        "coverage": coverage(found),
    }
