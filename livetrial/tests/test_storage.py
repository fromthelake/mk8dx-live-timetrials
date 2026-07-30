"""Retention-policy regression: what survives a disk-space trim.

Deleting recordings is irreversible, so the policy is tested on a synthetic
inventory rather than trusted: a personal best from three months ago must
outlive twenty recent practice clips, and a budget that cannot hold what the
user asked to protect must SAY so instead of quietly dropping a record.

Run:  python livetrial/tests/test_storage.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from livetrial.storage import GB, Clip, Settings, plan  # noqa: E402

DAY = 86400.0


def clip(name, *, gb=1.0, age_days=0.0, track=None, cc="150", ms=None,
         record=False, pinned=False):
    return Clip(path=Path(f"s/{name}.mp4"), bytes=int(gb * GB),
                mtime=1_000_000.0 - age_days * DAY, session="s",
                run=1, track=track, cc=cc, timeMs=ms, newRecord=record, pinned=pinned)


def files(entries):
    return {e["file"].split("/")[-1].replace(".mp4", "") for e in entries}


def case(name, clips, settings, *, kept=(), dropped=(), warns=()):
    p = plan(clips, settings)
    k, d = files(p["keep"]), files(p["delete"])
    errs = []
    for f in kept:
        if f not in k:
            errs.append(f"{f} should be KEPT (reasons: "
                        f"{next((e['reasons'] for e in p['keep'] + p['delete'] if e['file'].endswith(f + '.mp4')), None)})")
    for f in dropped:
        if f not in d:
            errs.append(f"{f} should be DELETED")
    codes = {w["code"] for w in p["warnings"]}
    for w in warns:
        if w not in codes:
            errs.append(f"missing warning {w} (got {sorted(codes)})")
    return name, errs


def build():
    out = []

    # 0. fresh installs should start at the measured one-best-run-per-course floor
    #    shown in the dashboard (96 courses ~= 50 GB with the current encoder).
    d = Settings()
    out.append(("default_budget_covers_one_best_per_course",
                [] if d.maxTotalGb >= 50 else [f"default budget is {d.maxTotalGb} GB, expected at least 50 GB"]))

    # 1. a personal best outlives newer practice clips
    old_pb = clip("pb", gb=1, age_days=90, track="t.a", ms=90000)
    practice = [clip(f"p{i}", gb=1, age_days=i, track="t.a", ms=95000 + i) for i in range(8)]
    out.append(case("pb_survives_newer_practice", [old_pb] + practice,
                    Settings(maxTotalGb=4, keepLatest=2),
                    kept=["pb", "p0", "p1"], dropped=["p7", "p6"]))

    # 2. the LATEST new record per track+cc is protected, an older one is not
    rec_old = clip("rec_old", gb=1, age_days=60, track="t.b", ms=91000, record=True)
    rec_new = clip("rec_new", gb=1, age_days=10, track="t.b", ms=90500, record=True)
    filler = [clip(f"f{i}", gb=1, age_days=i, track="t.c", ms=99000) for i in range(6)]
    out.append(case("latest_record_protected", [rec_old, rec_new] + filler,
                    Settings(maxTotalGb=4, keepLatest=1, keepBest=False),
                    kept=["rec_new"], dropped=["rec_old"]))

    # 3. a pinned clip is never dropped, whatever the budget says
    pin = clip("pinned", gb=3, age_days=200, track="t.d", ms=99999, pinned=True)
    out.append(case("pin_always_wins", [pin] + [clip(f"n{i}", gb=1, age_days=i) for i in range(4)],
                    Settings(maxTotalGb=2, keepLatest=0, keepBest=False, keepRecords=False),
                    kept=["pinned"], warns=["protected_over_budget"]))

    # 4. protection exceeding the budget is REPORTED, never silently resolved
    recs = [clip(f"r{i}", gb=2, age_days=i, track=f"t.{i}", ms=90000, record=True) for i in range(5)]
    name, errs = case("protected_over_budget_warns", recs,
                      Settings(maxTotalGb=4, keepLatest=0, keepBest=False),
                      kept=[f"r{i}" for i in range(5)], warns=["protected_over_budget"])
    p = plan(recs, Settings(maxTotalGb=4, keepLatest=0, keepBest=False))
    if p["delete"]:
        errs.append("deleted a protected record to satisfy the budget")
    out.append((name, errs))

    # 5. "keep latest N" that cannot fit the budget is flagged
    out.append(case("keep_latest_over_budget_warns",
                    [clip(f"b{i}", gb=2, age_days=i) for i in range(10)],
                    Settings(maxTotalGb=5, keepLatest=10, keepBest=False, keepRecords=False),
                    warns=["keep_latest_over_budget"]))

    # 6. plain oldest-first trim when nothing is protected
    out.append(case("oldest_first_when_unprotected",
                    [clip(f"o{i}", gb=1, age_days=i) for i in range(6)],
                    Settings(maxTotalGb=3, keepLatest=0, keepBest=False, keepRecords=False),
                    kept=["o0", "o1", "o2"], dropped=["o5", "o4", "o3"]))

    # 7. a clip with no run behind it (manual REC) is ordinary, droppable data
    out.append(case("unlinked_clip_is_droppable",
                    [clip("manual", gb=2, age_days=30)]
                    + [clip(f"m{i}", gb=1, age_days=i, track="t.e", ms=90000 + i) for i in range(3)],
                    Settings(maxTotalGb=3, keepLatest=1),
                    dropped=["manual"]))

    # 8. low disk raises an alert (and the recording block is decided on it)
    p = plan([clip("x", gb=1)], Settings(minFreeGb=5), free_bytes=int(1 * GB))
    out.append(("low_disk_alerts",
                [] if any(w["code"] == "low_disk" for w in p["warnings"])
                else ["no low_disk warning below the floor"]))

    # 9. a new record whose TRACK was never identified is still protected
    #    (a clip that starts mid-race has no menu screens, so no track OCR —
    #    it is exactly the clip a user would be angry to lose)
    out.append(case("record_without_track_protected",
                    [clip("untracked_rec", gb=1, age_days=120, track=None, record=True)]
                    + [clip(f"w{i}", gb=1, age_days=i) for i in range(5)],
                    Settings(maxTotalGb=3, keepLatest=1, keepBest=False),
                    kept=["untracked_rec"], dropped=["w4"]))

    # 10. best-per-track is per CC class, not per track
    a150 = clip("a150", gb=1, age_days=50, track="t.f", cc="150", ms=90000)
    a200 = clip("a200", gb=1, age_days=50, track="t.f", cc="200", ms=120000)
    out.append(case("best_is_per_cc", [a150, a200] + [clip(f"z{i}", gb=1, age_days=i) for i in range(4)],
                    Settings(maxTotalGb=3, keepLatest=0, keepRecords=False),
                    kept=["a150", "a200"]))
    return out


def run() -> int:
    failed = 0
    for name, errs in build():
        if errs:
            failed += 1
            print(f"  FAIL {name}")
            for e in errs:
                print(f"         {e}")
        else:
            print(f"  ok   {name}")
    total = len(build())
    print(f"\nstorage retention: {total - failed}/{total} cases pass")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
