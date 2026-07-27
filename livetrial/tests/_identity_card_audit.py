"""Identity audit against the RESULT CARD'S OWN TEXT — real-frame ground truth.

Every result card prints the part names beside the icons ("Sports Coupé",
"Normal", "Super Glider"), and the PLAYER card's name strip prints the
character name including its colour variant ("Light-Blue Yoshi"). That text is
independent of the icon matcher, so it is ground truth for it: OCR the rows,
fuzzy-match them against the database names, and compare with what the matcher
picked from the icon alone.

This is the only identity check that runs on REAL frames at scale. The frozen
12-cell fixtures (`_id_scorer.py`) and the synthetic pool audits
(`_identity_self_audit.py`, `_flag_self_audit.py`) composite or freeze their
inputs, so they cannot see failures that depend on the live card's lighting —
which is exactly where the pooled-gain bug lived (see identity_matcher
`_per_template_gains`): a bright yellow player card sent the true body to rank
11 while every synthetic audit stayed green.

Point it at a corpus directory produced by replay_corpus.py; it re-reads each
finished run's settled result frame straight from the clip:

    python livetrial/tests/replay_corpus.py --out runs/_corpus --jobs 4
    python livetrial/tests/_identity_card_audit.py runs/_corpus

Flags carry no text, so they are listed with their scores for eyeballing, not
scored. Ghost characters likewise (the ghost strip shows the USER name).
"""

from __future__ import annotations

import difflib
import json
import os
import sys
from pathlib import Path

import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ["LT_GRID_DEBUG"] = "1"

REPO_ROOT = HERE.parents[1]
DB = json.loads((REPO_ROOT / "MK8DX Clean Assets" / "database.json").read_text(encoding="utf-8"))

from livetrial import identity as I           # noqa: E402
from livetrial import identity_matcher as M   # noqa: E402

COLL = {"kart": "vehicleBodies", "wheel": "vehicleTires", "glider": "vehicleGliders"}
READ_AT_MS = 4000   # after the finish event: digits/animation have settled

_reader = None


def reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en", "nl"], gpu=False, verbose=False)
    return _reader


def norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _table(kind: str) -> dict:
    return {norm(nm): rec["id"]
            for rec in DB["collections"][COLL[kind]]
            for nm in (rec.get("names") or {}).values() if nm}


def _best_name(txt: str, tbl: dict) -> tuple[str | None, float, str]:
    """Fuzzy-match OCR text, tolerating trailing junk from the times column."""
    words = txt.split()
    best = (None, 0.0, txt)
    for k in range(len(words), 0, -1):
        cand = norm(" ".join(words[:k]))
        if not cand:
            continue
        hit = difflib.get_close_matches(cand, list(tbl), n=1, cutoff=0.55)
        if hit:
            r = difflib.SequenceMatcher(None, cand, hit[0]).ratio()
            if r > best[1]:
                best = (tbl[hit[0]], r, " ".join(words[:k]))
    return best


def audit_frame(bgr, laps: int, tag: str, rows: list) -> None:
    I._GRID_DEBUG.clear()
    # no easyocr on the reader itself: the name-strip override stays OFF so the
    # character below is the pure ICON read, not the text we are checking against
    res = I.IdentityReader().read(bgr, laps)
    dbg = {d["owner"]: d for d in I._GRID_DEBUG}
    tables = {k: _table(k) for k in COLL}
    for owner in ("player", "ghost"):
        ident = res.get(owner)
        if not ident or owner not in dbg:
            continue
        cx1, _cy1, cx2, _cy2 = dbg[owner]["cardBox"]
        for kind in ("kart", "wheel", "glider"):
            x, y, w, h = dbg[owner]["slots"][kind]
            crop = bgr[max(0, y - 2):y + h + 2, x + w + 2:int(cx1 + (cx2 - cx1) * 0.635)]
            if crop.size == 0:
                continue
            big = cv2.resize(crop, (crop.shape[1] * 3, crop.shape[0] * 3), interpolation=cv2.INTER_CUBIC)
            txt = " ".join(r[1] for r in reader().readtext(big))
            gt, ratio, used = _best_name(txt, tables[kind])
            got = (ident.get(kind) or {}).get("id")
            gt = gt if ratio >= 0.72 else None
            ok = gt is not None and M._family_of(str(got)) == gt
            rows.append({"tag": tag, "owner": owner, "kind": kind, "gt": gt,
                         "got": got, "ok": ok if gt else None, "ocr": used})
            print(f"  {'OK  ' if ok else ('??  ' if gt is None else 'WRONG')} {tag:24s} {owner:6s} "
                  f"{kind:7s} card={str(gt):26s} icon={str(M._family_of(str(got))):26s} ocr='{used[:22]}'")
        if owner == "player":
            strip = I.IdentityReader(easyocr_reader=reader())._read_name_strip(bgr, dbg[owner]["cardBox"]) or ""
            ctab = {norm(nm): rec["id"]
                    for rec in DB["collections"]["characters"] + DB["relationships"]["characterVariants"]
                    for nm in (rec.get("names") or {}).values() if nm}
            gt, ratio, _u = _best_name(strip, ctab)
            got = (ident.get("character") or {}).get("id")
            gt = gt if ratio >= 0.80 else None
            ok = gt is not None and str(got) == gt
            rows.append({"tag": tag, "owner": owner, "kind": "character", "gt": gt,
                         "got": got, "ok": ok if gt else None, "ocr": strip})
            print(f"  {'OK  ' if ok else ('??  ' if gt is None else 'WRONG')} {tag:24s} {owner:6s} "
                  f"charact card={str(gt):26s} icon={str(got):26s} strip='{strip[:22]}'")
        f = ident.get("flag")
        rows.append({"tag": tag, "owner": owner, "kind": "flag", "gt": None,
                     "got": (f or {}).get("id"), "ok": None,
                     "score": (f or {}).get("score")})


def run(corpus: Path) -> int:
    rows: list = []
    for jf in sorted(corpus.glob("*.json")):
        j = json.loads(jf.read_text())
        clip = j.get("path") or ""
        if not clip or not Path(clip).exists():
            # older summaries carry only the file name — look it up in runs/
            found = list((HERE.parent / "runs").glob(f"*/{j['clip']}"))
            if not found:
                print(f"  (skip {jf.stem}: clip {j['clip']} not found)")
                continue
            clip = str(found[0])
        for r in j["runs"]:
            fin = [e[1] for e in r["events"] if e[0] == "finish"]
            if r["aborted"] or not fin or r.get("goAtMs") is None:
                continue
            cap = cv2.VideoCapture(clip)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.set(cv2.CAP_PROP_POS_FRAMES,
                    int((r["goAtMs"] + fin[0] + READ_AT_MS) / 1000.0 * fps))
            ok, bgr = cap.read()
            cap.release()
            if not ok:
                continue
            if bgr.shape[:2] != (720, 1280):
                bgr = cv2.resize(bgr, (1280, 720))
            audit_frame(bgr, r["lapCount"], f"{jf.stem[:18]}_r{r['run']}", rows)
    named = [r for r in rows if r["kind"] in ("kart", "wheel", "glider", "character")]
    scored = [r for r in named if r["ok"] is not None]
    wrong = [r for r in scored if not r["ok"]]
    unread = [r for r in named if r["ok"] is None]
    print("\n" + "=" * 70)
    print(f"  cards audited      : {len({(r['tag'], r['owner']) for r in rows})}")
    print(f"  text-verified reads: {len(scored) - len(wrong)}/{len(scored)}"
          f"   (unreadable text: {len(unread)})")
    for r in wrong:
        print(f"    WRONG {r['tag']} {r['owner']} {r['kind']}: card={r['gt']} icon={r['got']}")
    flags = [r for r in rows if r["kind"] == "flag"]
    print(f"  flags (no text — verify by eye): "
          f"{', '.join(sorted({str(r['got']) for r in flags}))}")
    for r in sorted(flags, key=lambda r: r.get("score") or 0)[:3]:
        print(f"    lowest-scoring: {r['tag']} {r['owner']} {r['got']} {r.get('score')}")
    return 1 if wrong else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: _identity_card_audit.py <corpus-dir from replay_corpus.py>")
    sys.exit(run(Path(sys.argv[1])))
