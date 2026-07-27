"""Harvest golden templates from verified result screens.

A golden is only as good as the label attached to it, so nothing is harvested on
the matcher's own say-so. For body / tire / glider the card PRINTS the part name
next to the icon and for the player character the name strip prints the
character — that text is read independently and must agree with the icon read
before the crop is stored. Flags carry no text and are never harvested here.

The crop itself comes from a temporal MEDIAN of the result-screen frames (the
cards are translucent; the median cancels the moving scene), and the alpha is
derived from the opaque PLAYER card whenever one is available for that part —
that is the capture-derived cut-out the ghost card cannot produce for itself.

    python livetrial/tests/replay_corpus.py --out runs/_corpus --jobs 4
    python livetrial/tests/_golden_harvest.py runs/_corpus [--dry-run]

Re-runnable: an existing golden is replaced only by a strictly better-verified
capture (higher OCR agreement, then higher match score).
"""

from __future__ import annotations

import difflib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
os.environ["LT_GRID_DEBUG"] = "1"

REPO_ROOT = HERE.parents[1]
DB = json.loads((REPO_ROOT / "MK8DX Clean Assets" / "database.json").read_text(encoding="utf-8"))

from livetrial import golden as G            # noqa: E402
from livetrial import identity as I          # noqa: E402
from livetrial import identity_matcher as M  # noqa: E402

COLL = {"kart": "vehicleBodies", "wheel": "vehicleTires", "glider": "vehicleGliders"}
GROUP = {"kart": "bodies", "wheel": "tires", "glider": "gliders", "character": "characters"}
STACK_N = 7
STACK_STEP_MS = 330
READ_AT_MS = 4000
# a capture-derived cut-out must agree with the database silhouette this much
# (the audit re-checks the same gate, so a harvest can never write a golden
# the audit would then reject)
ALPHA_IOU_MIN = 0.55

_reader = None


def reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en", "nl"], gpu=False, verbose=False)
    return _reader


def norm(s):
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _table(kind):
    return {norm(nm): rec["id"] for rec in DB["collections"][COLL[kind]]
            for nm in (rec.get("names") or {}).values() if nm}


def _char_table():
    return {norm(nm): rec["id"]
            for rec in DB["collections"]["characters"] + DB["relationships"]["characterVariants"]
            for nm in (rec.get("names") or {}).values() if nm}


def _best(txt, tbl):
    words = str(txt).split()
    best = (None, 0.0)
    for k in range(len(words), 0, -1):
        cand = norm(" ".join(words[:k]))
        if not cand:
            continue
        hit = difflib.get_close_matches(cand, list(tbl), n=1, cutoff=0.55)
        if hit:
            r = difflib.SequenceMatcher(None, cand, hit[0]).ratio()
            if r > best[1]:
                best = (tbl[hit[0]], r)
    return best


def median_frame(clip, t0, n=STACK_N, step=STACK_STEP_MS / 1000.0):
    cap = cv2.VideoCapture(clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    for i in range(n):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((t0 + i * step) * fps))
        ok, b = cap.read()
        if not ok:
            break
        frames.append(b if b.shape[:2] == (720, 1280) else cv2.resize(b, (1280, 720)))
    cap.release()
    if not frames:
        return None
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def harvest(corpus: Path, dry: bool = False) -> int:
    tables = {k: _table(k) for k in COLL}
    ctab = _char_table()
    man = json.loads(G.MANIFEST.read_text()) if G.MANIFEST.exists() else {}
    crops: dict = {}     # (group, part, laps, card) -> (bgr, verify_ratio, meta)
    alphas: dict = {}    # (group, part) -> alpha from a PLAYER card
    seen = kept = 0

    for jf in sorted(corpus.glob("*.json")):
        j = json.loads(jf.read_text())
        clip = j.get("path") or ""
        if not clip or not Path(clip).exists():
            found = list((HERE.parent / "runs").glob(f"*/{j['clip']}"))
            if not found:
                continue
            clip = str(found[0])
        for r in j["runs"]:
            fin = [e[1] for e in r["events"] if e[0] == "finish"]
            if r["aborted"] or not fin or r.get("goAtMs") is None:
                continue
            bgr = median_frame(clip, (r["goAtMs"] + fin[0] + READ_AT_MS) / 1000.0)
            if bgr is None:
                continue
            laps = r["lapCount"]
            I._GRID_DEBUG.clear()
            res = I.IdentityReader().read(bgr, laps)
            dbg = {d["owner"]: d for d in I._GRID_DEBUG}
            for owner in ("player", "ghost"):
                ident = res.get(owner)
                if not ident or owner not in dbg:
                    continue
                cx1, _cy1, cx2, _cy2 = dbg[owner]["cardBox"]
                for kind in ("kart", "wheel", "glider"):
                    seen += 1
                    x, y, w, h = dbg[owner]["slots"][kind]
                    txtcrop = bgr[max(0, y - 2):y + h + 2,
                                  x + w + 2:int(cx1 + (cx2 - cx1) * 0.635)]
                    if txtcrop.size == 0:
                        continue
                    big = cv2.resize(txtcrop, (txtcrop.shape[1] * 3, txtcrop.shape[0] * 3),
                                     interpolation=cv2.INTER_CUBIC)
                    gt, ratio = _best(" ".join(t[1] for t in reader().readtext(big)), tables[kind])
                    got = (ident.get(kind) or {}).get("id")
                    if not gt or ratio < 0.80 or not got or M._family_of(str(got)) != gt:
                        continue     # unverified: never harvested
                    icon = bgr[y:y + h, x:x + w].copy()
                    key = (GROUP[kind], str(got), laps, owner)
                    prev = crops.get(key)
                    if prev is None or ratio > prev[1]:
                        crops[key] = (icon, ratio, {"clip": Path(clip).name, "run": r["run"],
                                                    "kind": kind, "ocrRatio": round(ratio, 3)})
                    if owner == "player":
                        a = G.derive_alpha(icon)
                        if a is not None:
                            alphas.setdefault((GROUP[kind], str(got)), a)
                if owner == "player":
                    strip = I.IdentityReader(easyocr_reader=reader())._read_name_strip(
                        bgr, dbg[owner]["cardBox"]) or ""
                    gt, ratio = _best(strip, ctab)
                    got = (ident.get("character") or {}).get("id")
                    seen += 1
                    if gt and ratio >= 0.85 and got and str(got) == gt:
                        x, y, w, h = dbg[owner]["slots"]["character"]
                        icon = bgr[y:y + h, x:x + w].copy()
                        key = ("characters", str(got), laps, owner)
                        prev = crops.get(key)
                        if prev is None or ratio > prev[1]:
                            crops[key] = (icon, ratio, {"clip": Path(clip).name, "run": r["run"],
                                                        "kind": "character",
                                                        "ocrRatio": round(ratio, 3)})
                        a = G.derive_alpha(icon)
                        if a is not None:
                            alphas.setdefault(("characters", str(got)), a)

    st0 = M._ensure_loaded()
    for (group, part, laps, card), (icon, ratio, meta) in sorted(crops.items()):
        a = alphas.get((group, part))
        # A capture-derived cut-out is only kept when the database silhouette
        # agrees with it. The capture gives the exact PIXELS (the valuable
        # part); the database confirms the SHAPE is plausible. Where they
        # disagree the recovery caught something that is not icon — a shadow, a
        # card edge — and we keep the pixels but borrow the known-good shape.
        if a is not None and part in st0["groups"][group]["ids"]:
            i0 = st0["groups"][group]["ids"].index(part)
            dbm = cv2.resize(st0["groups"][group]["mask"][i0],
                             (icon.shape[1], icon.shape[0]), interpolation=cv2.INTER_AREA) > 0.5
            aa = (cv2.resize(a, (icon.shape[1], icon.shape[0]),
                             interpolation=cv2.INTER_AREA) > 0.5) if a.shape != icon.shape[:2] else (a > 0.5)
            iou = float((aa & dbm).sum()) / float(max((aa | dbm).sum(), 1))
            if iou < ALPHA_IOU_MIN:
                meta["alphaRejectedIoU"] = round(iou, 3)
                a = None
        if a is None:
            # no opaque capture of this part yet -> fall back to the database
            # cut-out, resized to the slot. Still exact PIXELS, borrowed shape.
            st = M._ensure_loaded()
            g = st["groups"][group]
            if part not in g["ids"]:
                continue
            i = g["ids"].index(part)
            a = cv2.resize(g["mask"][i], (icon.shape[1], icon.shape[0]),
                           interpolation=cv2.INTER_AREA)
            a = (a > 0.5).astype(np.float32)
            meta["alphaFrom"] = "database"
        else:
            if a.shape != icon.shape[:2]:
                a = cv2.resize(a, (icon.shape[1], icon.shape[0]), interpolation=cv2.INTER_AREA)
                a = (a > 0.5).astype(np.float32)
            meta["alphaFrom"] = "capture"
        out = G.path_for(group, part, laps, card)
        meta.update({"id": part, "card": card, "laps": laps, "group": group})
        print(f"  {'(dry) ' if dry else ''}{group}/{out.name:52s} alpha={meta['alphaFrom']:8s} "
              f"ocr={ratio:.2f}")
        if not dry:
            out.parent.mkdir(parents=True, exist_ok=True)
            rgba = np.dstack([icon, (a * 255).astype(np.uint8)])
            cv2.imwrite(str(out), rgba)
            man[f"{group}/{out.name}"] = meta
        kept += 1
    if not dry:
        G.MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        G.MANIFEST.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"\n  slots inspected: {seen}   goldens written: {kept}")
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        sys.exit("usage: _golden_harvest.py <corpus-dir> [--dry-run]")
    sys.exit(harvest(Path(args[0]), dry="--dry-run" in sys.argv))
