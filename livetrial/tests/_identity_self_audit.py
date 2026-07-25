"""Pool-wide identity self-audit for characters / bodies / tires / gliders.

Sibling of `_flag_self_audit.py`, extended to the other four loadout
categories. For every reference template in a category, composite that
reference into the CALIBRATED loadout slot for that category (built exactly the
way `identity._read_card` builds it: `deploy_slot_boxes` on the fixed 3-lap
card box), then run it through the SAME matcher path the live reader uses,
INCLUDING the per-category discriminators:

  - characters : identify_crop_search(..., "characters", search=1, topk=8)
                 then _char_achromatic_rerank  (fires on achromatic winner)
  - bodies     : identify_crop_search(..., "bodies",    search=1, topk=8)
  - tires      : identify_crop_search(..., "tires",     search=1, topk=8)
                 then _tire_disambiguate        (fires on hub near-tie)
  - gliders    : identify_crop_search(..., "gliders",   search=1, topk=8)

subset_ids is intentionally None (pool-wide): the point is to prove every
reference surfaces ITSELF as #1 against the WHOLE pool, and to surface the
dangerously-close confusable partners (thin margin < 0.02) — the same thing the
flag audit did for countries.

Two passes per category, exactly like the flag audit:
  CLEAN   (wash=0.0)  -> pure matcher cross-collision
  WASHED  (wash=0.12) -> translucent-card realism (blend toward card bg + 1px
                          jitter), so we can separate real matcher gaps from
                          synthetic-wash light/edge artefacts.

REALISTIC BACKGROUND (2026-07-25): an earlier version composited every
reference onto a uniform grey-200 slot, pushing the crop-mean to ~0.78. That
forced identify_crop's pooled gain-normalisation to its 0.6 floor and dimmed
small-mask parts ~40%, manufacturing a FALSE "small round kart -> Triforcer"
body cluster (and inflated tire cross-base ties) that does NOT exist on real
frames. Each reference is now composited onto a per-category card background
whose brightness matches the PRODUCTION crop-mean regime (measured from a real
result frame: char ~0.70, kart ~0.50, wheel ~0.49, glider ~0.64), so the
gain-normalisation behaves exactly as it does live. See `_slot_backgrounds`.

READ-ONLY diagnostic: imports the matcher + identity read-only, changes
nothing. Run:  python livetrial/tests/_identity_self_audit.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from livetrial import identity as I  # noqa: E402
from livetrial import identity_matcher as cam  # noqa: E402

# Build the calibrated slots exactly as _read_card does on the fixed 3-lap
# capture-card grid. cw/ch = the documented card size; ox/oy = a representative
# placement on a blank frame (only size + relative slot offsets matter here).
LAPS = "3laps"
OX, OY = 549, 120
CW = 1232.0 - 549.0    # 683, documented card width (_CARD_X)
CH = 227.0             # _CARD_HEIGHT[3]
CARD_BG = (200, 200, 200)   # BGR grey filling the frame OUTSIDE the slot (unused by the matcher)
WASH = 0.12                 # blend fraction toward the translucent card bg
THIN = 0.02                 # "dangerously close" score-margin threshold

# Real result frame the per-category card backgrounds are measured from. The
# scenario fixtures are cut straight from timetrials_tests.mp4, so this is an
# actual production card. 3lap_solo_off0 has a clean player card and no ghost.
_BG_FIXTURE = HERE / "scenario_fixtures" / "3lap_solo_off0.png"


def _slot_backgrounds():
    """Per-category card-background grey reproducing the PRODUCTION crop-mean
    regime, replacing the old uniform grey-200 (see module docstring).

    Extract each category's real slot crop from `_BG_FIXTURE` (the region the
    live reader actually reads) and fill the transparent template region with a
    NEUTRAL grey at that slot's measured mean brightness. The mean is what drives
    identify_crop's pooled gain-normalisation, so matching it per category makes
    the audit's gain behave exactly as it does live. A flat grey (rather than the
    real textured crop) is used deliberately: pasting the real crop lets its own
    icon bleed through the transparent template pixels and biases every rival
    comparison (measured: characters collapse to near-ties, tires get WORSE),
    whereas a neutral grey at the right brightness is unbiased and icon-free."""
    reader = I.IdentityReader()
    img = cv2.imread(str(_BG_FIXTURE))
    if img is None:
        return {k: CARD_BG for k in ("character", "kart", "wheel", "glider")}
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    _, yp = reader._probe._best_y(rgb, "player")
    x1, y1, x2, y2 = reader._card_box(yp, 3)
    rs = cam.deploy_slot_boxes("3laps", x2 - x1, y2 - y1)
    bg = {}
    for kind in ("character", "kart", "wheel", "glider"):
        sx, sy, sw, sh = rs[kind]
        bx, by = int(x1 + sx), int(y1 + sy)
        crop = img[by:by + int(round(sh)), bx:bx + int(round(sw))]
        v = int(round(float(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).mean()))) if crop.size else 128
        bg[kind] = (v, v, v)
    return bg


SLOT_BG = _slot_backgrounds()

# category -> (matcher group, discriminator or None)
CATS = [
    ("character", "characters", "char"),
    ("kart",      "bodies",     None),
    ("wheel",     "tires",      "tire"),
    ("glider",    "gliders",    None),
]


def _base_map():
    """rid -> base-part id, for bodies/gliders. In production the body/tire/
    glider pool is restricted by parts_subset_for_character to ONE colour
    variant per base part, so a template losing to a DIFFERENT colour of the
    SAME base is benign (that rival is never in the same subset). Only a
    collision ACROSS base parts is a real production risk. Characters/tires have
    no such subset filtering, so every collision there counts."""
    db = cam._load_db()
    m = {}
    for coll in ("vehicleBodies", "vehicleGliders", "vehicleTires"):
        for rec in db["collections"][coll]:
            m[rec["id"]] = rec["id"]
    for v in db["relationships"]["bodyVariants"]:
        m[v["id"]] = v.get("bodyId", v["id"])
    for v in db["relationships"]["gliderVariants"]:
        m[v["id"]] = v.get("gliderId", v["id"])
    return m


def _slot_box(kind: str):
    """The calibrated absolute slot box (x,y,w,h) for a category, built the same
    way _read_card does (deploy_slot_boxes on the fixed card)."""
    slots = cam.deploy_slot_boxes(LAPS, CW, CH)
    sx, sy, sw, sh = slots[kind]
    return (OX + sx, OY + sy, sw, sh)


def _composite(rgb01, mask, box, jitter, wash, bg):
    """Composite one reference template into `box` on a card-bg frame, with an
    optional translucent-card wash and integer jitter. `bg` is the per-category
    card-background BGR grey (production crop-mean regime) the transparent
    template region is filled with and the wash blends toward."""
    x, y, w, h = box
    x, y, w, h = int(round(x)), int(round(y)), int(round(w)), int(round(h))
    frame = np.full((720, 1280, 3), CARD_BG, np.uint8)
    tl = cv2.resize((rgb01[:, :, ::-1] * 255.0).astype(np.uint8), (w, h),
                    interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)[:, :, None]
    if wash > 0:
        wbg = np.full_like(tl, bg)
        tl = cv2.addWeighted(tl, 1.0 - wash, wbg, wash, 0)
    jx, jy = jitter
    tile = np.full((h, w, 3), bg, np.uint8)
    tile = (tl.astype(np.float32) * m + tile.astype(np.float32) * (1 - m)).astype(np.uint8)
    frame[y + jy:y + jy + h, x + jx:x + jx + w] = tile
    return frame


def _identify(frame, box, group, disc):
    """The exact per-category live path from _read_card."""
    res = cam.identify_crop_search(frame, box, group, search=1, topk=8)
    if disc == "char":
        res = I._char_achromatic_rerank(frame, box, res)
    elif disc == "tire":
        res = I._tire_disambiguate(frame, box, res)
        res = I._tire_button_rescue(frame, box, res)
    return res


def _pass(kind, group, disc, wash):
    """One audit pass over a category. Returns (rank1, base_rank1, fails, thin,
    broke). `broke` = the discriminator flipped a correct whole-box read to a
    wrong one (must stay empty)."""
    st = cam._ensure_loaded()
    g = st["groups"][group]
    names = st["display_names"]
    box = _slot_box(kind)
    bg = SLOT_BG.get(kind, CARD_BG)
    rng = np.random.default_rng(0)
    rank1 = base_rank1 = 0
    fails, thin, broke = [], [], []
    for i, rid in enumerate(g["ids"]):
        jitter = (int(rng.integers(-1, 2)), int(rng.integers(-1, 2)))
        frame = _composite(g["rgb"][i], g["mask"][i], box, jitter, wash, bg)
        base = cam.identify_crop_search(frame, box, group, search=1, topk=8)
        base_id = base.get("id")
        base_top = base.get("topk") or base.get("top3") or []
        base_rank1 += (base_id == rid)
        final = _identify(frame, box, group, disc)
        got = final.get("id")
        if got == rid:
            rank1 += 1
            if base_top and base_top[0][0] == rid:
                runner = next((r for r, _ in base_top if r != rid), None)
                if runner is not None:
                    margin = float(base_top[0][1]) - next(v for r, v in base_top if r == runner)
                    if margin < THIN:
                        thin.append((rid, runner, round(margin, 4)))
        else:
            fails.append((rid, got, base_id))
            if base_id == rid:
                broke.append((rid, got))
    return rank1, base_rank1, fails, thin, broke, names, len(g["ids"])


def run():
    print("IDENTITY SELF-AUDIT — characters / bodies / tires / gliders")
    print(f"(each reference composited into its calibrated {LAPS} slot, 1px "
          f"jitter; CLEAN = pure cross-collision, WASHED wash={WASH:.2f})")
    print("realistic per-category card backgrounds (production crop-mean regime): "
          + ", ".join(f"{k}={SLOT_BG[k][0]}" for k in ("character", "kart", "wheel", "glider")))
    bmap = _base_map()
    # bodies/gliders are subset-filtered in production; characters/tires are not
    variant_filtered = {"bodies", "gliders"}

    def xbase(group, a, b):
        """True if a and b are DIFFERENT base parts (a real production risk).
        For non-subset groups every pair is 'cross-base' (always counts)."""
        if group not in variant_filtered:
            return True
        return bmap.get(a, a) != bmap.get(b, b)

    summary = []
    for kind, group, disc in CATS:
        c_r1, c_base, c_fails, c_thin, c_broke, names, total = _pass(kind, group, disc, 0.0)
        w_r1, w_base, w_fails, w_thin, w_broke, _, _ = _pass(kind, group, disc, WASH)
        # split into cross-base (dangerous) vs same-base colour-variant (benign)
        cx_fails = [f for f in c_fails if xbase(group, f[0], f[1])]
        cx_thin = [t for t in c_thin if xbase(group, t[0], t[1])]
        summary.append((kind, group, total, c_r1, w_r1, len(cx_fails)))
        print("\n" + "=" * 74)
        print(f"{kind.upper()}  (group={group}, {total} templates)")
        print(f"  CLEAN  : whole-box {c_base}/{total} -> +discriminator {c_r1}/{total}")
        print(f"  WASHED : whole-box {w_base}/{total} -> +discriminator {w_r1}/{total}")
        if group in variant_filtered:
            print(f"  (production restricts the pool to ONE colour variant per base "
                  f"part; same-base collisions are benign and dropped below — "
                  f"only CROSS-BASE collisions are real risks)")
        broke = c_broke or w_broke
        if broke:
            print(f"  !! discriminator BROKE a correct whole-box read: {broke}")

        def show_fails(tag, fails):
            fails = [f for f in fails if xbase(group, f[0], f[1])]
            print(f"  {tag} not-#1 CROSS-BASE ({len(fails)}):")
            for rid, got, base_id in fails:
                tb = "  (tie-break flip)" if got != base_id else ""
                print(f"     {names.get(rid, rid):32} -> {names.get(got, got):32}{tb}")

        def show_thin(tag, th):
            th = [t for t in th if xbase(group, t[0], t[1])]
            print(f"  {tag} thin wins CROSS-BASE (< {THIN}, {len(th)} pairs):")
            for rid, runner, m in sorted(th, key=lambda t: t[2]):
                print(f"     {names.get(rid, rid):32} beats {names.get(runner, runner):32} by {m}")

        show_fails("CLEAN", c_fails)
        show_thin("CLEAN", c_thin)
        w_cx_fails = [f for f in w_fails if xbase(group, f[0], f[1])]
        w_cx_thin = [t for t in w_thin if xbase(group, t[0], t[1])]
        if w_cx_fails:
            show_fails("WASHED", w_fails)
        if w_cx_thin:
            show_thin("WASHED", w_thin)

    print("\n" + "=" * 74)
    print("SUMMARY  rank-1 (clean / washed) + genuine cross-base misranks:")
    for kind, group, total, c_r1, w_r1, cxn in summary:
        print(f"  {kind:10} {group:12} {c_r1:3}/{total} clean  {w_r1:3}/{total} washed"
              f"   cross-base misranks(CLEAN)={cxn}")
    return summary


if __name__ == "__main__":
    run()
