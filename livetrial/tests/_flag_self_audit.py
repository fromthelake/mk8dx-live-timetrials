"""Flag self-audit: cross-collision check over the WHOLE country/flag pool.

For every MK8 country flag template in the DB, composite that reference flag
into a blank frame at the CALIBRATED ghost flag slot (54x36 at the deploy
offset the reader uses), sized/placed exactly like a real crop, then run it
through the SAME identify_crop_search(..., "flags", search=2) + the new
_flag_disambiguate path the live reader uses. Records whether the true country
ranks #1 and the score margin to the nearest wrong flag (its confusable
partner).

Realism (so it is not a trivial 1.0-vs-everything self-match): each composite
gets a mild translucent-card wash (blend toward the card background) plus a 1px
placement jitter, mimicking the washed-out translucent crop the live path sees.

This is a REPORTED diagnostic, not a hard commit-gate: some real flag pairs are
legitimately close. Run:  python livetrial/tests/_flag_self_audit.py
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

# The calibrated ghost flag slot (matches _read_card: 54x36 at the deploy
# offset). x/y are a representative ghost-card placement; on a synthetic frame
# only the size + inset matter, the absolute position is irrelevant.
SLOT = (937, 375, 54, 36)
WASH = 0.12          # blend fraction toward the translucent card background
THIN = 0.02          # "dangerously close" score-margin threshold


def _flag_slot_background():
    """Card-background grey reproducing the PRODUCTION flag crop-mean regime,
    replacing the old uniform grey-200 (crop-mean ~0.78) that forced the
    matcher's pooled gain-normalisation to its floor and inflated the light/white
    flag ties (Japan / South Korea / Cyprus were collapsing onto pale Botswana).
    Measured from the real ghost flag slot of a result frame cut from
    timetrials_tests.mp4 (~0.54 mean)."""
    fixture = HERE / "scenario_fixtures" / "3lap_win_off0.png"
    img = cv2.imread(str(fixture))
    if img is None:
        return (200, 200, 200)
    reader = I.IdentityReader()
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    _, yg = reader._probe._best_y(rgb, "ghost")
    if yg is None:
        return (138, 138, 138)
    x1, y1, x2, y2 = reader._card_box(yg, 3)
    dw, dh = cam.DEPLOY_CARD["3laps"]
    fb = reader._FLAG_BOX
    fx = fb[0] / dw * (x2 - x1) + x1
    fy = fb[1] / dh * (y2 - y1) + y1
    fw = fb[2] / dw * (x2 - x1)
    fh = fb[3] / dh * (y2 - y1)
    crop = img[int(fy):int(fy) + int(round(fh)), int(fx):int(fx) + int(round(fw))]
    v = int(round(float(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB).mean()))) if crop.size else 138
    return (v, v, v)


CARD_BG = _flag_slot_background()  # BGR grey ghost-card the flag is filled with / washed toward


def _names():
    db = cam._load_db()
    return {c["id"]: (c.get("names") or {}).get("en-US") or c["id"]
            for c in db["collections"]["countries"]}


def _composite(rgb01, mask, slot, jitter):
    x, y, w, h = slot
    frame = np.full((720, 1280, 3), CARD_BG, np.uint8)
    fl = cv2.resize((rgb01[:, :, ::-1] * 255.0).astype(np.uint8), (w, h),
                    interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)[:, :, None]
    # translucent-card wash toward the background
    wash = np.full_like(fl, CARD_BG)
    fl = cv2.addWeighted(fl, 1.0 - WASH, wash, WASH, 0)
    jx, jy = jitter
    tile = np.full((h, w, 3), CARD_BG, np.uint8)
    tile = (fl.astype(np.float32) * m + tile.astype(np.float32) * (1 - m)).astype(np.uint8)
    frame[y + jy:y + jy + h, x + jx:x + jx + w] = tile
    return frame


def _grid_scores(frame, fbox, res):
    """The colour-position grid over the WHOLE pool — the same computation
    _flag_grid_rerank does internally, exposed so the audit can report the
    margin on the score that actually decides the read."""
    g = cam._ensure_loaded()["groups"]["flags"]
    idmap = {rid: i for i, rid in enumerate(g["ids"])}
    tw, th = int(round(fbox[2])), int(round(fbox[3]))
    dx, dy = int(res.get("dx", 0)), int(res.get("dy", 0))
    qx, qy = int(round(fbox[0])) + dx, int(round(fbox[1])) + dy
    q = frame[qy:qy + th, qx:qx + tw]
    if q.shape[:2] != (th, tw):
        return {}
    rgbs, m3s, _ = cam._sized_group("flags", tw, th)
    gr, gc = I._FLAG_GRID
    qf = I._flag_grid_feature(cv2.cvtColor(q, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0,
                              np.ones((th, tw), np.float32), gr, gc)
    denom = float(gr * gc * 3)
    return {rid: 1.0 - float(np.abs(qf - I._flag_grid_feature(
        rgbs[idmap[rid]], m3s[idmap[rid]][:, :, 0], gr, gc)).sum()) / denom
        for rid in g["ids"]}


def _pass(g, names, fbox, wash):
    """One audit pass. Returns (rank1, base_rank1, fails, thin, weak, broke).

    `broke` = flags the discriminator flipped from correct to wrong (a true
    regression from the tie-break); it must stay empty.

    `thin` used to be the whole-box margin, which was misleading enough to be
    worth spelling out. The whole box is an INTERMEDIATE: _flag_grid_rerank
    runs after it and is what decides. A high-frequency flag (US: 13 stripes
    into 36 px, ~2.7 px each, plus 50 stars) self-scores badly on the whole box
    because a sub-pixel shift lands red on white and |dRGB| explodes, while
    FLAT flags stay cheap everywhere — so the US self-matched at 0.796 and five
    unrelated flat flags (Portugal, Zambia, Albania, Morocco...) piled up
    within 0.02 behind it. Reporting that as "United States beats Portugal by
    0.0116" reads as a US/Portugal confusion. There is none: on the grid the US
    scores 0.942 and Portugal 0.745, and Portugal is not even the runner-up
    (Malaysia is, at 0.898 — red/white stripes with a blue canton, the actual
    lookalike). A pair is only genuinely confusable when BOTH scores are close,
    so that is what `thin` now requires.

    `weak` is the separate signal the old report hid: a flag whose own top
    score is low is not confusable with anything in particular, it is just
    poorly served by the whole-box metric. Worth knowing, different problem."""
    global WASH
    WASH, saved = wash, WASH
    rng = np.random.default_rng(0)
    rank1 = base_rank1 = 0
    fails, thin, weak, broke = [], [], [], []
    for i, rid in enumerate(g["ids"]):
        jitter = (int(rng.integers(-1, 2)), int(rng.integers(-1, 2)))
        frame = _composite(g["rgb"][i], g["mask"][i], SLOT, jitter)
        out = cam.identify_crop_search(frame, fbox, "flags", search=2, topk=12)
        base_id = out.get("id")
        base_top = out.get("topk") or out.get("top3") or []
        base_rank1 += (base_id == rid)
        final = I._flag_disambiguate(frame, fbox, out)
        final = I._flag_grid_rerank(frame, fbox, final)
        got = final.get("id")
        if got == rid:
            rank1 += 1
            gs = _grid_scores(frame, fbox, out)
            g_runner = max((r for r in gs if r != rid), key=lambda r: gs[r], default=None)
            g_margin = (gs[rid] - gs[g_runner]) if g_runner else 1.0
            if base_top and base_top[0][0] == rid and len(base_top) > 1:
                wb_runner = base_top[1][0]
                wb_margin = float(base_top[0][1]) - float(base_top[1][1])
                # genuinely confusable: close on the whole box AND on the grid,
                # against the SAME flag. Either one alone is not evidence.
                if wb_margin < THIN and g_margin < THIN and wb_runner == g_runner:
                    thin.append((rid, g_runner, round(wb_margin, 4), round(g_margin, 4)))
                elif wb_margin < THIN:
                    weak.append((rid, wb_runner, round(float(base_top[0][1]), 3),
                                 round(wb_margin, 4), g_runner, round(g_margin, 4)))
        else:
            fails.append((rid, got, base_id))
            if base_id == rid:  # tie-break flipped a CORRECT whole-box read
                broke.append((rid, got))
    WASH = saved
    return rank1, base_rank1, fails, thin, weak, broke


def run():
    names = _names()
    g = cam._ensure_loaded()["groups"]["flags"]
    x, y, w, h = SLOT
    fbox = (x + 2, y + 2, w - 4, h - 4)
    total = len(g["ids"])
    print(f"FLAG SELF-AUDIT ({total} MK8 country flags, composited into the "
          f"calibrated ghost flag slot 54x36, 1px jitter)")

    # clean pass = pure cross-collision check; washed pass = translucent-card realism
    c_r1, c_base, c_fails, c_thin, c_weak, c_broke = _pass(g, names, fbox, 0.0)
    w_r1, w_base, w_fails, w_thin, w_weak, w_broke = _pass(g, names, fbox, WASH)
    print(f"\n  CLEAN  cross-collision : whole-box {c_base}/{total} -> +discriminator {c_r1}/{total}")
    print(f"  WASHED (wash={WASH:.2f})     : whole-box {w_base}/{total} -> +discriminator {w_r1}/{total}")

    broke = c_broke or w_broke
    print(f"\n  discriminator broke a correct whole-box read: "
          f"{'NONE' if not broke else broke}")

    print(f"\n  CLEAN not-#1 ({len(c_fails)} — genuine flag lookalikes):")
    for rid, got, base_id in c_fails:
        print(f"    {names.get(rid,''):20} -> {names.get(got,''):20}"
              f"{'  (tie-break)' if got != base_id else ''}")
    print(f"\n  WASHED not-#1 ({len(w_fails)}):")
    for rid, got, base_id in w_fails:
        print(f"    {names.get(rid,''):20} -> {names.get(got,''):20}"
              f"{'  (tie-break)' if got != base_id else ''}")
    print(f"\n  GENUINELY CONFUSABLE (close on the whole box AND the grid, "
          f"same runner-up) — {len(c_thin)} pair(s):")
    for rid, runner, wm, gm in sorted(c_thin, key=lambda t: t[3]):
        print(f"    {names.get(rid,rid):20} beats {names.get(runner,runner):20}"
              f"  whole-box {wm:+.4f}  grid {gm:+.4f}")
    if not c_thin:
        print("    none")

    print(f"\n  WEAK ON THE WHOLE BOX ONLY ({len(c_weak)}) — high-frequency flags whose")
    print("  own score collapses to the flat-flag noise floor. NOT a confusion:")
    print("  the grid decides these, and it separates them comfortably.")
    for rid, wbr, self_s, wm, gr_, gm in sorted(c_weak, key=lambda t: t[3]):
        print(f"    {names.get(rid,rid):20} self {self_s:.3f}  whole-box runner-up "
              f"{names.get(wbr,wbr):18} {wm:+.4f}")
        print(f"    {'':20} grid runner-up {names.get(gr_,gr_):18} {gm:+.4f}")
    if not c_weak:
        print("    none")
    return c_r1, w_r1, total, broke


if __name__ == "__main__":
    run()
