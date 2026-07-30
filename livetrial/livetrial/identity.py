"""Loadout identity reading: character / body / tire / glider / flag per owner.

Built on the existing Python matcher (`scripts/clean_assets_matcher.py`,
imported read-only; references derive ONLY from the MK8DX Clean Assets
database — MK8_CLEAN_ASSETS_ROOT is pointed at the repo copy), extended with
the APK's parity-winning rules that apply to clean frames:

- owner-by-fill: the yellow card is the player wherever it sits; the ghost
  card is found at the grid-anchor delta above or below it (edge-NCC decides)
- character-conditioned variant resolution (color follows the character)
- saturation restore for dimmed ghost avatars (sat x min(2, 90/meanSat) when
  meanSat < 80) before matching
- name-strip is authoritative for the player character (the yellow card shows
  the character NAME; fuzzy >= 0.78 accepts the override)
- phantom-ghost rule: no ghost card evidence -> no ghost identity
"""

from __future__ import annotations

import difflib
import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"

os.environ.setdefault("MK8_CLEAN_ASSETS_ROOT", str(REPO_ROOT / "MK8DX Clean Assets"))

from . import golden as gold  # noqa: E402
from . import identity_matcher as cam  # noqa: E402

KINDS = ("character", "kart", "wheel", "glider", "flag")
_GRID = json.loads((CONFIG_DIR / "new_relative_grid_combined.json").read_text(encoding="utf-8"))


def _char_achromatic_rerank(work, box, res, *, margin=0.10):
    """Recover a bright chromatic character (King Boo) that a colourless one
    (Metal Mario) beats only because of POOLED gain normalisation.

    identify_crop normalises the query to the mean brightness of the whole
    candidate pool, then compares against every template with that one gain.
    Metal Mario is mid-grey, King Boo near-white; the pooled gain under-brightens
    a King Boo crop so it matches its own bright template poorly (measured: King
    Boo 0.74 in-pool vs 0.885 with its own gain, dropping to rank 6 while Metal
    Mario wins by 0.06). Gate: only when the whole-box winner is ACHROMATIC
    (sat<=0.06) — a natural extension of the existing achromatic guard — so
    chromatic winners (all the Yoshi variants) are never touched. Re-score the
    near-top candidates each with its OWN per-template gain and take the best."""
    st = cam._ensure_loaded()
    g = st["groups"]["characters"]
    idmap = {rid: i for i, rid in enumerate(g["ids"])}
    wi = idmap.get(res.get("id"))
    if wi is None or float(g["sat"][wi]) > 0.06:
        return res
    top = res.get("topk") or res.get("top3") or []
    if len(top) < 2:
        return res
    s0 = float(top[0][1])
    cand = [rid for rid, v in top if s0 - float(v) <= margin and rid in idmap]
    if len(cand) < 2:
        return res
    x, y, w, h = box
    tw, th = int(round(w)), int(round(h))
    dx, dy = int(res.get("dx", 0)), int(res.get("dy", 0))
    qx, qy = int(round(x)) + dx, int(round(y)) + dy
    q0 = work[qy:qy + th, qx:qx + tw]
    if q0.shape[:2] != (th, tw):
        return res
    rgbs, m3s, msums = cam._sized_group("characters", tw, th)
    q0 = cv2.cvtColor(q0, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    qm = float(q0.mean())
    scored = []
    for rid in cand:
        i = idmap[rid]
        rm = float((rgbs[i] * m3s[i]).sum() / (m3s[i].sum() + 1e-6))
        gain = float(np.clip(rm / qm, 0.6, 1.8)) if qm > 1e-4 else 1.0
        q = np.clip(q0 * gain, 0.0, 1.0)
        d = np.abs(rgbs[i] - q).sum(2) * m3s[i][:, :, 0]
        scored.append((1.0 - float(d.sum()) / (float(msums[i]) / 3.0 + 1e-6), rid))
    scored.sort(reverse=True)
    winner = scored[0][1]
    if winner == res.get("id"):
        return res
    out = cam.identify_crop_search(work, box, "characters", subset_ids=[winner], search=1)
    out["char_gain_rerank"] = True
    return out


def _tire_disambiguate(work, box, res, *, margin=0.03, diag_pct=60, min_diag=8):
    """Break razor-thin tire lookalike ties on the discriminative HUB.

    The masked-RGB score is dominated by the dark tire body that Monster / Slim /
    Ancient / Triforce all share, so the small but decisive hub (Monster dark-
    hollow, Slim red star, Ancient bronze, Triforce gold) is a tiny pixel
    fraction and the top-2 land within ~0.005 — flipping per scenario. When the
    top tire candidates tie (top1-topN <= margin), re-score just those on their
    DISAGREEMENT pixels (where the candidate templates differ most, the same
    diagnostic-mask idea the character families use) and let the hub decide.
    Measured on the 12 scenarios: fixes Monster and Triforce misreads, touches no
    other wheel (fires only on a genuine near-tie). Scoped to the wheel field;
    identity_matcher's core is untouched."""
    top = res.get("topk") or res.get("top3") or []
    if len(top) < 2:
        return res
    s0 = float(top[0][1])
    tie = [rid for rid, v in top if s0 - float(v) <= margin]
    if len(tie) < 2:
        return res
    st = cam._ensure_loaded()
    g = st["groups"]["tires"]
    idmap = {rid: i for i, rid in enumerate(g["ids"])}
    ci = [idmap[r] for r in tie if r in idmap]
    if len(ci) < 2:
        return res
    x, y, w, h = box
    tw, th = int(round(w)), int(round(h))
    dx, dy = int(res.get("dx", 0)), int(res.get("dy", 0))
    qx, qy = int(round(x)) + dx, int(round(y)) + dy
    q = work[qy:qy + th, qx:qx + tw]
    if q.shape[:2] != (th, tw):
        return res
    rgbs, m3s, _ = cam._sized_group("tires", tw, th)
    q = cv2.cvtColor(q, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tm = rgbs[ci]                 # k,H,W,3
    mk = m3s[ci][:, :, :, 0]      # k,H,W
    shared = mk.mean(0) >= 0.8
    var = tm.std(0).sum(2)        # per-pixel candidate disagreement
    if shared.sum() >= min_diag:
        thr = np.percentile(var[shared], diag_pct)
        diag = shared & (var > thr)
        if diag.sum() < min_diag:
            diag = shared
    else:
        diag = shared
    dm = diag.astype(np.float32)
    dsum = float(dm.sum()) * 3.0
    if dsum < 1e-3:
        return res
    scored = sorted(((1.0 - float((np.abs(tm[k] - q).sum(2) * dm).sum()) / (dsum + 1e-6), tie[k])
                     for k in range(len(ci))), reverse=True)
    winner = scored[0][1]
    if winner == res.get("id"):
        return res
    # re-run identify_crop restricted to the hub-winner so the returned score /
    # variant logic stays consistent with the normal path
    out = cam.identify_crop_search(work, box, "tires", subset_ids=[winner], search=1)
    out["tire_hub_tiebreak"] = True
    return out


def _tire_button_rescue(work, box, res, *, bright_min=0.42, warm_min=0.17, flip=0.02):
    """Recover the Button tyre (Knopen: a bright TAN wooden disc with a red X
    thread) that the pooled masked-RGB matcher buries at ~rank 11 behind the dark
    tyres it shares a slot silhouette with (Slim/Monster/Ancient/Triforce).

    Button's icon mask is small and bright; identify_crop normalises the query to
    the WHOLE-pool mean brightness, which under-brightens Button's warm tan disc
    and lets the darker, larger-masked tyres win on |dRGB| ROBUSTLY at every
    offset — so Button never reaches the near-tie window _tire_disambiguate
    re-scores (self-audit: Klassiek 0.876 vs Knopen 0.836, Button rank 11).

    _tire_disambiguate cannot help (Button is not in its tie set), so this mirrors
    _flag_grid_rerank's full-pool recovery instead of a near-tie re-score. Two
    decisive gates keep it razor-narrow:
      1. the QUERY crop must carry Button's bright+warm signature over Button's
         own mask region (mean brightness >= bright_min AND R-B >= warm_min) — a
         signature EVERY dark confusable fails (their brightness sits 0.24-0.38 vs
         Button's 0.44-0.46); only the genuinely bright Sponge/Cushion also pass;
      2. re-score the FULL tyre pool with each template's OWN gain (the King-Boo
         recovery mechanism, _char_achromatic_rerank) and flip to Button ONLY when
         Button is the own-gain #1 by >= flip over the whole-box winner.
    Own-gain never ranks Button #1 for any non-Button query (incl. Sponge/Cushion,
    which own-gain-win themselves), so gate 2 makes a wrong flip-to-Button
    impossible. Measured on the realistic self-audit (22 tyres x 9 jitters x 2
    washes): recovers Button at production alignment, ZERO correct reads flipped.
    Scoped to the wheel field; identity_matcher's core is untouched."""
    if res.get("id") == "tire.button":
        return res
    st = cam._ensure_loaded()
    g = st["groups"]["tires"]
    idmap = {rid: i for i, rid in enumerate(g["ids"])}
    bi = idmap.get("tire.button")
    if bi is None:
        return res
    x, y, w, h = box
    tw, th = int(round(w)), int(round(h))
    dx, dy = int(res.get("dx", 0)), int(res.get("dy", 0))
    qx, qy = int(round(x)) + dx, int(round(y)) + dy
    q = work[qy:qy + th, qx:qx + tw]
    if q.shape[:2] != (th, tw):
        return res
    rgbs, m3s, msums = cam._sized_group("tires", tw, th)
    q = cv2.cvtColor(q, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    # gate 1: Button's bright+warm signature over Button's own mask region
    bmask = m3s[bi][:, :, 0]
    bsum = float(bmask.sum())
    if bsum < 1.0:
        return res
    r = float((q[:, :, 0] * bmask).sum() / bsum)
    gg = float((q[:, :, 1] * bmask).sum() / bsum)
    b = float((q[:, :, 2] * bmask).sum() / bsum)
    if (r + gg + b) / 3.0 < bright_min or (r - b) < warm_min:
        return res
    # gate 2: own-gain full-pool re-score; flip only when Button is #1 decisively
    qm = float(q.mean())
    if qm <= 1e-4:
        return res

    def _owngain(i):
        rm = float((rgbs[i] * m3s[i]).sum() / (msums[i] + 1e-6))
        gain = float(np.clip(rm / qm, 0.6, 1.8))
        qg = np.clip(q * gain, 0.0, 1.0)
        d = float((np.abs(rgbs[i] - qg).sum(2) * m3s[i][:, :, 0]).sum())
        return 1.0 - d / (msums[i] / 3.0 + 1e-6)

    scored = sorted(((_owngain(i), rid) for i, rid in enumerate(g["ids"])), reverse=True)
    if scored[0][1] != "tire.button":
        return res
    base_i = idmap.get(res.get("id"))
    if base_i is not None and scored[0][0] - _owngain(base_i) < flip:
        return res
    out = cam.identify_crop_search(work, box, "tires", subset_ids=["tire.button"], search=1)
    out["tire_button_rescue"] = True
    return out


_FLAG_GRID = (4, 6)  # rows x cols of the coarse colour-position grid

# Player name strip -> character. See _name_strip_override for why a margin is
# required, and _read_card for why the icon outranks it.
NAME_FUZZY_MIN = 0.78     # text gate: how close the OCR must be to a real name
NAME_FUZZY_MARGIN = 0.06  # ...and how much it must beat any OTHER character by
# The icon is the primary read (self-audit: 79/79, 0 cross-base misranks; real
# cards score margin 0.066-0.104). The name strip garbles ~70% of the time
# ('3owser', 'Jeach', 'sahelle'), so it may only overrule an icon that is itself
# undecided — well below every margin observed on a real card.
NAME_OVERRIDE_MAX_ICON_MARGIN = 0.04
# Colour variants print the colour in the player's name strip. When the icon and
# text agree on the base character family, a strong strip read is better evidence
# for the variant colour than a near-white/yellow icon margin.
NAME_VARIANT_OVERRIDE_MIN = 0.84


def _name_should_override_icon(cid: str, ratio: float, icon_id: str | None,
                               icon_margin: float) -> bool:
    same_family = cam._family_of(str(cid)) == cam._family_of(str(icon_id))
    return (icon_margin < NAME_OVERRIDE_MAX_ICON_MARGIN
            or (same_family and ratio >= NAME_VARIANT_OVERRIDE_MIN))


# Calibrated result-card geometry (config/card_grid.json, documented in
# config/CARD_GRID.md). It rides on production's per-frame card localisation
# rather than replacing it: the lap-index probe still finds the card every
# frame — which is what absorbs capture jitter and the 30 px new-ghost shift —
# and only the WITHIN-CARD offsets come from the grid, translated by the
# measured constant between the two card conventions.
#
# Benchmarked over 290 icon slots on 58 real cards (tests/_grid_benchmark.py):
# slots with a cross-base margin under 0.03 fell from 73 to 7, the mean margin
# rose 0.0895 -> 0.1263 and the 10th percentile 0.0097 -> 0.0360. Fixed absolute
# origins (no per-frame localisation) were tried too and are NOT used: they
# score worse than production at the tail because any jitter mis-anchors them.
_GRID_CACHE: dict = {}


def _card_grid() -> dict:
    if "g" not in _GRID_CACHE:
        try:
            _GRID_CACHE["g"] = json.loads(
                (CONFIG_DIR / "card_grid.json").read_text(encoding="utf-8"))
        except Exception:
            _GRID_CACHE["g"] = {}
    return _GRID_CACHE["g"]


def _grid_slots(laps: str, slot: str):
    """Within-card slot boxes from the calibrated grid, already translated onto
    the card box identity.py finds. `slot` is 'top' or 'bottom' — the anchor
    differs by ~2 px between them because the grid's bottomDy and production's
    measured card spacing disagree by that much."""
    g = _card_grid()
    mode = "7lap" if laps == "7laps" else "3lap"
    c = (g.get("cards") or {}).get(mode)
    if not c:
        return None
    dx, dy = ((g.get("productionAnchor") or {}).get(mode) or {}).get(slot, (0, 0))
    p = c["icons"]["parts"]
    out = {"character": (c["icons"]["character"]["x"] + dx, c["icons"]["character"]["y"] + dy,
                         c["icons"]["character"]["w"], c["icons"]["character"]["h"]),
           "flag": (c["icons"]["flag"]["x"] + dx, c["icons"]["flag"]["y"] + dy,
                    c["icons"]["flag"]["w"], c["icons"]["flag"]["h"])}
    for i, nm in enumerate(("kart", "wheel", "glider")):
        out[nm] = (p["x"] + dx, p["y0"] + i * p["pitch"] + dy, p["w"], p["h"])
    return out


# Set MK8_CARD_GRID=0 to fall back to the database detection offsets.
USE_CARD_GRID = os.environ.get("MK8_CARD_GRID", "1") not in ("0", "false", "False")

# Console language, most-preferred first. The card prints names in the SWITCH's
# language, and the DB carries 14 locales — so with no hint the vocabulary is
# 668 strings of which 232 sit within the fuzzy gate of a name belonging to a
# DIFFERENT character (`aldeana`/`aldeano`, `bewohner`/`bewohnerin`, the whole
# Birdo colour set). Naming the console language collapses that pool to the ~90
# strings that can actually be on screen.
#
# It is a PREFERENCE, not a filter: an unset or wrong value must not break
# reading, so a confident hit in the preferred locales wins and anything else
# falls back to the full pool. Note this belongs HERE and not at the OCR call —
# measured, adding 'nl' to easyocr alongside 'en' made character-name reads
# WORSE (21/27 -> 18/27), because a second language model competes on the same
# glyphs. Language helps the lookup, not the pixels.
PREFERRED_LOCALES: list[str] = [s.strip() for s in
                                os.environ.get("MK8_LOCALES", "").split(",") if s.strip()]


def set_locales(locales) -> None:
    """Set the console language order (e.g. ['nl-NL', 'en-US'])."""
    global PREFERRED_LOCALES
    PREFERRED_LOCALES = [str(s) for s in (locales or []) if s]


def _flag_grid_feature(rgb01, mask, gr, gc):
    """Coarse per-cell masked mean colour (gr x gc cells, 3ch) — captures WHERE
    the colours sit, which the whole-box mean-RGB drops."""
    H, W = rgb01.shape[:2]
    ys = np.linspace(0, H, gr + 1).astype(int)
    xs = np.linspace(0, W, gc + 1).astype(int)
    feat = np.zeros((gr * gc, 3), np.float32)
    k = 0
    for i in range(gr):
        for j in range(gc):
            sub = rgb01[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            m = mask[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            w = float(m.sum())
            if w > 1e-3:
                feat[k] = (sub * m[:, :, None]).reshape(-1, 3).sum(0) / w
            elif sub.size:
                feat[k] = sub.reshape(-1, 3).mean(0)
            k += 1
    return feat


def _flag_disambiguate(work, box, res, *, margin=0.06, flip=0.04):
    """Break a washed-out flag near-tie on COLOUR-POSITION structure.

    On the small (54x36), translucent flag crop the whole-box masked-RGB score
    ties every red-ish flag: the Union Jack (blue field + white/red crosses)
    scored 0.721 behind Morocco (0.737, a red field + green star) — GB not even
    top-3, because a flat mean-RGB throws away WHERE the colours sit. When the
    top flags tie (top1-topN <= margin), re-score just those candidates on a
    coarse gr x gc grid of masked mean colours (the same colour-position idea
    the flags differ by) and flip to the grid winner ONLY when it beats the
    whole-box winner's grid score by >= flip. That decisiveness gate keeps
    genuinely-close reads on their whole-box answer (a Netherlands crop with a
    thin card-yellow strip bleeding in still reads NL, never India). Scoped to
    the flag field; identity_matcher's core is untouched."""
    top = res.get("topk") or res.get("top3") or []
    if len(top) < 2:
        return res
    s0 = float(top[0][1])
    tie = [rid for rid, v in top if s0 - float(v) <= margin]
    if len(tie) < 2:
        return res
    st = cam._ensure_loaded()
    g = st["groups"]["flags"]
    idmap = {rid: i for i, rid in enumerate(g["ids"])}
    if any(r not in idmap for r in tie):
        tie = [r for r in tie if r in idmap]
    if len(tie) < 2:
        return res
    x, y, w, h = box
    tw, th = int(round(w)), int(round(h))
    dx, dy = int(res.get("dx", 0)), int(res.get("dy", 0))
    qx, qy = int(round(x)) + dx, int(round(y)) + dy
    q = work[qy:qy + th, qx:qx + tw]
    if q.shape[:2] != (th, tw):
        return res
    rgbs, m3s, _ = cam._sized_group("flags", tw, th)
    gr, gc = _FLAG_GRID
    qf = _flag_grid_feature(cv2.cvtColor(q, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0,
                            np.ones((th, tw), np.float32), gr, gc)
    denom = float(gr * gc * 3)
    gscore = {}
    for rid in tie:
        i = idmap[rid]
        tf = _flag_grid_feature(rgbs[i], m3s[i][:, :, 0], gr, gc)
        gscore[rid] = 1.0 - float(np.abs(qf - tf).sum()) / denom
    winner = max(tie, key=lambda r: gscore[r])
    base = res.get("id")
    if winner == base or gscore[winner] - gscore.get(base, 0.0) < flip:
        return res
    out = cam.identify_crop_search(work, box, "flags", subset_ids=[winner], search=1)
    out["flag_grid_tiebreak"] = True
    return out


def _flag_grid_rerank(work, box, res, *, flip=0.03):
    """Recover ANY flag the whole-box masked-RGB drops out of the candidate set
    entirely (not just a near-tie) — pale flags, and structured ones.

    A near-white flag has a high crop mean; identify_crop's pooled gain-
    normalisation floors the gain and washes the white toward mid-grey, so the
    masked-RGB no longer separates it and the true country falls out of the
    top-12 (measured on the realistic self-audit: Japan / South Korea / Cyprus
    -> Mauritania / Botswana, self not even ranked; Israel -> El Salvador).
    _flag_disambiguate cannot help — it only re-scores the near-tie, and the true
    flag is often not IN that tie. Measured on a real Union Jack card
    (`timetrials_tests.mp4`, ghost "Nin*Chris"): Morocco won the whole box at
    0.737 with `country.gb` ranked **40th at 0.658** — 0.079 adrift, outside the
    0.06 tie window, so the tiebreak never saw it. This is structural, not a
    wash artefact: on a 50x32 crop the Union Jack's diagonals and cross are
    high-frequency, so a sub-pixel misalignment makes red land on white and the
    per-pixel |dRGB| explodes, while a FLAT flag (Morocco, plain red field)
    stays cheap everywhere. Flat flags therefore win structured ones on
    whole-box scoring.

    The coarse colour-POSITION grid does not care about sub-pixel alignment and
    nails both cases (Union Jack: `gb` 0.890 vs Morocco 0.759 — a 0.131 margin;
    Japan grid 0.933, self #1 by >=0.045 over the WHOLE pool). It is reliable
    across the pool (self #1 for every flag), so it now runs on EVERY flag read
    rather than only pale ones — the decisiveness gate (>= flip) is what keeps
    already-correct reads untouched: on the same frame the player's Netherlands
    flag has the grid agreeing with the whole box (0.934, top-1), so nothing
    flips. Scoped to the flag field; identity_matcher's core is untouched."""
    st = cam._ensure_loaded()
    g = st["groups"]["flags"]
    idmap = {rid: i for i, rid in enumerate(g["ids"])}
    x, y, w, h = box
    tw, th = int(round(w)), int(round(h))
    dx, dy = int(res.get("dx", 0)), int(res.get("dy", 0))
    qx, qy = int(round(x)) + dx, int(round(y)) + dy
    q = work[qy:qy + th, qx:qx + tw]
    if q.shape[:2] != (th, tw):
        return res
    rgbs, m3s, _ = cam._sized_group("flags", tw, th)
    gr, gc = _FLAG_GRID
    qf = _flag_grid_feature(cv2.cvtColor(q, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0,
                            np.ones((th, tw), np.float32), gr, gc)
    denom = float(gr * gc * 3)
    gscore = {}
    for rid in g["ids"]:
        i = idmap[rid]
        tf = _flag_grid_feature(rgbs[i], m3s[i][:, :, 0], gr, gc)
        gscore[rid] = 1.0 - float(np.abs(qf - tf).sum()) / denom
    winner = max(g["ids"], key=lambda r: gscore[r])
    base = res.get("id")
    if winner == base or gscore[winner] - gscore.get(base, 0.0) < flip:
        return res
    out = cam.identify_crop_search(work, box, "flags", subset_ids=[winner], search=1)
    out["flag_grid_rerank"] = True
    return out


def _anchor_delta(race_key: str) -> float:
    """Vertical distance between the ghost and player card anchors (px)."""
    o = _GRID[race_key]["owners"]
    return float(o["player"]["anchor"]["y"] - o["ghost"]["anchor"]["y"])


def find_player_card(bgr) -> tuple[int, int, int, int] | None:
    """The player card is the saturated yellow rectangle (owner-by-fill)."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (18, 110, 140), (38, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    best = None
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if w < 300 or h < 120:  # the card is a large solid block
            continue
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    if best is None:
        return None
    x, y, w, h, _ = best
    # sanity: the card is ~682x227 at 720p (7-lap ~682x297). A much larger
    # blob means the yellow mask bled into a bright scene (winner animation)
    # — reject the frame; the multi-frame consensus covers it
    if w > 780 or h > 420 or w < 450 or h < 150:
        return None
    return (x, y, x + w, y + h)


def _saturation_restore(crop: np.ndarray) -> np.ndarray:
    """APK v145 fix: ghost dimming crushes saturation -> colorless lookalikes
    win. Restore adaptively before matching."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    mean_sat = float(hsv[:, :, 1].mean())
    if mean_sat < 80 and mean_sat > 1e-3:
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * min(2.0, 90.0 / mean_sat), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return crop


# Diagnostic hook: when the env flag LT_GRID_DEBUG is set, _read_card records the
# exact card box + the five loadout slot boxes it placed, so a tool can project
# the identity grid onto the result screen for visual verification. Empty and
# untouched in normal operation.
_GRID_DEBUG: list = []


class IdentityReader:
    # Fixed capture-card grid (docs/capture_card_grid_templates.md). The card is
    # at a FIXED position; only the physical slot (top/bottom), lap count, and
    # the 30px bottom-text offset vary. The card box is a fixed offset from the
    # player's lap-1 index circle, so identity uses the SAME localisation as the
    # times (the lap-index probe) instead of searching for the yellow card —
    # which leaked into the yellow Baby Park background and misplaced every slot.
    # yp = lap-1 circle top; y1 = yp - HEADER; the 30px offset needs no special
    # case because yp moves with it. x1/x2 and heights are the documented values.
    _CARD_X = (549, 1232)
    # timetrail-box top-left = lap-1 circle top - HEADER. These values are tuned
    # to the probe's matched circle reference (empirically correct); a check vs
    # the hand-labelled COCO ground truth confirmed the card x1/x2, heights and
    # this header already place the nominal card box right. The identity-slot
    # drift that flipped lookalikes (King Boo<->Metal Mario, Monster<->Slim) came
    # NOT from here but from register_card's re-alignment (see _read_card).
    _CARD_HEADER = {3: 78, 7: 59}
    _CARD_HEIGHT = {3: 227, 7: 298}

    # Per-(lap x physical-slot x field) Y calibration (px, added to the nominal
    # deploy slot Y). The capture card renders the top and bottom result cards on
    # slightly different sub-pixel grids, and the 7-lap (Baby Park) card has a
    # taller header, so the DB deploy offsets land a few px off per slot. These
    # optima were measured on the 12 scenario fixtures; baking them (and then
    # trusting the box, see below) lifted player identity 41->45/48 with the
    # times test and reference video unchanged. The physical slot is read from
    # the lap-1 circle y (midpoint 3lap 320, 7lap 258): top above it, bottom
    # below. Flags carry no nudge (they don't shift with lap mode).
    _SLOT_Y_CAL = {
        (3, "top"):    {"character": 0.5, "kart": 0.0, "wheel": 0.0, "glider": 1.0},
        (3, "bottom"): {"character": 2.5, "kart": 2.0, "wheel": 2.0, "glider": 3.0},
        (7, "top"):    {"character": -2.5, "kart": -1.0, "wheel": -1.0, "glider": 0.0},
        (7, "bottom"): {"character": -3.5, "kart": -3.0, "wheel": -3.0, "glider": -2.0},
    }
    _SLOT_MID = {3: 320, 7: 258}

    # Flag box: hand-corrected to 54x36 at offset (388,15) from the timetrail
    # top-left (was 55x38 @ (388,14) in the DB); flags don't shift with lap mode.
    # (Historic note: an earlier Y nudge regressed matching because it was applied
    # ON TOP of the +-2px robust offset-grid + +-3px internal search, so a sub-3px
    # shift only moved that window and flipped near-ties. It works now because the
    # grid is dropped and the internal search cut to +-1px — see _read_card — so
    # the matcher trusts the calibrated box. The residual King Boo/Metal Mario and
    # Monster/Slim/Ancient lookalikes are handled by _char_achromatic_rerank and
    # _tire_disambiguate.)
    _FLAG_BOX = (388.0, 15.0, 54.0, 36.0)

    def __init__(self, easyocr_reader=None):
        self._reader = easyocr_reader
        self._char_names = None
        self._char_disp = {}
        self._staff = None
        self._staff_rec = None
        from .results import _LapIndexProbe
        self._probe = _LapIndexProbe()

    def _card_box(self, yp, lap_count):
        k = 3 if lap_count == 3 else 7
        x1, x2 = self._CARD_X
        y1 = int(round(yp - self._CARD_HEADER[k]))
        return (x1, y1, x2, y1 + self._CARD_HEIGHT[k])

    # -- name strip (player) ------------------------------------------------
    def _character_names(self, locales=None):
        """lower(name) -> character id. `locales` restricts the vocabulary to
        those console languages; None means every locale in the database."""
        if self._char_names is None:
            db = cam._ensure_loaded()["db"] if "db" in cam._ensure_loaded() else None
            db = db or cam._load_db()
            per: dict[str, dict] = {}
            disp: dict[str, str] = {}
            entries = list(db["collections"]["characters"]) + \
                list(db["relationships"]["characterVariants"])
            for c in entries:
                for loc, nm in c["names"].items():
                    per.setdefault(loc, {})[nm.lower()] = c["id"]
                    disp[nm.lower()] = nm
            self._char_names = per
            self._char_disp = disp
        per = self._char_names
        if not locales:
            out = {}
            for d in per.values():
                out.update(d)
            return out
        out = {}
        for loc in locales:
            out.update(per.get(loc, {}))
        return out

    def is_staff_ghost(self, track_id, cc, total_ms, lap_times_ms=None,
                       loadout=None, tol_ms: int = 0) -> bool:
        """Proof, not resemblance: is this ghost the Nintendo staff ghost?

        Names cannot settle it — a player may call themselves anything,
        including one edit from a staff name — so the record must. Three
        independent facts have to agree, and any one of them missing is a NO:

        1. **Total time** equals the database staff time for this course+cc.
           Exact, `tol_ms=0`: measured on a real 200cc Mario Kart Stadium run
           the ghost card OCR'd 81984 ms and the database holds 81984 ms — the
           same millisecond by two unrelated paths (7-segment decode vs the
           record table).
        2. **Lap times** are present and sum to that total. The staff entries
           carry NO lap splits (world records do; staff records do not), so
           there is nothing to compare them against — what the laps prove is
           that the total is a corroborated read rather than one lone number
           that happened to land on a known value.
        3. **Loadout** matches the staff loadout the database stores for this
           entry (200cc MKS: Gold Mario / Gold Kart / Gold Wheels / Gold
           Glider). Only the fields the caller supplies are checked, so this
           can be skipped on the first read and applied once identity is known.
        """
        if not track_id or total_ms is None:
            return False
        if self._staff_rec is None:
            db = cam._load_db()
            it = db["collections"]["nintendoStaffTimes"]
            items = it["items"] if isinstance(it, dict) and "items" in it else it
            self._staff_rec = {(x.get("trackId"), str(x.get("mode"))): x for x in items}
        rec = self._staff_rec.get((track_id, str(cc)))
        if not rec or rec.get("timeMs") is None:
            return False
        if abs(int(total_ms) - int(rec["timeMs"])) > tol_ms:
            return False
        if lap_times_ms is not None:
            laps = [v for v in lap_times_ms if v is not None]
            if len(laps) != len(lap_times_ms) or not laps:
                return False
            if abs(sum(int(v) for v in laps) - int(total_ms)) > tol_ms:
                return False
        if loadout:
            # Compare by BASE part. A vehicle's COLOUR is a function of the
            # character riding it, not an independent choice, so the database
            # storing `body.sport_bike` while the matcher reports
            # `body_variant.sport_bike.001_orange` is agreement, not conflict.
            # Comparing exact ids here would refuse to canonicalise the name of
            # a genuine staff ghost — the same mistake the splits exporter made.
            from .staffsplits import _base
            want = rec.get("loadout") or {}
            for k, v in loadout.items():
                if v and want.get(k) and _base(v) != _base(want[k]):
                    return False
        return True

    def _staff_names(self):
        """The 31 distinct Nintendo staff-ghost names, from the database."""
        if self._staff is None:
            db = cam._load_db()
            it = db["collections"]["nintendoStaffTimes"]
            items = it["items"] if isinstance(it, dict) and "items" in it else it
            self._staff = sorted({x["playerName"] for x in items if x.get("playerName")})
        return self._staff

    def _staff_name_snap(self, raw: str | None) -> str | None:
        """A ghost name is free text — EXCEPT when it is a staff ghost, and then
        it comes from a closed 31-name set the database already holds.

        The star in 'Nin*Joost' has no stable OCR: across real cards it came
        back as a space, `k`, `^` and `'`. Rather than grow a regex per glyph,
        match the whole string against the known set. Measured on every staff
        read we have, the correct name wins by 0.111-0.363 while real human
        profile names ('Volkert', 'Bas', 'BAwSer') top out at 0.353 — far under
        the gate, so a human ghost is never rewritten into a staff one.
        """
        if not raw or len(raw) < 4:
            return None
        V = self._staff_names()
        scored = sorted(((difflib.SequenceMatcher(None, raw.lower(), v.lower()).ratio(), v)
                         for v in V), key=lambda t: -t[0])
        if not scored or scored[0][0] < NAME_FUZZY_MIN:
            return None
        if len(scored) > 1 and scored[0][0] - scored[1][0] < NAME_FUZZY_MARGIN:
            return None
        return scored[0][1]

    def _read_name_strip(self, bgr, card_box) -> str | None:
        """OCR the card's name strip (top row, right of the character icon).
        The player card shows the CHARACTER name; the ghost card shows the other
        player's PROFILE name (e.g. 'Nin*Sophia' for a Nintendo staff ghost).

        The ROI is measured, not estimated. Against the card's own width the
        icon ends at 10%, the name starts at ~10%, the flag begins at 57% and
        the time at 70%. The strip used to be 11%..58%, which was wrong at BOTH
        ends: 11% sliced through the first glyph (so 'Isabelle' OCR'd as
        'sahelle' and every staff ghost's 'Nin*' read as 'Vin*'), and 58% ran
        past the card into the racetrack — the ghost card is translucent, so a
        trackside billboard landed in the crop and 'Nin*Sophia' came back as
        'Vin;~Sophia GOLDENW'. Measured over all 27 end-screen stills, moving to
        9%..50% takes exact player-name reads from 1/27 to 21/27 and trackside
        junk from 1/27 to 0.

        Deliberately NOT thresholded. Binarising was the obvious next step and
        it loses: a mask built from the measured glyph colours (ghost font
        [234,235,230], player font on the yellow card [52,105,102]) scored
        15/27 against raw pixels' 21/27, inventing errors like 'Yashi' and
        'Bawse'. easyocr is a CNN over natural images, so the anti-aliased edges
        a binary image destroys are exactly what it reads. A plain 2x upsample
        is the only preprocessing that pays (fuzzy 0.975 -> 0.978).
        """
        if self._reader is None:
            return None
        x1, y1, x2, y2 = card_box
        cw = x2 - x1
        strip = bgr[y1 + 2:y1 + 46, x1 + int(cw * 0.09):x1 + int(cw * 0.50)]
        if strip.size == 0:
            return None
        strip = cv2.resize(strip, (strip.shape[1] * 2, strip.shape[0] * 2),
                           interpolation=cv2.INTER_CUBIC)
        try:
            res = self._reader.readtext(strip)
        except Exception:
            return None
        if not res:
            return None
        # Keep only the leftmost CONTIGUOUS run of detections. The name is
        # anchored at the left; anything beyond a wide gap is scenery showing
        # through the translucent card, never part of the name. This is the
        # belt to the ROI's braces — it holds even if a long profile name
        # forces the crop wider one day.
        boxes = sorted((min(p[0] for p in b), max(p[0] for p in b), t) for b, t, _ in res)
        keep = [boxes[0]]
        for b in boxes[1:]:
            if b[0] - keep[-1][1] > 0.25 * strip.shape[1]:
                break
            keep.append(b)
        raw = " ".join(b[2] for b in keep).strip()
        # the Nintendo star in ghost names ('Nin*Chris') OCRs as ~ / * / #
        # (same lesson as the camera app's 'Nin*Alice' symbol merge)
        raw = re.sub(r"(?<=\w)\s*[~*#=+]\s*(?=\w)", "★", raw)
        return raw if len(raw) >= 2 else None

    def _name_strip_override(self, raw: str | None) -> tuple[str, float, str] | None:
        """Resolve the player card's name strip to a character.

        The player card shows the CHARACTER name (the ghost card shows the other
        player's profile name), so this is a closed vocabulary — but a large and
        treacherous one: the DB carries every locale, 668 strings, and 232 of
        them sit within the 0.78 gate of a name belonging to a DIFFERENT
        character. Almost all of those are cross-language near-twins where the
        text is nearly identical and the ICON is definitive: `aldeana`/`aldeano`
        (Villager female/male in Spanish), `bewohner`/`bewohnerin` in German,
        and the whole Birdo colour set, where the distinguishing fact is a
        COLOUR the icon reads directly and the text only names.

        So a bare "closest string wins" is not safe here. Require the winner to
        beat the best runner-up that maps to a DIFFERENT character by
        NAME_FUZZY_MARGIN — the same all-or-nothing shape used for the ghost
        row, the golden library and template discrimination. An ambiguous strip
        resolves to nothing rather than to a coin flip.

        Returns (character_id, ratio, display_name) — the display name is the
        matched vocabulary entry in its ORIGINAL casing and language, so a card
        rendered in Dutch reports the Dutch spelling rather than an English one.
        """
        if not raw or len(raw) < 3:
            return None
        q = raw.lower()

        def best_in(names):
            if not names:
                return None
            scored = sorted(((difflib.SequenceMatcher(None, q, k).ratio(), k) for k in names),
                            key=lambda t: -t[0])
            ratio, key = scored[0]
            if ratio < NAME_FUZZY_MIN:
                return None
            cid = names[key]
            rival = next((r for r, k in scored if names[k] != cid), 0.0)
            if ratio - rival < NAME_FUZZY_MARGIN:
                return None      # two different characters equally plausible
            return cid, ratio, self._char_disp.get(key, key)

        # console language first, whole database as the fallback
        return (best_in(self._character_names(PREFERRED_LOCALES))
                or best_in(self._character_names(None)))

    # -- per-owner loadout ---------------------------------------------------
    def _golden(self, bgr, box, group: str, laps: str, owner: str, subset_ids=None):
        """Golden-first: a reference captured from THIS capture card matches
        near-exactly, so when one is confident it settles the slot outright and
        none of the generic compensations (gain, colour rescues, lookalike
        tie-breaks) get a chance to be wrong. Falls through to the normal path
        whenever the library has nothing confident — which is most slots until
        the library has been harvested. Read from the PRISTINE frame: goldens
        record the card as it really looks, ghost dimming included, so the
        saturation-restored `work` would no longer match them."""
        try:
            x, y, w, h = box
            crop = bgr[int(round(y)):int(round(y + h)), int(round(x)):int(round(x + w))]
            if crop.size == 0:
                return None
            return gold.match(crop, group, 7 if laps == "7laps" else 3, owner,
                              subset_ids=subset_ids)
        except Exception:
            return None

    def _read_card(self, bgr, card_box, owner: str, laps: str, *, name_override=True,
                   text_src=None) -> dict:
        x1, y1, x2, y2 = card_box
        # Nominal placement: on the capture card the grid is FIXED (no
        # perspective warp), so the label-calibrated card box + the database
        # deploy offsets already land the slots to ~0.5px. register_card was
        # built for the warped camera/phone path; on this fixed grid its
        # template re-alignment overrides the (now-correct) card box and adds
        # residual (measured net -4 vs nominal on the 12 scenarios), so it is
        # bypassed here.
        reg = {"dx": 0.0, "dy": 0.0, "sx": 1.0, "sy": 1.0, "score": 1.0, "fallback": False}
        cw, ch = (x2 - x1) * reg["sx"], (y2 - y1) * reg["sy"]
        ox, oy = x1 + reg["dx"], y1 + reg["dy"]
        slots = cam.deploy_slot_boxes(laps, cw, ch)
        # override the flag slot with the hand-corrected box (deploy-scaled)
        dw, dh = cam.DEPLOY_CARD[laps]
        fb = self._FLAG_BOX
        slots = dict(slots)
        slots["flag"] = (fb[0] / dw * cw, fb[1] / dh * ch, fb[2] / dw * cw, fb[3] / dh * ch)
        # per-(lap x slot x field) Y calibration: read the physical slot from the
        # lap-1 circle y (y1 = circle_y - header) and nudge each field's box.
        lap = 3 if laps == "3laps" else 7
        circle_y = y1 + self._CARD_HEADER[lap]
        pslot = "top" if circle_y < self._SLOT_MID[lap] else "bottom"
        # The calibrated grid supersedes BOTH the deploy offsets above and the
        # hand-tuned per-field nudges below — it was measured against the frame
        # directly, on both lap modes and both card slots, so those two layers
        # collapse into one set of numbers with a single documented source.
        gslots = _grid_slots(laps, pslot) if USE_CARD_GRID else None
        if gslots:
            slots = gslots
        else:
            cal = self._SLOT_Y_CAL[(lap, pslot)]
            for k, dyk in cal.items():
                bx = slots[k]
                slots[k] = (bx[0], bx[1] + dyk * reg["sy"], bx[2], bx[3])
        if os.environ.get("LT_GRID_DEBUG"):
            _GRID_DEBUG.append({"owner": owner, "cardBox": (int(x1), int(y1), int(x2), int(y2)),
                "slots": {k: (int(ox + slots[k][0]), int(oy + slots[k][1]),
                              int(slots[k][2]), int(slots[k][3]))
                          for k in ("character", "kart", "wheel", "glider", "flag")}})
        work = bgr
        if owner == "ghost":
            work = bgr.copy()
            gx1, gy1 = max(0, int(ox) - 8), max(0, int(oy) - 8)
            gx2, gy2 = min(bgr.shape[1], int(ox + cw) + 8), min(bgr.shape[0], int(oy + ch) + 8)
            work[gy1:gy2, gx1:gx2] = _saturation_restore(bgr[gy1:gy2, gx1:gx2])

        out = {"owner": owner, "cardBox": [int(x1), int(y1), int(x2), int(y2)],
               "registration": {k: round(float(reg[k]), 3) for k in ("dx", "dy", "sx", "sy", "score")}}
        # name strip: player card = character name, ghost card = user name
        # The NAME comes from a sharp single frame, never the median stack:
        # stacking is there to cancel the moving scene behind the translucent
        # card, and it does that for icons — but a median over frames softens
        # anti-aliased glyph edges just enough to cost the OCR a letter
        # (measured: a ghost name read 'Nin*Joost' pristine, 'Vin*Joost'
        # stacked). Icons want the stack, text wants the sharp frame.
        raw_name = self._read_name_strip(text_src if text_src is not None else bgr, card_box)
        out["name"] = raw_name
        out["nameRaw"] = raw_name   # provenance: what the OCR actually saw
        if owner == "ghost" and getattr(self, "_staff_ok", False):
            staff = self._staff_name_snap(raw_name)
            if staff:
                out["name"] = staff
                out["staffGhost"] = True
        # character first: it conditions the body/glider color variants.
        # The box is now Y-calibrated, so trust it: a plain +-1px internal search
        # instead of the +-2px start-offset grid. The grid maximised score over
        # 25 offsets, which on razor-thin lookalikes (Monster/Slim/Ancient,
        # King Boo/Metal Mario) found the offset where the WRONG candidate peaked
        # and flipped the read; on the calibrated box that costs 4 cards.
        cx, cy, cw2, ch2 = slots["character"]
        cbox = (ox + cx, oy + cy, cw2, ch2)
        char = self._golden(bgr, cbox, "characters", laps, owner)
        if char is None:
            char = cam.identify_crop_search(work, cbox, "characters", search=1, topk=8)
            char = _char_achromatic_rerank(work, cbox, char)
        if owner == "player":
            # The strip and the icon are two INDEPENDENT reads of the same fact,
            # so treat them that way instead of letting text win by default.
            # Measured over every card we have (23): they resolve and agree
            # 23/23 — the override has never once fired, while the raw string
            # was garbled in 16 of them. Agreement is therefore the normal case
            # and is worth recording; disagreement is the interesting case and
            # must not be resolved silently in favour of the weaker reader.
            hit = self._name_strip_override(raw_name)
            if hit:
                cid, ratio, disp = hit
                if cid == char.get("id"):
                    char = dict(char, name_strip_confirms=True)
                elif name_override and _name_should_override_icon(
                        cid, ratio, char.get("id"), float(char.get("margin", 0.0))):
                    # icon undecided -> the name is the better evidence
                    char = dict(char, id=cid, name_strip_override=True,
                                name_strip_ratio=round(ratio, 3))
                else:
                    # icon confident and they disagree: keep the icon, but never
                    # bury the conflict — this is the case worth a human look
                    char = dict(char, name_strip_conflict=cid,
                                name_strip_ratio=round(ratio, 3))
                # The card literally prints the character name, so once it is
                # resolved the canonical spelling IS the truth; showing the OCR
                # string instead put 'sahelle' / '3owser' / 'Jeach' in front of
                # the user for a field we already knew exactly.
                if char.get("id") == cid:
                    out["name"] = disp
        out["character"] = _slim(char)
        char_id = char.get("id")

        for kind, group in (("kart", "bodies"), ("wheel", "tires"), ("glider", "gliders")):
            sx_, sy_, sw_, sh_ = slots[kind]
            subset = cam.parts_subset_for_character(char_id, group) if char_id else None
            wbox = (ox + sx_, oy + sy_, sw_, sh_)
            r = self._golden(bgr, wbox, group, laps, owner, subset_ids=subset)
            if r is None:
                r = cam.identify_crop_search(work, wbox, group, subset_ids=subset, search=1, topk=8)
                if kind == "wheel":
                    r = _tire_disambiguate(work, wbox, r)
                    r = _tire_button_rescue(work, wbox, r)
            out[kind] = _slim(r)
        fx, fy, fw, fh = slots["flag"]
        # The flag is read from the PRISTINE frame, never the ghost's
        # saturation-restored `work`: sat-restore (tuned for dimmed character
        # avatars) drives an already-saturated flag's colours to the clip
        # ceiling and rotates the white regions, which pushed a Union Jack out
        # of the top-40 candidates. Flags carry their own strong saturation, so
        # the restore only hurts them.
        fsrc = bgr
        # no-nationality guard: a profile without a flag leaves the slot as
        # flat card background (solid yellow/grey) — matching that against
        # real flags produced confident nonsense (Mauritania, Germany).
        # A real flag has strong internal contrast; a flat patch has none.
        fy1, fy2 = int(oy + fy + 2), int(oy + fy + fh - 2)
        fx1, fx2 = int(ox + fx + 2), int(ox + fx + fw - 2)
        fcrop = fsrc[fy1:fy2, fx1:fx2]
        # SPATIAL flatness per channel: a saturated flat color has a huge
        # cross-channel std (yellow: B~50 vs G~240) — that fooled a naive
        # crop.std(). Calibrated: empty ghost slots score 2-9 in the current
        # corpus (mis-cropped card edges have reached ~25), while a small
        # Portugal staff flag on a translucent ghost card measured 44. Lowering
        # the threshold to 40 keeps the false-positive guard but accepts that
        # real low-contrast flag.
        flat = fcrop.size == 0 or float(
            np.mean(fcrop.reshape(-1, 3).astype(np.float32).std(axis=0))) < 40.0
        if flat:
            out["flag"] = None
        else:
            # APK flag fix: the slot is 2-3px roomier than the flag -> inset crop.
            # search=2 (not 5): the flag box is hand-calibrated (54x36 @ (388,15)),
            # so the wide +-5px sweep was over-checking (49 -> 25 positions).
            fbox = (ox + fx + 2, oy + fy + 2, fw - 4, fh - 4)
            flag = cam.identify_crop_search(fsrc, fbox, "flags", search=2, topk=10)
            flag = _flag_disambiguate(fsrc, fbox, flag)
            flag = _flag_grid_rerank(fsrc, fbox, flag)
            out["flag"] = _slim(flag)
        return out

    def read(self, bgr, lap_count: int, owners=("player", "ghost"), text_src=None,
             staff_ghost=False) -> dict:
        """Identify owners on a settled result screen (clean frame).

        Run this on the frame where the owner's TIME read closed (lap sum) —
        that frame is settled by definition; mid-animation frames mislead.

        `staff_ghost` says the caller has PROVEN this ghost is a Nintendo staff
        ghost (its total matches the database staff time for this track+cc to
        the millisecond). Only then may the ghost name be rewritten to the
        canonical `Nin*X`, because players are free to choose their own names
        and a lookalike must never be renamed into a staff ghost.

        Localisation is the FIXED capture-card grid: the lap-index probe finds
        each owner's lap-1 circle (player = yellow bg, ghost = grey bg) and the
        card box is a fixed offset from it. No yellow-mask card search."""
        laps = "7laps" if lap_count == 7 else "3laps"
        self._staff_ok = bool(staff_ghost)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cp, yp = self._probe._best_y(rgb, "player")
        out = {"player": None, "ghost": None}
        if yp is None or cp < 0.7:
            # No confident player lap-1 circle -> this frame is NOT a settled
            # result card: it's a save-ghost "Ja/Nee" dialog (shown after a new
            # record), a transition, or a fade. Do NOT fall back to a yellow-mask
            # search — it locks onto the dialog / yellow scenery and returns a
            # bogus box, reading the wrong character (e.g. Excitebike new-record
            # read Metal Mario off the "Ja" dialog instead of Toad). The result
            # reader samples many frames and will retry on one where the card IS
            # present; returning nothing here also skips the heavy slot ID work.
            return {"player": None, "ghost": None, "error": "no_player_card"}
        pbox = self._card_box(yp, lap_count)
        if "player" in owners:
            out["player"] = self._read_card(bgr, pbox, "player", laps, text_src=text_src)
        if "ghost" not in owners:
            return out
        # ghost: its own lap-1 circle (grey card bg) gives its box directly.
        # Phantom-ghost rule: no confident ghost circle -> no ghost result.
        # Use the same 0.70 gate as the result reader's ghost rescue: real
        # ghost circles can land around 0.78 on busy translucent cards, while
        # absent ghosts sit far below 0.5 in the measured corpus.
        cg, yg = self._probe._best_y(rgb, "ghost")
        if yg is not None and cg >= 0.7:
            out["ghost"] = self._read_card(bgr, self._card_box(yg, lap_count), "ghost", laps,
                                           name_override=False, text_src=text_src)
        return out


def _vote_name(votes: dict) -> str | None:
    """Consensus name from per-frame candidates.

    A plain majority handles the easy case. When frames disagree without a
    winner, take the MEDOID — the candidate most similar to all the others —
    rather than the longest or the first. OCR noise scatters in different
    places on different frames, so the central reading is the one the frames
    agree about; an outlier carrying extra junk is far from all of them and
    loses even if it appears as often. 'Nin*Chris'/'Nin*Chns'/'Vin*Chris' elects
    'Nin*Chris'; 'Nin*Sophia' beats 'Vin;~Sophia GOLDENW'.
    """
    if not votes:
        return None
    top = max(votes.values())
    front = [k for k, c in votes.items() if c == top]
    if len(front) == 1:
        return front[0]
    others = list(votes)
    return max(front, key=lambda k: sum(
        difflib.SequenceMatcher(None, k.lower(), o.lower()).ratio() * votes[o]
        for o in others if o != k))


def merge_identity(best: dict | None, new: dict | None) -> dict | None:
    """Per-field best-score consensus across frames. Icons can still be mid-
    animation when the TIME read closes; correct reads score ~0.84-0.92 while
    unsettled/lookalike reads sit ~0.75-0.82, so the highest-scoring frame per
    field wins."""
    if best is None or new is None:
        return best or new
    out = dict(new)
    for k in KINDS:
        a, b = best.get(k), new.get(k)
        if a and b:
            # the name-strip override is AUTHORITATIVE (the player card's name
            # IS the character name) — it must never lose the consensus to a
            # higher-scoring icon lookalike (Wiggler 0.81 once beat an
            # overridden Toad 0.787 on a solo card)
            ao, bo = bool(a.get("name_strip_override")), bool(b.get("name_strip_override"))
            if ao != bo:
                out[k] = a if ao else b
            else:
                out[k] = a if float(a.get("score", 0)) >= float(b.get("score", 0)) else b
        else:
            out[k] = a or b
    # --- name strip: vote across frames, never "longest wins" ----------------
    # Longest-wins was actively harmful: it is a rule that rewards exactly the
    # failure mode this field has. 'Vin;~Sophia GOLDENW' (a billboard bleeding
    # through the translucent ghost card) is LONGER than the correct
    # 'Nin*Sophia', so contamination beat the clean read every time.
    #
    # We already sample many frames per result screen, so let them vote. Most
    # frames agree; the disagreements are per-frame noise in different places.
    votes: dict[str, int] = {}
    for src in (best, new):
        v = src.get("nameVotes")
        if v:
            for k, c in v.items():
                votes[k] = votes.get(k, 0) + c
        elif src.get("name"):
            votes[src["name"]] = votes.get(src["name"], 0) + 1
    out["nameVotes"] = votes
    out["name"] = _vote_name(votes)
    out["cardBox"] = new.get("cardBox") or best.get("cardBox")
    out["evidenceFile"] = new.get("evidenceFile") or best.get("evidenceFile")
    return out


def identity_confident(ident: dict | None, min_score: float = 0.84) -> bool:
    if not ident:
        return False
    vals = [ident.get(k) for k in KINDS]
    return all(v and (float(v.get("score", 0)) >= min_score
                      # a golden already cleared its own (stricter) accept gate
                      or v.get("source") == "golden"
                      or (v.get("name_strip_override")
                          and float(v.get("name_strip_ratio", 0)) >= 0.9))
               for v in vals)


def _slim(r: dict) -> dict:
    return {"id": r.get("id"), "score": round(float(r.get("score", 0.0)), 3),
            "margin": round(float(r.get("margin", 0.0)), 3),
            # which reference settled it — a golden (captured from this capture
            # card) is near-exact, so the distinction is worth carrying through
            # to the report and the submission
            **({"source": "golden"} if r.get("source") == "golden" else {}),
            **({"name_strip_override": True, "name_strip_ratio": r["name_strip_ratio"]}
               if r.get("name_strip_override") else {}),
            # the printed name agreeing with the icon is a second independent
            # read of the same fact — surface it rather than discard it
            **({"name_strip_confirms": True} if r.get("name_strip_confirms") else {}),
            **({"name_strip_conflict": r["name_strip_conflict"],
                "name_strip_ratio": r["name_strip_ratio"]}
               if r.get("name_strip_conflict") else {})}
