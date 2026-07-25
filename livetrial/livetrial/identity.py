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
    _flag_white_rerank's full-pool recovery instead of a near-tie re-score. Two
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


def _flag_white_rerank(work, box, res, *, sat_max=0.35, flip=0.05):
    """Recover a mostly-white / pale flag (Japan, South Korea, Cyprus, Israel)
    that the gain-normalised whole-box masked-RGB drops out of the candidate set
    ENTIRELY (not just a near-tie).

    A near-white flag has a high crop mean; identify_crop's pooled gain-
    normalisation floors the gain and washes the white toward mid-grey, so the
    masked-RGB no longer separates it and the true country falls out of the
    top-12 (measured on the realistic self-audit: Japan / South Korea / Cyprus
    -> Mauritania / Botswana, self not even ranked; Israel -> El Salvador).
    _flag_disambiguate cannot help — it only re-scores the near-tie, and the true
    flag is not in it. The coarse colour-POSITION grid, however, still nails
    these flags (Japan grid 0.933, self #1 by >=0.045 over the WHOLE pool). So
    when the QUERY crop is mostly white (mean saturation <= sat_max) — which the
    in-game flags that actually appear are NOT (NL/GB/DE/FR sit at 0.44-0.57) —
    re-score the FULL flag pool on the grid and flip to the grid winner only when
    it beats the whole-box winner's grid score decisively (>= flip). The grid is
    reliable across the whole pool (self #1 for every flag), so any already-
    correct low-sat read is kept correct. Scoped to the flag field;
    identity_matcher's core is untouched."""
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
    sat = float(cv2.cvtColor(q, cv2.COLOR_BGR2HSV)[:, :, 1].mean()) / 255.0
    if sat > sat_max:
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
    out["flag_white_rerank"] = True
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
        from .results import _LapIndexProbe
        self._probe = _LapIndexProbe()

    def _card_box(self, yp, lap_count):
        k = 3 if lap_count == 3 else 7
        x1, x2 = self._CARD_X
        y1 = int(round(yp - self._CARD_HEADER[k]))
        return (x1, y1, x2, y1 + self._CARD_HEIGHT[k])

    # -- name strip (player) ------------------------------------------------
    def _character_names(self):
        if self._char_names is None:
            db = cam._ensure_loaded()["db"] if "db" in cam._ensure_loaded() else None
            names = {}
            db = db or cam._load_db()
            for c in db["collections"]["characters"]:
                for nm in c["names"].values():
                    names[nm.lower()] = c["id"]
            for v in db["relationships"]["characterVariants"]:
                for nm in v["names"].values():
                    names[nm.lower()] = v["id"]
            self._char_names = names
        return self._char_names

    def _read_name_strip(self, bgr, card_box) -> str | None:
        """OCR the card's name strip (top row, right of the character icon).
        The player card shows the CHARACTER name; the ghost card shows the
        ghost's USER name (e.g. 'Nin*Chris')."""
        if self._reader is None:
            return None
        x1, y1, x2, y2 = card_box
        cw = x2 - x1
        strip = bgr[y1 + 4:y1 + 44, x1 + int(cw * 0.11):x1 + int(cw * 0.58)]
        if strip.size == 0:
            return None
        try:
            res = self._reader.readtext(strip)
        except Exception:
            return None
        raw = " ".join(t[1] for t in res).strip()
        # the Nintendo star in ghost names ('Nin*Chris') OCRs as ~ / * / #
        # (same lesson as the camera app's 'Nin*Alice' symbol merge)
        raw = re.sub(r"(?<=\w)\s*[~*#=+]\s*(?=\w)", "★", raw)
        return raw if len(raw) >= 2 else None

    def _name_strip_override(self, raw: str | None) -> tuple[str, float] | None:
        """The player card's name IS the character name — authoritative when
        fuzzy >= 0.78 (APK text gate)."""
        if not raw or len(raw) < 3:
            return None
        names = self._character_names()
        hit = difflib.get_close_matches(raw.lower(), list(names), n=1, cutoff=0.78)
        if hit:
            ratio = difflib.SequenceMatcher(None, raw.lower(), hit[0]).ratio()
            return names[hit[0]], ratio
        return None

    # -- per-owner loadout ---------------------------------------------------
    def _read_card(self, bgr, card_box, owner: str, laps: str, *, name_override=True) -> dict:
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
        raw_name = self._read_name_strip(bgr, card_box)
        out["name"] = raw_name
        # character first: it conditions the body/glider color variants.
        # The box is now Y-calibrated, so trust it: a plain +-1px internal search
        # instead of the +-2px start-offset grid. The grid maximised score over
        # 25 offsets, which on razor-thin lookalikes (Monster/Slim/Ancient,
        # King Boo/Metal Mario) found the offset where the WRONG candidate peaked
        # and flipped the read; on the calibrated box that costs 4 cards.
        cx, cy, cw2, ch2 = slots["character"]
        cbox = (ox + cx, oy + cy, cw2, ch2)
        char = cam.identify_crop_search(work, cbox, "characters", search=1, topk=8)
        char = _char_achromatic_rerank(work, cbox, char)
        if owner == "player" and name_override:
            hit = self._name_strip_override(raw_name)
            if hit and hit[0] != char.get("id"):
                char = dict(char, id=hit[0], name_strip_override=True, name_strip_ratio=round(hit[1], 3))
        out["character"] = _slim(char)
        char_id = char.get("id")

        for kind, group in (("kart", "bodies"), ("wheel", "tires"), ("glider", "gliders")):
            sx_, sy_, sw_, sh_ = slots[kind]
            subset = cam.parts_subset_for_character(char_id, group) if char_id else None
            wbox = (ox + sx_, oy + sy_, sw_, sh_)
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
        # crop.std(). Calibrated: real flags score std 84-89, an empty slot
        # 2-25 (a mis-cropped card edge can reach ~25) -> threshold 50 sits in
        # the wide gap and never lets a card artefact match a false flag.
        flat = fcrop.size == 0 or float(
            np.mean(fcrop.reshape(-1, 3).astype(np.float32).std(axis=0))) < 50.0
        if flat:
            out["flag"] = None
        else:
            # APK flag fix: the slot is 2-3px roomier than the flag -> inset crop.
            # search=2 (not 5): the flag box is hand-calibrated (54x36 @ (388,15)),
            # so the wide +-5px sweep was over-checking (49 -> 25 positions).
            fbox = (ox + fx + 2, oy + fy + 2, fw - 4, fh - 4)
            flag = cam.identify_crop_search(fsrc, fbox, "flags", search=2, topk=10)
            flag = _flag_disambiguate(fsrc, fbox, flag)
            flag = _flag_white_rerank(fsrc, fbox, flag)
            out["flag"] = _slim(flag)
        return out

    def read(self, bgr, lap_count: int, owners=("player", "ghost")) -> dict:
        """Identify owners on a settled result screen (clean frame).

        Run this on the frame where the owner's TIME read closed (lap sum) —
        that frame is settled by definition; mid-animation frames mislead.

        Localisation is the FIXED capture-card grid: the lap-index probe finds
        each owner's lap-1 circle (player = yellow bg, ghost = grey bg) and the
        card box is a fixed offset from it. No yellow-mask card search."""
        laps = "7laps" if lap_count == 7 else "3laps"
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
            out["player"] = self._read_card(bgr, pbox, "player", laps)
        if "ghost" not in owners:
            return out
        # ghost: its own lap-1 circle (grey card bg) gives its box directly.
        # Phantom-ghost rule: no confident ghost circle -> no ghost result.
        cg, yg = self._probe._best_y(rgb, "ghost")
        if yg is not None and cg >= 0.8:
            out["ghost"] = self._read_card(bgr, self._card_box(yg, lap_count),
                                           "ghost", laps, name_override=False)
        return out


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
    # name strip: keep the most complete read across frames
    names = [n for n in (best.get("name"), new.get("name")) if n]
    out["name"] = max(names, key=len) if names else None
    out["cardBox"] = new.get("cardBox") or best.get("cardBox")
    out["evidenceFile"] = new.get("evidenceFile") or best.get("evidenceFile")
    return out


def identity_confident(ident: dict | None, min_score: float = 0.84) -> bool:
    if not ident:
        return False
    vals = [ident.get(k) for k in KINDS]
    return all(v and (float(v.get("score", 0)) >= min_score
                      or (v.get("name_strip_override")
                          and float(v.get("name_strip_ratio", 0)) >= 0.9))
               for v in vals)


def _slim(r: dict) -> dict:
    return {"id": r.get("id"), "score": round(float(r.get("score", 0.0)), 3),
            "margin": round(float(r.get("margin", 0.0)), 3),
            **({"name_strip_override": True, "name_strip_ratio": r["name_strip_ratio"]}
               if r.get("name_strip_override") else {})}
