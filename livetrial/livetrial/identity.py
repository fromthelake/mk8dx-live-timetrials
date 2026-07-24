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


def _identify_slot_robust(bgr, box, group, *, subset_ids=None):
    """identify_crop_search over a +-2px start-offset grid; the offset whose
    result scores highest wins.

    Why: identify_crop_search ranks its top-3 candidates from the (0,0) offset
    ONLY, then position-searches just those three. A ~1px card-registration
    residual can push the true id out of that first-round top-3 (measured: on a
    solo card Toad's own icon dropped below dry_bones/wiggler at (0,0) but hit
    0.84 one pixel over — so it never entered the search and Wiggler won). The
    grid feeds the matcher the residual as start offsets, so the true id's
    optimum is seen. ~25 calls, character-only, result-screen frames only."""
    x, y, w, h = box
    best = None
    for dy in (-2, -1, 0, 1, 2):
        for dx in (-2, -1, 0, 1, 2):
            r = cam.identify_crop_search(bgr, (x + dx, y + dy, w, h), group,
                                         subset_ids=subset_ids, search=3)
            if best is None or float(r.get("score", 0)) > float(best.get("score", 0)):
                best = r
    return best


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

    # Flag box: hand-corrected to 54x36 at offset (388,15) from the timetrail
    # top-left (was 55x38 @ (388,14) in the DB); flags don't shift with lap mode.
    # A per-field Y nudge was tried on top of the deploy offsets but REGRESSED
    # matching: identify_crop_search already searches +-3px internally, so a
    # sub-3px box shift just moves that window and flips lookalikes; the residual
    # lookalikes (King Boo/Metal Mario, Monster/Slim) are a matcher-decision
    # problem, not a placement one.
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
        # robust offset-grid: character has the most lookalikes and drives the
        # variant resolution, so it must survive the registration residual
        cx, cy, cw2, ch2 = slots["character"]
        char = _identify_slot_robust(work, (ox + cx, oy + cy, cw2, ch2), "characters")
        if owner == "player" and name_override:
            hit = self._name_strip_override(raw_name)
            if hit and hit[0] != char.get("id"):
                char = dict(char, id=hit[0], name_strip_override=True, name_strip_ratio=round(hit[1], 3))
        out["character"] = _slim(char)
        char_id = char.get("id")

        for kind, group in (("kart", "bodies"), ("wheel", "tires"), ("glider", "gliders")):
            sx_, sy_, sw_, sh_ = slots[kind]
            subset = cam.parts_subset_for_character(char_id, group) if char_id else None
            # same robust offset-grid as character: the registration residual
            # otherwise drops the true part from the (0,0) first-round ranking
            # (Roller lost to gold_wheels on a solo card the same way Toad lost)
            r = _identify_slot_robust(work, (ox + sx_, oy + sy_, sw_, sh_), group, subset_ids=subset)
            out[kind] = _slim(r)
        fx, fy, fw, fh = slots["flag"]
        # no-nationality guard: a profile without a flag leaves the slot as
        # flat card background (solid yellow/grey) — matching that against
        # real flags produced confident nonsense (Mauritania, Germany).
        # A real flag has strong internal contrast; a flat patch has none.
        fy1, fy2 = int(oy + fy + 2), int(oy + fy + fh - 2)
        fx1, fx2 = int(ox + fx + 2), int(ox + fx + fw - 2)
        fcrop = work[fy1:fy2, fx1:fx2]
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
            # APK flag fix: the slot is 2-3px roomier than the flag -> inset crop
            flag = cam.identify_crop_search(work, (ox + fx + 2, oy + fy + 2, fw - 4, fh - 4), "flags", search=5)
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
