"""Clean Assets template database: masked-correlation HUD templates.

Ported from tools/timetrial_analyzer.py (validated reference implementation,
see docs/example_analysis/). Driven entirely by database.json — anchors, refs
and rules come from the database; no hardcoded coordinates.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

MAX_SAMPLE = 1200  # masked pixels sampled per template: plenty for a corr estimate


def _imread_rgba(path):
    from PIL import Image
    return Image.open(path).convert("RGBA")


class Template:
    def __init__(self, rec_id, path, anchor, root):
        img = np.asarray(_imread_rgba(root / path))
        self.id = rec_id
        self.anchor = anchor
        self.h, self.w = img.shape[:2]
        ys, xs = np.where(img[:, :, 3] > 128)
        if len(ys) > MAX_SAMPLE:
            idx = np.random.RandomState(1).choice(len(ys), MAX_SAMPLE, replace=False)
            ys, xs = ys[idx], xs[idx]
        self.ys, self.xs = ys, xs
        px = img[ys, xs, :3].astype(np.float32).flatten()
        px -= px.mean()
        self.pixels = px / max(np.linalg.norm(px), 1e-6)

    def corr(self, frame, search=0):
        """Best masked normalized correlation at the anchor, small local search."""
        ax, ay = self.anchor["x"], self.anchor["y"]
        best = -1.0
        for dy in range(-search, search + 1):
            for dx in range(-search, search + 1):
                x, y = ax + dx, ay + dy
                if x < 0 or y < 0 or x + self.w > frame.shape[1] or y + self.h > frame.shape[0]:
                    continue
                crop = frame[self.ys + y, self.xs + x, :].astype(np.float32).flatten()
                crop -= crop.mean()
                n = np.linalg.norm(crop)
                if n < 1e-6:
                    continue
                c = float(np.dot(self.pixels, crop) / n)
                if c > best:
                    best = c
        return best


class TemplateDb:
    """Loads hudTemplates from database.json; language variants become separate entries."""

    def __init__(self, root: Path):
        self.root = root
        db = json.loads((root / "database.json").read_text(encoding="utf-8"))
        self.db = db
        self.flow = db["detection"]["timeTrialFlow"]
        self.templates: dict[str, list[Template]] = {}
        for rec in db["collections"]["hudTemplates"]:
            if rec.get("kind") == "zone_reference":
                continue
            tpl = rec["assets"]["template"]
            variants = []
            if "byLanguage" in tpl:
                for lang, v in tpl["byLanguage"].items():
                    if v:
                        variants.append(Template(f"{rec['id']}:{lang}", v["path"], v["anchor"], root))
            else:
                variants.append(Template(rec["id"], tpl["path"], rec["anchor"], root))
            self.templates[rec["id"]] = variants
        self.ocr_zones = {rec["slug"]: rec["ocrZones"]
                          for rec in db["collections"]["hudTemplates"] if rec.get("ocrZones")}
        self._discriminate()
        self._build_coin_last_digit()

    # Coin counter shows "00".."10" (icon + two 7-segment digits). Matching the
    # whole counter fails: the shared icon + leading "0" dominate, and "7" is a
    # segment-subset of "3" so coins_07 ties coins_03 on a "3" frame (coin 3
    # missed for a whole lap). User insight: read only the LAST digit (enough
    # for 0-9) on its DIFF-region (subset-safe: penalises the segments a digit
    # lacks), and detect 10 by colour — the "10" digits are ORANGE (hue~20
    # sat~218) while 0-9 are white (sat~10). The small last-digit region gives a
    # ~0.2 margin vs ~0.09 for the whole counter, so no tie-breaker is needed.
    LAST_DIGIT_COLS = (78, 101)   # x-range within the coins template

    def _build_coin_last_digit(self):
        from PIL import Image
        recs = {i: next(r for r in self.db["collections"]["hudTemplates"]
                        if r["id"] == f"hud_template.hud_coins_{i:02d}") for i in range(11)}
        imgs = {i: np.asarray(Image.open(self.root / recs[i]["assets"]["template"]["path"]).convert("RGBA"))
                for i in range(11)}
        lx0, lx1 = self.LAST_DIGIT_COLS
        anchor = self.templates["hud_template.hud_coins_03"][0].anchor
        # diff-region within the last-digit block, across ALL 11 (0..10). The
        # "10" last digit is an ORANGE "0" vs the white "0" of value 0: same
        # shape, different colour -> the diff-region captures that colour delta
        # and the RGB match separates them, so 10 needs no colour heuristic.
        stack = np.stack([imgs[i][:, lx0:lx1, :3].astype(np.int16) for i in range(11)])
        diff = (stack.max(0) - stack.min(0)).mean(2) > 28
        ys, xs = np.where(diff)
        self._coin_last = {"ax": anchor["x"] + lx0, "ay": anchor["y"], "ys": ys, "xs": xs, "pix": {}}
        for i in range(11):
            sub = imgs[i][:, lx0:lx1, :3].astype(np.float32)
            px = sub[ys, xs].flatten(); px -= px.mean()
            self._coin_last["pix"][i] = px / max(np.linalg.norm(px), 1e-6)

    def read_coins(self, frame, thr=0.72, margin=0.06, search=1):
        """Coins 0-10 from the last digit's diff-region (subset-safe; 10 = the
        orange '0'). None when no digit clears thr with a clear margin.

        The coin counter sits at a FIXED position for a whole session, so the
        winning search offset is stable. We lock it: once found, later frames
        read all 11 digits at that ONE offset (11 dot products) instead of
        sweeping 11*(2s+1)^2. Self-healing — a failed locked read (occlusion,
        blur) falls back to the full sweep and re-locks. This was the single
        biggest per-frame ROI cost (measured ~420k shift-evals across clips)."""
        c = self._coin_last
        ax, ay, ys, xs = c["ax"], c["ay"], c["ys"], c["xs"]
        H, W = frame.shape[:2]
        xm, ym = int(xs.max()), int(ys.max())

        def read_at(dx, dy):
            """All 11 digit scores at one offset -> (best_i, best_v, second)."""
            x, y = ax + dx, ay + dy
            if x < 0 or y < 0 or x + xm >= W or y + ym >= H:
                return None
            crop = frame[ys + y, xs + x, :].astype(np.float32).flatten()
            crop -= crop.mean()
            n = np.linalg.norm(crop)
            if n <= 1e-6:
                return None
            bi, bv, sec = None, -1.0, -1.0
            for i in range(11):
                v = float(np.dot(c["pix"][i], crop) / n)
                if v > bv:
                    bi, bv, sec = i, v, bv
                elif v > sec:
                    sec = v
            return bi, bv, sec

        # fast path: the locked offset from a previous frame
        lock = c.get("lock")
        if lock is not None:
            r = read_at(*lock)
            if r and r[1] >= thr and r[1] - r[2] >= margin:
                return r[0], r[1]

        # slow path: full sweep -> best offset (highest single-digit score), lock it
        best = None  # (v, i, sec, dx, dy)
        for dy in range(-search, search + 1):
            for dx in range(-search, search + 1):
                r = read_at(dx, dy)
                if r and (best is None or r[1] > best[0]):
                    best = (r[1], r[0], r[2], dx, dy)
        if best is None:
            return None, -1.0
        v, i, sec, dx, dy = best
        if v >= thr and v - sec >= margin:
            c["lock"] = (dx, dy)
            return i, v
        return None, v

    def _discriminate(self):
        """For state families (coins, laps, mushrooms) re-sample each template on the
        pixels where the family members DIFFER: the shared chrome (coin icon, flag
        icon) otherwise dominates the mask and makes all candidates correlate.

        (The coin family is read separately via the last-digit reader, see
        _build_coin_last_digit — it still appears here so the counter templates
        also get a whole-counter discriminated sample for the HUD-alive fallback,
        but the actual value comes from read_coins.)"""
        FAMILIES = [
            [f"hud_template.hud_coins_{i:02d}" for i in range(11)],
            [f"hud_template.hud_lap3_{i}" for i in (1, 2, 3)],
            [f"hud_template.hud_lap7_{i}" for i in range(1, 8)],
            [f"hud_template.hud_items_mushrooms_{i}" for i in (3, 2, 1)],
            # cross-family LAST: lap3_1 vs lap7_1 differ only in the
            # denominator digit — without this the arm-time 3/7-lap decision
            # can flip on slightly blurrier live captures
            ["hud_template.hud_lap3_1", "hud_template.hud_lap7_1"],
        ]
        from PIL import Image
        for fam in FAMILIES:
            recs = [r for r in self.db["collections"]["hudTemplates"] if r["id"] in fam]
            imgs = []
            for r in recs:
                img = np.asarray(Image.open(self.root / r["assets"]["template"]["path"]).convert("RGBA"))
                imgs.append((r, img))
            hw = {(i.shape[0], i.shape[1]) for _, i in imgs}
            if len(hw) != 1:
                continue  # sizes differ; keep full-mask sampling
            stack = np.stack([i[:, :, :3].astype(np.int16) for _, i in imgs])
            diff = (stack.max(axis=0) - stack.min(axis=0)).mean(axis=2) > 28
            for (r, img) in imgs:
                mask = (img[:, :, 3] > 128) & diff
                ys, xs = np.where(mask)
                if len(ys) < 60:
                    continue
                if len(ys) > MAX_SAMPLE:
                    idx = np.random.RandomState(1).choice(len(ys), MAX_SAMPLE, replace=False)
                    ys, xs = ys[idx], xs[idx]
                for t in self.templates[r["id"]]:
                    t.ys, t.xs = ys, xs
                    px = img[ys, xs, :3].astype(np.float32).flatten()
                    px -= px.mean()
                    t.pixels = px / max(np.linalg.norm(px), 1e-6)

    def corr(self, frame, rec_id, search=1):
        """Best correlation over all language variants of a template id."""
        return max((t.corr(frame, search) for t in self.templates[rec_id]), default=-1.0)

    def match(self, frame, rec_id, thr=0.8, search=1):
        return self.corr(frame, rec_id, search) >= thr

    def best_state(self, frame, rec_ids, thr=0.75, search=0, margin=0.0):
        """Best candidate above thr that also clearly beats the runner-up.

        The margin requirement suppresses near-tie misreads between similar
        digits (3 vs 7, 8 vs 9) when background noise bleeds through the
        translucent HUD: with no clear winner the caller keeps its last value."""
        best_id, best_c, second = None, -1.0, -1.0
        for rid in rec_ids:
            c = self.corr(frame, rid, search)
            if c > best_c:
                best_id, best_c, second = rid, c, best_c
            elif c > second:
                second = c
        if best_c >= thr and best_c - second >= margin:
            return best_id, best_c
        return None, best_c

