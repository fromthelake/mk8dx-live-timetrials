"""In-race clock reading (M:SS.mmm) at the timer anchor — LIVE display aid.

The running clock digits are rendered in a slightly ITALIC 7-segment font
(user observation; measured shear -0.138 px/px on the clock template's '0'
glyphs — ~4.6px lean over the 33px digit height). Segment boxes from
`detection.sevenSegment` (canonical 13x19 cell, scaled 65x95) are mapped
into each glyph cell with that shear compensation.

Geometry source: `hud_template.timer_clock_zero` (anchor 1035,39 236x48) —
the template IS a rendered "0:00.000", so glyph columns and the shear were
measured from it directly. Display-only: nothing downstream depends on it.
"""

from __future__ import annotations

import cv2
import numpy as np

ANCHOR_X, ANCHOR_Y, ANCHOR_W, ANCHOR_H = 1035, 39, 236, 48
GLYPH_X = (9, 46, 74, 112, 139, 167)   # M, S1, S2, ms1, ms2, ms3 (sheared-box left edges)
GLYPH_Y0, GLYPH_Y1 = 6, 39             # glyph rows in the template
SHEAR = -0.138                          # px x-shift per px y (italic lean)
GLYPH_W = 20.4                          # unsheared glyph width (25.0 - |shear|*33)

# detection.sevenSegment boxes in the scaled 65x95 cell
SEGS = {
    "top_middle": (28, 8, 17, 9), "left_middle": (9, 17, 16, 23),
    "middle_middle": (32, 21, 9, 18), "right_middle": (51, 17, 15, 23),
    "left_bottom": (9, 57, 16, 23), "middle_bottom": (32, 59, 9, 18),
    "right_bottom": (51, 57, 16, 23), "middle_bottom_edge": (28, 82, 17, 9),
    "center": (24, 44, 25, 9),
}
SEG_NAMES = list(SEGS)
# MK8's 7-seg style: classic 7 segments + two central verticals for '1'
DIGITS = {
    "0": {"top_middle", "left_middle", "right_middle", "left_bottom", "right_bottom", "middle_bottom_edge"},
    "1": {"right_middle", "right_bottom"},  # classic right-side '1' (verified on real frames; NOT the central verticals)
    "2": {"top_middle", "right_middle", "center", "left_bottom", "middle_bottom_edge"},
    "3": {"top_middle", "right_middle", "center", "right_bottom", "middle_bottom_edge"},
    "4": {"left_middle", "right_middle", "center", "right_bottom"},
    "5": {"top_middle", "left_middle", "center", "right_bottom", "middle_bottom_edge"},
    "6": {"top_middle", "left_middle", "center", "left_bottom", "right_bottom", "middle_bottom_edge"},
    "7": {"top_middle", "right_middle", "right_bottom"},
    "8": {"top_middle", "left_middle", "right_middle", "center", "left_bottom", "right_bottom", "middle_bottom_edge"},
    "9": {"top_middle", "left_middle", "right_middle", "center", "right_bottom", "middle_bottom_edge"},
}
_H = GLYPH_Y1 - GLYPH_Y0
_SX, _SY = GLYPH_W / 65.0, _H / 95.0


def _digit_at(gray: np.ndarray, x0: float, dx: float, dy: float) -> tuple[str | None, int]:
    """Decode one glyph; returns (digit, mismatch-distance)."""
    on = set()
    lo, hi = np.percentile(gray, 10), np.percentile(gray, 90)
    span = max(20.0, hi - lo)
    for name, (bx, by, bw, bh) in SEGS.items():
        cy = GLYPH_Y0 + (by + bh / 2.0) * _SY + dy
        cx = x0 + (bx + bw / 2.0) * _SX + SHEAR * (cy - GLYPH_Y1) + dx
        w = max(2, int(bw * _SX * 0.7)); h = max(2, int(bh * _SY * 0.7))
        y1 = int(cy - h / 2); x1 = int(cx - w / 2)
        if y1 < 0 or x1 < 0 or y1 + h > gray.shape[0] or x1 + w > gray.shape[1]:
            return None, 9
        val = (float(gray[y1:y1 + h, x1:x1 + w].mean()) - lo) / span
        if val > 0.45:
            on.add(name)
    best, bestd, second = None, 10, 10
    for d, pat in DIGITS.items():
        dist = len(on ^ pat)
        if dist < bestd:
            best, bestd, second = d, dist, bestd
        elif dist < second:
            second = dist
    if bestd > 1 or second - bestd < 1:
        return None, bestd
    return best, bestd


def read_clock(bgr_720: np.ndarray) -> str | None:
    """Read the running clock from a normalized 1280x720 frame; None if the
    decode is not fully confident (all 6 digits + sane seconds)."""
    crop = bgr_720[ANCHOR_Y:ANCHOR_Y + ANCHOR_H, ANCHOR_X:ANCHOR_X + ANCHOR_W]
    if crop.shape[0] < ANCHOR_H or crop.shape[1] < ANCHOR_W:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    best = None
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            digits, dist = [], 0
            for gx in GLYPH_X:
                d, dd = _digit_at(gray, gx, dx, dy)
                if d is None:
                    digits = None
                    break
                digits.append(d)
                dist += dd
            if digits is not None and (best is None or dist < best[1]):
                best = (digits, dist)
    if best is None:
        return None
    d = best[0]
    if int(d[1]) > 5:  # seconds tens can never exceed 5
        return None
    return f"{d[0]}:{d[1]}{d[2]}.{d[3]}{d[4]}{d[5]}"
