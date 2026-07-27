"""In-race HUD times: the lap/total clock, and the ghost delta.

Two things the game shows briefly during a race that were previously ignored:

**The clock** (`hud_template.timer_clock_zero`, anchor 1035,39 236x48) normally
runs, but at every NON-final lap crossing it freezes on that lap's time for
~3 s in YELLOW, and at the final crossing it shows the total race time in
white. Measured on a real run, those frozen values equal the result card to the
millisecond (lap 1 0:58.571, lap 2 0:46.220, total 2:29.958).

**The delta** (`hud_template.timer_delta_*`, anchor 523,306 234x48) appears at
the same moments in a GHOST race only, showing the signed gap to the ghost —
`+0:13.772` behind, `-` ahead. It pulses green<->white or red<->white for ~3 s
and never appears on the final lap (the result screen carries that comparison).

Why this is read digit-by-digit and not by template correlation: the delta
templates are mostly transparent (thin italic glyphs), so masked correlation
scores 0.87 on EMPTY SCENERY and 0.93 on a real delta — it cannot discriminate
at all. The glyphs themselves are unambiguous.

Geometry is measured from the templates, the same way `clock.py` derived the
clock's. The delta's internal spacing is NOT the clock's shifted: the clock
puts its colon at x=36 and dot at 101, the delta at 69 and 129, so the columns
had to be taken from `044_timer_delta_behind_red.png` (which renders
"+0:05.025") rather than reused with an offset.

Verified against the two deltas in `clip_105252_run02.mp4`, whose true values
are known from both result cards: 6/6 digits exact.
"""

from __future__ import annotations

import cv2
import numpy as np

from . import clock as C

# --- delta ------------------------------------------------------------------
DELTA_X, DELTA_Y, DELTA_W, DELTA_H = 523, 306, 234, 48
# digit ink-run starts measured off template 044, minus the 3 px the live
# render sits left of the template (constant across every verified frame)
DELTA_GLYPH_X = (40, 76, 102, 136, 160, 188)
DELTA_DY = 3                      # ...and 3 px lower (swept against both
                                  # known values; the left vertical segments
                                  # fall outside the cell at dy=2, which read
                                  # 6 as 5 and 8 as 3/9)
SIGN_X, SIGN_W = 16, 26           # the '+'/'-' cell, left of the first digit
# The line is LEFT-aligned and '-' is narrower than '+', so an ahead delta puts
# every digit ~3 px left of a behind one. Measured: '+0:16.428' decodes at dx 0,
# '-0:00.355' at dx -3 (the latter verified against the result cards, which give
# player 28.605 - ghost 28.960 = -355 ms). Searching only +/-1 around one of
# them made the other unreadable entirely.
DELTA_DX_BY_SIGN = {"+": 0, "-": -3}

# --- clock ------------------------------------------------------------------
# A running clock changes every frame; a reported time is frozen for ~3 s. That
# is the primary signal — colour then separates the two kinds of reported time.
# Measured over the glyph strokes: running/total sit at B/R 0.996-1.036 (neutral
# white), a frozen lap time at 0.559-0.941 (yellow, the blue channel collapses).
# The final TOTAL is white like the running clock, so it is identified by being
# frozen after the last lap rather than by colour.
LAP_YELLOW_BR = 0.97


def _crop(frame, x, y, w, h):
    if frame.shape[0] < y + h or frame.shape[1] < x + w:
        return None
    return frame[y:y + h, x:x + w]


def _blue_red_ratio(crop) -> float | None:
    """Mean B/R over the glyph strokes; ~1.0 white, well under 1 for yellow."""
    if crop is None or crop.size == 0:
        return None
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    m = g >= np.percentile(g, 88)
    if m.sum() < 20:
        return None
    px = crop[m].reshape(-1, 3).astype(np.float32).mean(0)
    return float(px[0] / max(px[2], 1.0))


def clock_is_lap_time(frame) -> bool:
    """Is the clock currently showing a frozen LAP time (yellow) rather than
    running (white)? The tint pulses, so a caller watching a window should take
    the minimum ratio across it, not a single frame."""
    br = _blue_red_ratio(_crop(frame, C.ANCHOR_X, C.ANCHOR_Y, C.ANCHOR_W, C.ANCHOR_H))
    return br is not None and br < LAP_YELLOW_BR


def read_clock_time(frame) -> str | None:
    """M:SS.mmm at the clock anchor — running, frozen lap, or final total."""
    return C.read_clock(frame)


def _read_sign(gray) -> str | None:
    """'+' (behind) has a vertical stroke through the cell centre; '-' (ahead)
    does not. Compare ink in a narrow vertical band against the horizontal bar
    that both share, so brightness and the colour pulse cancel out."""
    x0, x1 = SIGN_X, SIGN_X + SIGN_W
    if x1 > gray.shape[1]:
        return None
    cell = gray[C.GLYPH_Y0 + DELTA_DY:C.GLYPH_Y1 + DELTA_DY, x0:x1]
    if cell.size == 0:
        return None
    lo, hi = np.percentile(cell, 10), np.percentile(cell, 90)
    if hi - lo < 18:                       # nothing rendered here
        return None
    norm = (cell.astype(np.float32) - lo) / max(hi - lo, 1.0)
    h, w = norm.shape
    mid_rows = norm[int(h * 0.42):int(h * 0.58), :].mean()          # the shared bar
    mid_cols = norm[:, int(w * 0.40):int(w * 0.60)].mean()          # the '+' stem
    if mid_rows < 0.35:
        return None
    return "+" if mid_cols > mid_rows * 0.72 else "-"


def read_delta(frame) -> dict | None:
    """Signed gap to the ghost, or None when the delta is not legible.

    Returns {"ms": int (positive = BEHIND), "sign": "+"/"-", "text": "+0:13.772"}.
    """
    crop = _crop(frame, DELTA_X, DELTA_Y, DELTA_W, DELTA_H)
    if crop is None:
        return None
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    best = None
    # Read the sign first: it selects the column set, because the digits move
    # with the sign's width. Fall back to trying both when the sign is not
    # legible (mid-pulse), calibrated alignment first — several (dx, dy) can
    # reach dist 0 on one frame and the search keeps the first minimum, so an
    # uncalibrated offset tried first silently wins those ties.
    sign = _read_sign(gray)
    if sign:
        dxs = (DELTA_DX_BY_SIGN[sign], DELTA_DX_BY_SIGN[sign] - 1,
               DELTA_DX_BY_SIGN[sign] + 1)
    else:
        dxs = (0, -3, -1, 1, -2, -4)
    for dy in (DELTA_DY, DELTA_DY + 1, DELTA_DY - 1, DELTA_DY + 2):
        for dx in dxs:
            digits, dist = [], 0
            for gx in DELTA_GLYPH_X:
                d, dd = C._digit_at(gray, gx, dx, dy)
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
    if int(d[1]) > 5:                       # seconds tens cannot exceed 5
        return None
    sign = sign or "+"
    ms = (int(d[0]) * 60000 + int(d[1] + d[2]) * 1000 + int(d[3] + d[4] + d[5]))
    return {"ms": ms if sign == "+" else -ms, "sign": sign, "dist": best[1],
            "text": f"{sign}{d[0]}:{d[1]}{d[2]}.{d[3]}{d[4]}{d[5]}"}


def vote(readings: list, max_dist: int = 0) -> dict | None:
    """Pick the consensus across a window. The delta pulses through a washed-out
    phase where a frame can decode wrongly, so the value most frames agree on
    wins — the same lesson as the name strip, where 'longest wins' let a
    corrupted read beat a clean one."""
    # Only PERFECT segment matches vote. A fixed window necessarily spans
    # frames where the delta is absent, fading in, or washed out mid-pulse, and
    # those still produce a syntactically valid time — letting them vote turned
    # a correct +0:16.428 into +0:15.423. Requiring dist == 0 uses the decode
    # itself as the presence test, which template correlation cannot do here.
    # max_dist 0 when the caller has no independent presence test and needs the
    # decode itself to serve as one; 1 when the window is already known to hold
    # a delta (e.g. triggered by the frozen yellow lap time), where insisting on
    # a perfect match throws away correct reads.
    vals = [r for r in readings if r and r.get("dist", 9) <= max_dist]
    if not vals:
        return None
    tally: dict = {}
    for r in vals:
        tally[r["text"]] = tally.get(r["text"], 0) + 1
    top = max(tally.values())
    winner = sorted([t for t, c in tally.items() if c == top])[0]
    out = next(r for r in vals if r["text"] == winner)
    return dict(out, frames=top, of=len(vals))
