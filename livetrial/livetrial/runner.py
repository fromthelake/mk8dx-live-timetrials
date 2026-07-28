"""Shared per-frame processing for video-file and live capture modes.

Wraps the temporal Analyzer + ResultReader + IdentityReader into one
time-based pipeline: feed(bgr, ms). After a finish, result-screen times are
sampled from +2s to ~20s (slot-machine roll animation), merged per owner
until every visible owner's lap sum closes; identity runs per owner once its
time closed, with per-field best-score consensus over a few frames.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import cv2
import numpy as np

from .engine import Analyzer
from .identity import IdentityReader, identity_confident, merge_identity
from .results import ResultReader, merge
from .templates import TemplateDb

# Temporal median stack for identity. The capture card is deterministic, but
# the result cards are TRANSLUCENT: the race scene keeps moving behind them, so
# the same slot changes between frames. Measured on settled result screens:
# a player card over a static backdrop varies by a pixel-std of 0.97 (i.e. it is
# the same image every frame), while a card over a moving camera reaches 38.8 —
# and the true part then loses on 3 of 18 frames, with the margin swinging from
# +0.12 to -0.19. A per-pixel median over the frames the reader already visits
# cancels that: the icon is the only thing that does NOT move, so it survives
# while the scene behind averages out (6/6 measured cases rank-1, margin
# +0.075..+0.116). Cards live inside this band, so only it is stacked.
STACK_MIN = 3             # frames needed before stacking is worth it
STACK_MAX = 7
STACK_BAND = (95, 600, 520, 1260)   # y1, y2, x1, x2 — both result cards

READ_DELAY_MS = 2000      # skip the digit roll animation
READ_INTERVAL_MS = 330    # sample cadence on the result screen
READ_BUDGET_MS = 20000    # hard give-up window (ghost card can fade mid-way)
GHOST_GIVEUP_MS = 3000    # stop retrying an unreadable ghost this long after the player closed
ID_TRIES_MAX = 4


def _drop_events_past_the_finish(run: dict) -> None:
    """Remove in-race events dated at or after the player's finish.

    The card knows exactly when the race ended, so this needs no threshold.
    It exists for the item ring: the ring vanishes at the finish because the
    HUD does, which read as "the last mushroom was used" on every run that
    ended holding one — measured on six live runs, three landed at -173 ms,
    -95 ms and 0 ms relative to the finish, with a mushroom still in hand.
    The engine gates that on the rest of the HUD still being up, but the coin
    and lap counters OUTLIVE the ring, so the gate alone cannot close it.

    Only the ring-exit is dropped. A coin or a lap stamped slightly past the
    total is detection lag on a real event; a mushroom use after the race is
    over is not a late reading of anything.
    """
    total = (((run.get("results") or {}).get("player") or {}).get("totalMs"))
    if not total:
        return
    keep, dropped = [], 0
    for e in run.get("events") or []:
        if e.get("type") == "mushroom_use_1to0_ring_exit" \
                and e.get("race", e.get("t", 0)) >= total:
            dropped += 1
            continue
        keep.append(e)
    if dropped:
        run["events"] = keep
        run["droppedPastFinish"] = dropped


class RunProcessor:
    def __init__(self, db_root: Path, out_dir: Path, *, use_easyocr=True, on_run=None):
        self.tdb = TemplateDb(Path(db_root))
        self.out = Path(out_dir)
        self.an = Analyzer(self.tdb, 1000.0, self.out, use_easyocr=use_easyocr)
        self.reader = ResultReader()
        self.identity = IdentityReader(easyocr_reader=self.an._reader)
        # The card prints names in the console's language; tell the matcher which
        # one so it does not have to search all 14 locales (see identity.py).
        try:
            from . import storage as _st
            from . import identity as _id
            _id.set_locales(_st.Settings.load().locales())
        except Exception:
            pass
        self.on_run = on_run
        self.pending = None
        self._last_state = "MENU"

    @property
    def state(self) -> str:
        return self.an.state

    @property
    def runs(self) -> list:
        return self.an.runs

    def feed(self, bgr, ms: int) -> None:
        """Process one frame; ms = position in the source (video or wall)."""
        if bgr.shape[:2] != (720, 1280):
            bgr = cv2.resize(bgr, (1280, 720))
        frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        runs_before = len(self.an.runs)
        self.an.feed(frame, ms)  # Analyzer fps=1000 -> fno==ms
        if len(self.an.runs) > runs_before:
            new = self.an.runs[-1]
            # `resultScreenLikely`: a finish banner was seen and the HUD stayed
            # gone, so the result screen IS up even though the finish gate never
            # fired. Read it like a normal finish instead of discarding a run
            # whose times are sitting right there on screen.
            if new["finished"] or new.get("resultScreenLikely"):
                self.pending = {"run": new, "since": ms, "last": 0, "best": None,
                                "identity": {}, "id_tries": {}, "stack": deque(maxlen=STACK_MAX)}
            elif self.on_run:
                self.on_run(new)  # aborted runs complete immediately
        if self.pending is not None:
            self._pending_step(bgr, ms)

    # -- result screen sampling ----------------------------------------------
    def _pending_step(self, bgr, ms: int) -> None:
        p = self.pending
        age = ms - p["since"]
        if self.an.state != "MENU":  # next run arming: stop retrying
            self._close_pending()
            return
        if age < READ_DELAY_MS or ms - p["last"] < READ_INTERVAL_MS:
            return
        p["last"] = ms
        r = p["run"]
        if not (p["best"] and p["best"]["accepted"]):
            read = self.reader.read(bgr, r["lapCount"], label=f"run{r['run']}_t{ms}")
            p["best"] = merge(p["best"], read)
            # lap-count self-check: if nothing closes after 6s, the arm-time
            # 3/7 decision may be wrong — try the other count; the lap sum
            # arbitrates, and an accepted alt read corrects the run
            if age > 6000 and not p["best"]["accepted"]:
                alt = 3 if r["lapCount"] == 7 else 7
                alt_read = self.reader.read(bgr, alt, label=f"run{r['run']}_t{ms}_alt")
                if alt_read["accepted"] or (
                        (alt_read.get("player") or {}).get("lapSumOk")
                        and not (p["best"].get("player") or {}).get("lapSumOk")):
                    r["lapCount"] = alt
                    p["best"] = alt_read
                    p["identity"] = {}
                    p["id_tries"] = {}
        # END-SCREEN STILL — kept for EVERY run, whatever happens to the video.
        # The clip is bulk that a retention budget will eventually reclaim (and
        # some setups record no video at all), but the result screen is the
        # evidence: times, both loadouts, the banner. It is one ~200 KB JPEG per
        # run, so it survives every cleanup. Prefer the frame where the player's
        # time CLOSED — settled by definition, digits no longer rolling.
        if p.get("endscreen") is None or (
                not p.get("endscreenSettled")
                and ((p["best"] or {}).get("player") or {}).get("lapSumOk")):
            p["endscreen"] = bgr.copy()
            p["endscreenSettled"] = bool(((p["best"] or {}).get("player") or {}).get("lapSumOk"))
        # keep the settled card region for the median stack (see STACK_* above)
        y1, y2, x1, x2 = STACK_BAND
        p["stack"].append(bgr[y1:y2, x1:x2].copy())
        want = [o for o in ("player", "ghost")
                if (p["best"].get(o) or {}).get("lapSumOk")
                and p["id_tries"].get(o, 0) < ID_TRIES_MAX
                and not identity_confident(p["identity"].get(o))]
        if want:
            src = bgr
            if len(p["stack"]) >= STACK_MIN:
                src = bgr.copy()
                src[y1:y2, x1:x2] = np.median(np.stack(p["stack"]), axis=0).astype(np.uint8)
            # Is the ghost a Nintendo staff ghost? Only the TIME can prove it —
            # a player may pick any name, including one edit away from a staff
            # name — so the ghost name is only canonicalised once its total
            # matches the database staff time for this course+cc exactly.
            ctx = r.get("context") or {}
            gres = p["best"].get("ghost") or {}
            # loadout is only available once a previous frame has been read, so
            # it strengthens the retries; the total+laps gate stands on its own
            gid = p["identity"].get("ghost") or {}
            gload = {k: (gid.get(f) or {}).get("id") for k, f in
                     (("characterId", "character"), ("bodyId", "kart"),
                      ("tireId", "wheel"), ("gliderId", "glider"))}
            staff = self.identity.is_staff_ghost(
                (ctx.get("trackName") or {}).get("trackId"), ctx.get("cc"),
                gres.get("totalMs"), gres.get("lapTimesMs"),
                {k: v for k, v in gload.items() if v})
            # icons from the median stack, name text from this sharp frame
            ids = self.identity.read(src, r["lapCount"], owners=tuple(want), text_src=bgr,
                                     staff_ghost=staff)
            for o in want:
                if ids.get(o):
                    # evidence shows what the matcher actually saw (the stack)
                    self._save_evidence(src, r, o, ids[o])
                    p["identity"][o] = merge_identity(p["identity"].get(o), ids[o])
                    p["id_tries"][o] = p["id_tries"].get(o, 0) + 1
        done_ids = all(
            not (p["best"].get(o) or {}).get("lapSumOk")
            or identity_confident(p["identity"].get(o))
            or p["id_tries"].get(o, 0) >= ID_TRIES_MAX
            for o in ("player", "ghost"))
        # Ghost give-up: once the PLAYER's times have closed, keep trying the
        # ghost only briefly. Some result layouts leave the ghost unreadable by
        # the single-shift fixed grid (a WIN card puts the player on top and the
        # ghost in the flipped bottom slot the grid can't reach), so waiting the
        # full 20s budget just stalls the run — the "finished" event and the
        # dashboard appeared ~30s after the banner. Close promptly with the
        # player's (correct, lap-sum-verified) time; the ghost stays flagged and
        # the confidence chip shows amber. A normally-readable ghost closes in
        # 1-2 reads, well inside this window.
        player_ok = bool((p["best"].get("player") or {}).get("lapSumOk"))
        if player_ok and "player_ok_since" not in p:
            p["player_ok_since"] = ms
        ghost_giveup = player_ok and ms - p.get("player_ok_since", ms) > GHOST_GIVEUP_MS
        if (p["best"]["accepted"] and done_ids) or (player_ok and ghost_giveup and done_ids) \
                or age > READ_BUDGET_MS:
            self._close_pending()

    def _save_evidence(self, bgr, run: dict, owner: str, ident: dict) -> None:
        """Save the card crop the identity was read from — lets the dashboard
        show WHY a field was decided (and lets the user judge unsure ones)."""
        box = ident.get("cardBox")
        if not box:
            return
        x1, y1, x2, y2 = box
        pad = 6
        crop = bgr[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
        if crop.size == 0:
            return
        self.out.mkdir(parents=True, exist_ok=True)
        fname = f"run_{run['run']:02d}_{owner}_card.png"
        try:
            cv2.imwrite(str(self.out / fname), crop)
            ident["evidenceFile"] = f"{self.out.name}/{fname}"
        except Exception:
            pass

    def _close_pending(self) -> None:
        p, self.pending = self.pending, None
        if p is None:
            return
        run = p["run"]
        # A run closed as "result screen missed" whose times DID close on the
        # lap sum is a finished run after all — the only thing that failed was
        # the on-screen gate, and the lap sum is the stronger evidence. Promote
        # it, keeping the provenance so the dashboard can flag it.
        if run.pop("resultScreenLikely", False) and \
                ((p["best"] or {}).get("player") or {}).get("lapSumOk"):
            run["finished"] = True
            run["aborted"] = False
            run["finishGateMissed"] = run.pop("abortReason", None)
        still = p.get("endscreen")
        if still is not None:
            try:
                self.out.mkdir(parents=True, exist_ok=True)
                name = f"run_{run['run']:02d}_endscreen.jpg"
                if cv2.imwrite(str(self.out / name), still,
                               [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
                    run["endscreenFile"] = f"{self.out.name}/{name}"
                    run["endscreenSettled"] = bool(p.get("endscreenSettled"))
            except Exception:
                pass
        run["results"] = p["best"]
        run["identity"] = {k: v for k, v in p["identity"].items() if v}
        _drop_events_past_the_finish(run)
        if self.on_run:
            self.on_run(run)

    def finalize(self, ms: int) -> None:
        if self.pending is not None:
            self._close_pending()
        self.an.finalize(ms)
        if self.an.runs and not self.an.runs[-1].get("results") \
                and self.an.runs[-1].get("aborted") and self.on_run:
            pass  # aborted-at-end run already reported via feed or is final
