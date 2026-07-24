"""Shared per-frame processing for video-file and live capture modes.

Wraps the temporal Analyzer + ResultReader + IdentityReader into one
time-based pipeline: feed(bgr, ms). After a finish, result-screen times are
sampled from +2s to ~20s (slot-machine roll animation), merged per owner
until every visible owner's lap sum closes; identity runs per owner once its
time closed, with per-field best-score consensus over a few frames.
"""

from __future__ import annotations

from pathlib import Path

import cv2

from .engine import Analyzer
from .identity import IdentityReader, identity_confident, merge_identity
from .results import ResultReader, merge
from .templates import TemplateDb

READ_DELAY_MS = 2000      # skip the digit roll animation
READ_INTERVAL_MS = 330    # sample cadence on the result screen
READ_BUDGET_MS = 20000    # hard give-up window (ghost card can fade mid-way)
GHOST_GIVEUP_MS = 3000    # stop retrying an unreadable ghost this long after the player closed
ID_TRIES_MAX = 4


class RunProcessor:
    def __init__(self, db_root: Path, out_dir: Path, *, use_easyocr=True, on_run=None):
        self.tdb = TemplateDb(Path(db_root))
        self.out = Path(out_dir)
        self.an = Analyzer(self.tdb, 1000.0, self.out, use_easyocr=use_easyocr)
        self.reader = ResultReader()
        self.identity = IdentityReader(easyocr_reader=self.an._reader)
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
            if new["finished"]:
                self.pending = {"run": new, "since": ms, "last": 0,
                                "best": None, "identity": {}, "id_tries": {}}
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
        want = [o for o in ("player", "ghost")
                if (p["best"].get(o) or {}).get("lapSumOk")
                and p["id_tries"].get(o, 0) < ID_TRIES_MAX
                and not identity_confident(p["identity"].get(o))]
        if want:
            ids = self.identity.read(bgr, r["lapCount"], owners=tuple(want))
            for o in want:
                if ids.get(o):
                    self._save_evidence(bgr, r, o, ids[o])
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
        p["run"]["results"] = p["best"]
        p["run"]["identity"] = {k: v for k, v in p["identity"].items() if v}
        if self.on_run:
            self.on_run(p["run"])

    def finalize(self, ms: int) -> None:
        if self.pending is not None:
            self._close_pending()
        self.an.finalize(ms)
        if self.an.runs and not self.an.runs[-1].get("results") \
                and self.an.runs[-1].get("aborted") and self.on_run:
            pass  # aborted-at-end run already reported via feed or is final
