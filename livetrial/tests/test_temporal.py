"""Temporal (trigger) regression for engine.Analyzer — the MENU/ARMED/RACING
state machine, driven by SCRIPTED template scores instead of pixels.

Why scripted and not clips: the corpus (replay_corpus.py) proves the normal
flow on real footage, but the interesting trigger paths are the ones a clip
rarely contains — a 15 s HUD dropout in a tunnel, a pause during the countdown,
a restart whose "3" was dropped, a menu template cross-matching a race
background. Those are cheap and exact to express as per-frame correlation
scores, and they run in under a second with no video, no OCR and no GPU.

Each case is a list of (duration_ms, scores) segments stepped at 10 fps. Score
keys are hudTemplate ids WITHOUT the "hud_template." prefix, plus:
    coins      -> what read_coins() returns (int or None)
    row_solo / row_ghost -> the ghost-mode option row at its two anchors

Run:  python livetrial/tests/test_temporal.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # livetrial/ (the package root)

REPO_ROOT = HERE.parents[1]
DB_JSON = REPO_ROOT / "MK8DX Clean Assets" / "database.json"

import livetrial.engine as E  # noqa: E402

T = "hud_template."
STEP_MS = 100  # synthetic cadence; still well inside DEBOUNCE_GAP_MS

# This suite proves trigger/state-machine behavior from scripted template
# scores. The production HUD clock/delta readers are pixel OCR paths and make
# the synthetic black-frame cases slow without adding coverage here.
E.hudtimes.clock_is_lap_time = lambda frame, is_rgb=True: False
E.hudtimes.read_clock_time = lambda frame, is_rgb=True: None
E.hudtimes.read_delta = lambda frame, is_rgb=True: None
E.CLOCK_SAMPLE_MS = 10**9


# -- fakes ------------------------------------------------------------------
class FakeTemplate:
    """Stands in for templates.Template in the ghost-mode anchor sweep
    (_menu_frame copies a row template's __dict__ and re-anchors it)."""

    def __init__(self, *a, **k):
        self.anchor = {"x": 0, "y": 0}
        self.db = None

    def corr(self, frame, search=0):
        gm = self.db.flow["ghostMode"]["anchors"]
        for mode, a in gm.items():
            if (a["x"], a["y"]) == (self.anchor["x"], self.anchor["y"]):
                return self.db.scores.get(f"row_{mode}", 0.0)
        return 0.0


class FakeDb:
    """TemplateDb surface used by Analyzer, answering from the frame script."""

    def __init__(self):
        db = json.loads(DB_JSON.read_text(encoding="utf-8"))
        self.flow = db["detection"]["timeTrialFlow"]
        self.db = {"collections": {"tracks": []}}
        self.ocr_zones = {}
        self.scores: dict = {}
        row = FakeTemplate()
        row.db = self
        self.templates = {T + "menu_option_row_selected": [row]}

    def corr(self, frame, rec_id, search=1):
        return float(self.scores.get(rec_id.replace(T, ""), 0.0))

    def match(self, frame, rec_id, thr=0.8, search=1):
        return self.corr(frame, rec_id, search) >= thr

    def best_state(self, frame, rec_ids, thr=0.75, search=0, margin=0.0):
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

    def read_coins(self, frame, thr=0.72, margin=0.06, search=1):
        v = self.scores.get("coins")
        return (None, -1.0) if v is None else (int(v), 0.95)

    def read_lap_count(self, frame, search=2):
        """Script key `denom`: what the counter's denominator reads (3/7/None)."""
        return self.scores.get("denom")

    LAP_ADV_MIN = 0.70

    def lap_advanced(self, frame, laps, cur, search=2):
        """Script key `adv`: how lit the strokes only lap cur+1 has are.

        These cases run on BLACK frames — the whole point is to drive the state
        machine from scripted scores, not pixels — so the real reader would see
        no contrast at all here. Default None = "no opinion", which is what an
        illegible counter means and what the engine treats as no veto. A case
        that wants to exercise the veto sets `adv` explicitly."""
        return self.scores.get("adv")


class _NoProbe:
    def _match_slot(self, rgb, role, lap_count):
        return (-1.0, None, None)


# _menu_frame re-anchors the option-row template via Template.__new__ + a
# __dict__ copy, so the class the engine holds must be the fake one too.
E.Template = FakeTemplate


def new_analyzer():
    tdb = FakeDb()
    an = E.Analyzer(tdb, 1000.0, Path(tempfile.mkdtemp()), use_easyocr=False)
    an.lapindex = []          # baked lap-index stack needs real pixels
    an._result_probe = _NoProbe()
    return an


def play(segments) -> "E.Analyzer":
    """Step the analyzer through (duration_ms, scores) segments at 30 fps."""
    an = new_analyzer()
    frame = np.zeros((720, 1280, 3), np.uint8)
    ms = 0
    for dur, scores in segments:
        end = ms + dur
        while ms < end:
            an.tdb.scores = scores
            an.feed(frame, ms)
            ms += STEP_MS
    an._end_ms = ms
    return an


# -- score builders ---------------------------------------------------------
def menu(cc="150", mode="ghost") -> dict:
    """Track-confirm screen: cc banner + badge agree, one option row lit."""
    return {f"menu_banner_{cc}cc": 0.98, f"menu_badge_{cc}cc": 0.97,
            f"row_{mode}": 0.92, f"row_{'solo' if mode == 'ghost' else 'ghost'}": 0.10}


def cup_screen() -> dict:
    return {"menu_banner_cup_select": 0.90, "menu_button_l": 0.92, "menu_button_r": 0.93}


def countdown(digit="3", laps=3, mushrooms=True) -> dict:
    """Race-start frame: the giant digit + the HUD animating in."""
    s = {f"countdown_{digit}": 0.95, "hud_coins_00": 0.90, "hud_items_slot_ring": 0.90,
         f"hud_lap{laps}_1": 0.90, "denom": laps}
    if mushrooms:
        s["hud_items_mushrooms_3"] = 0.90
    return s


def race(lap=1, laps=3, coins=0, mush=3, ring=True, **over) -> dict:
    """Live race HUD."""
    s = {f"hud_lap{laps}_{lap}": 0.85, "coins": coins, "denom": laps}
    if mush:
        s[f"hud_items_mushrooms_{mush}"] = 0.85
    if ring:
        s["hud_items_slot_ring"] = 0.85
    s.update(over)
    return s


def blackout(**over) -> dict:
    """Nothing recognisable on screen (tunnel, fade, loading)."""
    s = {"coins": None}
    s.update(over)
    return s


def result(laps=3, **over) -> dict:
    s = {f"sidebar_laps_{laps}": 0.90, "coins": None}
    s.update(over)
    return s


def pause_screen(**over) -> dict:
    s = {"pause_hint_controller_1": 0.95, "coins": None}
    s.update(over)
    return s


# -- helpers ----------------------------------------------------------------
def types(run) -> list:
    return [e["type"] for e in run["events"]]


def norm_start(laps=3, mode="ghost"):
    """Menus -> countdown -> GO. Leaves the analyzer in RACING."""
    return [(2000, menu(mode=mode)), (1200, countdown(laps=laps)),
            (300, {"countdown_go": 0.90, **race(laps=laps)})]


def a_finished(an, n=1, laps=3):
    """Standard assertions for `n` clean finished runs."""
    errs = []
    if len(an.runs) != n:
        return [f"expected {n} run(s), got {len(an.runs)}"]
    r = an.runs[-1]
    if r.get("aborted"):
        errs.append(f"run aborted ({r.get('abortReason')}), expected FINISHED")
    if "finish" not in types(r):
        errs.append("no finish event")
    if r.get("lapCount") != laps:
        errs.append(f"lapCount {r.get('lapCount')} != {laps}")
    return errs


# -- cases ------------------------------------------------------------------
def normal_run():
    """Baseline: menus -> countdown -> race -> result screen."""
    an = play(norm_start() + [
        (20000, race(lap=1, coins=2)),
        (20000, race(lap=2, coins=5)),
        (20000, race(lap=3, coins=7)),
        (2000, blackout()),          # HUD fades at the line
        (4000, result()),
    ])
    errs = a_finished(an)
    if an.runs and types(an.runs[0]).count("lap") != 2:
        errs.append(f"expected 2 lap events, got {types(an.runs[0]).count('lap')}")
    if an.runs and "coin" not in types(an.runs[0]):
        errs.append("no coin events")
    return errs


def seven_lap_run():
    """Baby Park: the arm-time counter says 1/7 and the run stays 7 laps."""
    an = play([(2000, menu()), (1200, countdown(laps=7)),
               (300, {"countdown_go": 0.90, **race(laps=7)}),
               (20000, race(lap=1, laps=7, coins=1)),
               (20000, race(lap=4, laps=7, coins=4)),
               (2000, blackout()), (4000, result(laps=7))])
    return a_finished(an, laps=7)


def lapcount_corrected_in_race():
    """The arm frame catches the counter animating in, so the 3/7 decision can
    land wrong. A settled in-race counter must correct it while the run is
    still on lap 1 — lapCount picks the result-screen workflow, so a wrong
    value costs the times."""
    an = play([
        (2000, menu()), (1200, countdown(laps=7)),          # arms as 7...
        (300, {"countdown_go": 0.90, **race(laps=3)}),
        (6000, race(lap=1, laps=3, coins=1, denom=3)),      # ...counter says 3
        (20000, race(lap=1, laps=3, coins=2)),
        (20000, race(lap=3, laps=3, coins=5)),
        (2000, blackout()), (4000, result(laps=3)),
    ])
    errs = a_finished(an, laps=3)
    if an.runs and an.runs[-1].get("lapCountCorrected") != "in_race":
        errs.append(f"not corrected in race ({an.runs[-1].get('lapCountCorrected')})")
    return errs


def lapcount_not_corrected_by_noise():
    """A single stray denominator read must not flip the lap count."""
    an = play([
        (2000, menu()), (1200, countdown(laps=7)),
        (300, {"countdown_go": 0.90, **race(laps=7)}),
        (STEP_MS, race(lap=1, laps=7, coins=1, denom=3)),   # one odd read
        (20000, race(lap=1, laps=7, coins=2)),
        (20000, race(lap=4, laps=7, coins=5)),
        (2000, blackout()), (4000, result(laps=7)),
    ])
    return a_finished(an, laps=7)


def lapcount_corrected_by_sidebar():
    """Last authority: the result-screen sidebar. Whatever the race thought,
    the sidebar that actually cleared its gate decides — before the result
    reader picks race3 vs race7."""
    an = play([
        (2000, menu()), (1200, countdown(laps=7)),          # armed as 7...
        (300, {"countdown_go": 0.90, **race(laps=7)}),
        # counter never readable again, so nothing corrects it during the race
        (40000, race(lap=1, laps=7, coins=4, denom=None)),
        (2000, blackout()),
        (4000, result(laps=3)),                  # ...but the card says 3 laps
    ])
    errs = a_finished(an, laps=3)
    if an.runs and an.runs[-1].get("lapCountCorrected") != "sidebar":
        errs.append(f"not corrected by sidebar ({an.runs[-1].get('lapCountCorrected')})")
    return errs


def hud_dropout_survives():
    """P0: a 15 s HUD dropout (tunnel / dark section) with NO menu on screen
    must not end the run — the race is still going and must still finish."""
    an = play(norm_start() + [
        (25000, race(lap=1, coins=3)),
        (15000, blackout()),          # all HUD anchors gone, nothing else
        (20000, race(lap=2, coins=6)),
        (2000, blackout()),
        (4000, result()),
    ])
    errs = a_finished(an)
    if an.runs and an.runs[-1].get("abortReason") == "restart":
        errs.append("run was orphaned and closed by the next arm")
    return errs


def feed_lost_forever_closes_run():
    """The other side of hud_dropout_survives: a dropout with no menu evidence
    must NOT abort at 15 s, but it also must not keep a zombie run open for
    ever. Console switched off / capture unplugged mid-race -> after
    LOST_TRACK_MS of nothing recognisable the run closes as `lost_track`.

    Nothing in either corpus reaches this path (a recording simply ends, which
    closes as `video_end`), so without this case the P0 fix that added it would
    be shipped untested."""
    an = play(norm_start() + [
        (25000, race(lap=1, coins=3)),
        (E.LOST_TRACK_MS + 10000, blackout()),   # feed gone, no menu markers
    ])
    if len(an.runs) != 1:
        return [f"expected 1 run, got {len(an.runs)}"]
    r = an.runs[0]
    if not r.get("aborted") or r.get("abortReason") != "lost_track":
        return [f"reason {r.get('abortReason')} != lost_track (aborted={r.get('aborted')})"]
    if an.run is not None or an.state != "MENU":
        return [f"run left open (run={an.run is not None}, state={an.state})"]
    return []


def brief_feed_loss_does_not_close_run():
    """Guards the threshold from the other direction: just UNDER LOST_TRACK_MS
    the run must survive and still finish, so a long legitimate blackout
    (pause into a cutscene, a dark tunnel) is never mistaken for a dead feed."""
    an = play(norm_start() + [
        (25000, race(lap=1, coins=3)),
        (E.LOST_TRACK_MS - 20000, blackout()),
        (20000, race(lap=2, coins=6)),
        (2000, blackout()), (4000, result()),
    ])
    return a_finished(an)


def _step(an, scores, n, ms0):
    """Feed `n` frames of `scores` into an existing analyzer."""
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i in range(n):
        an.tdb.scores = scores
        an.feed(frame, ms0 + i * STEP_MS)
    return ms0 + n * STEP_MS


def cup_reset_needs_more_than_one_frame():
    """A single stray frame matching the L/R bumper hints must NOT wipe the
    locked context. The RESULT screen carries L/R hints too, so an undebounced
    reset fired 'Cup screen - context reset' while a finished run was still
    having its times read (observed live, DS Rosalina's Ice World 2026-07-27).
    This was the last single-frame trigger in the engine; every other menu gate
    already required three consecutive frames."""
    an = play([(2000, menu())])
    an.ctx["trackName"] = {"trackId": "track.3ds_rosalinas_ice_world", "ratio": 1.0}
    ms = _step(an, cup_screen(), 1, 3000)      # one isolated frame
    _step(an, menu(), 3, ms)
    if (an.ctx.get("trackName") or {}).get("trackId") is None:
        return ["a single cup-screen frame wiped the context"]
    return []


def cup_reset_still_fires_when_sustained():
    """...but a real cup screen must still reset it, or a newly picked track
    keeps the old name: the track OCR stops after 20 reads and ONLY a context
    reset re-arms it."""
    an = play([(2000, menu())])
    an.ctx["trackName"] = {"trackId": "track.3ds_rosalinas_ice_world", "ratio": 1.0}
    _step(an, cup_screen(), 8, 3000)
    if (an.ctx.get("trackName") or {}).get("trackId") is not None:
        return ["a sustained cup screen did not reset the context"]
    return []


def dark_section_confirm_crossmatch():
    """P1: on a themed track the cc banner+badge can cross-match the scenery
    exactly while the HUD anchors drop out. Without a real menu marker
    (option row / buttons) that must NOT abort a live race."""
    an = play(norm_start() + [
        (25000, race(lap=1, coins=3)),
        (8000, blackout(menu_banner_150cc=0.93, menu_badge_150cc=0.91)),
        (20000, race(lap=2, coins=6)),
        (2000, blackout()),
        (4000, result()),
    ])
    return a_finished(an)


def scenery_crossmatch_does_not_abort():
    """Measured on 6150 real race frames: menu_banner_cup_select peaks at 0.865
    and menu_timetrial_mode_selected at 0.915 on RACE scenery. Neither may end
    a run on its own — the cup banner needs to persist, and mode-select needs
    its icon (which never gets near the gate) as well."""
    an = play(norm_start() + [
        (25000, race(lap=1, coins=3)),
        # dropout with two frames of scenery that scores like a menu
        (8000, blackout()),
        (STEP_MS, blackout(menu_banner_cup_select=0.87)),
        (3000, blackout(menu_timetrial_mode_selected=0.92)),  # icon stays low
        (STEP_MS, blackout(menu_banner_cup_select=0.87)),
        (20000, race(lap=2, coins=6)),
        (2000, blackout()), (4000, result()),
    ])
    return a_finished(an)


def sustained_cup_screen_aborts():
    """The counterpart: the cup banner actually up for seconds IS a quit."""
    an = play(norm_start() + [
        (25000, race(lap=1, coins=3)),
        (10000, blackout(menu_banner_cup_select=0.90)),
    ])
    if len(an.runs) != 1 or not an.runs[0].get("aborted"):
        return [f"expected 1 aborted run, got {[(r['run'], r.get('abortReason')) for r in an.runs]}"]
    if an.runs[0].get("abortScreen") != "cup_banner":
        return [f"abortScreen {an.runs[0].get('abortScreen')} != cup_banner"]
    return []


def quit_to_character_select():
    """Pause -> "change character" leaves the race for a screen that is not the
    cup picker; the roster marker proves it just as well."""
    an = play(norm_start() + [
        (20000, race(lap=1, coins=3)),
        (5000, pause_screen()),
        (12000, blackout(charselect_roster_top6=0.90)),
    ])
    if len(an.runs) != 1 or not an.runs[0].get("aborted"):
        return [f"expected 1 aborted run, got {[(r['run'], r.get('abortReason')) for r in an.runs]}"]
    return []


def quit_to_cup_screen():
    """A genuine quit: HUD gone and the cup screen is up -> aborted."""
    an = play(norm_start() + [
        (25000, race(lap=1, coins=3)),
        (12000, cup_screen() | {"coins": None}),
    ])
    if len(an.runs) != 1:
        return [f"expected 1 run, got {len(an.runs)}"]
    r = an.runs[0]
    if not r.get("aborted"):
        return ["quit to the cup screen did not abort the run"]
    if an.state != "MENU":
        return [f"state {an.state} != MENU after a quit"]
    return []


def quit_to_track_confirm():
    """Quit lands on the track-confirm screen (cc banner+badge AND the
    solo/ghost option row) -> aborted, promptly."""
    an = play(norm_start() + [
        (25000, race(lap=1, coins=3)),
        (10000, blackout() | menu()),
    ])
    if len(an.runs) != 1 or not an.runs[0].get("aborted"):
        return [f"expected 1 aborted run, got {[(r['run'], r.get('abortReason')) for r in an.runs]}"]
    if an.run is not None:
        return ["run left open after a quit"]
    return []


def pause_resume():
    """A pause mid-race is legal: same run continues and finishes."""
    an = play(norm_start() + [
        (20000, race(lap=1, coins=3)),
        (500, blackout()),            # overlay fading in
        (12000, pause_screen()),
        (500, blackout()),            # overlay fading out
        (20000, race(lap=2, coins=6)),
        (2000, blackout()),
        (4000, result()),
    ])
    return a_finished(an)


def long_pause():
    """A 3-minute pause (phone call) must not abort or duplicate the run."""
    an = play(norm_start() + [
        (20000, race(lap=1, coins=3)),
        (180000, pause_screen()),
        (20000, race(lap=2, coins=6)),
        (2000, blackout()), (4000, result()),
    ])
    return a_finished(an)


def pause_then_quit():
    """Quit FROM the pause menu: hint bar gone, cup screen up -> aborted."""
    an = play(norm_start() + [
        (20000, race(lap=1, coins=3)),
        (8000, pause_screen()),
        (12000, cup_screen() | {"coins": None}),
    ])
    if len(an.runs) != 1 or not an.runs[0].get("aborted"):
        return [f"expected 1 aborted run, got {[(r['run'], r.get('abortReason')) for r in an.runs]}"]
    return []


def pause_during_countdown():
    """Pausing during the 3-2-1 must not abort the armed run."""
    an = play([
        (2000, menu()), (1000, countdown("3")),
        (10000, pause_screen()),      # paused before GO
        (1000, countdown("2")),
        (300, {"countdown_go": 0.90, **race()}),
        (20000, race(lap=1, coins=2)),
        (20000, race(lap=3, coins=5)),
        (2000, blackout()), (4000, result()),
    ])
    errs = a_finished(an)
    if len(an.runs) > 1:
        errs.append(f"pause during the countdown created {len(an.runs)} runs")
    return errs


def missed_go():
    """P1: the GO template is dropped by the live pipeline. The race HUD is
    clearly up and the countdown is gone -> the run must still start."""
    an = play([
        (2000, menu()), (1200, countdown("3")),
        (25000, race(lap=1, coins=2)),   # no countdown_go frame at all
        (20000, race(lap=3, coins=5)),
        (2000, blackout()), (4000, result()),
    ])
    errs = a_finished(an)
    if an.runs and an.runs[-1].get("goAtMs") is None:
        errs.append("goAtMs never set")
    return errs


def countdown_vanished_still_aborts():
    """The counterpart to missed_go: countdown gone AND no race HUD (the
    player backed out during the 3-2-1) must still abort."""
    an = play([(2000, menu()), (1200, countdown("3")), (12000, blackout())])
    if len(an.runs) != 1 or an.runs[0].get("abortReason") != "countdown_vanished":
        return [f"expected countdown_vanished, got {[(r.get('abortReason')) for r in an.runs]}"]
    return []


def restart_without_three():
    """P2: a restart from the pause menu whose "3" frame was dropped. The
    fresh countdown ("2") with a reset HUD must close the old run and arm a
    new one — arming already tolerates a missing "3", restart must too."""
    an = play(norm_start() + [
        (20000, race(lap=1, coins=4)),
        (5000, pause_screen()),
        (4000, blackout()),                       # track reloading
        (1200, countdown("2")),                   # no "3" seen
        (300, {"countdown_go": 0.90, **race()}),
        (20000, race(lap=1, coins=2)),
        (20000, race(lap=3, coins=6)),
        (2000, blackout()), (4000, result()),
    ])
    if len(an.runs) != 2:
        return [f"expected 2 runs (restart), got {len(an.runs)}"]
    if not an.runs[0].get("aborted"):
        return ["the restarted run should be aborted"]
    return a_finished(an, n=2)


def no_restart_from_race_noise():
    """A countdown-ish correlation mid-race (no coin reset) must NOT restart."""
    an = play(norm_start() + [
        (20000, race(lap=1, coins=4)),
        (1000, race(lap=1, coins=4, countdown_2=0.93)),   # noise, coins still 4
        (20000, race(lap=3, coins=7)),
        (2000, blackout()), (4000, result()),
    ])
    errs = a_finished(an)
    if len(an.runs) > 1:
        errs.append(f"mid-race noise created {len(an.runs)} runs")
    return errs


def ring_exit_genuine():
    """The last mushroom really is used: ring gone while the HUD is alive."""
    an = play(norm_start() + [
        (3000, race(lap=1, coins=1, mush=3)),
        (3000, race(lap=1, coins=1, mush=2)),
        (3000, race(lap=1, coins=2, mush=1)),
        (5000, race(lap=1, coins=2, mush=1, ring=False)),   # ring slides away
        (20000, race(lap=3, coins=5, mush=None, ring=False)),
        (2000, blackout()), (4000, result()),
    ])
    errs = a_finished(an)
    if an.runs and "mushroom_use_1to0_ring_exit" not in types(an.runs[-1]):
        errs.append("genuine ring-exit was not detected")
    return errs


def ring_exit_not_at_finish():
    """P2: a run that ENDS with one mushroom unused must not report using it —
    the ring vanishes because the whole HUD does."""
    an = play(norm_start() + [
        (3000, race(lap=1, coins=1, mush=3)),
        (3000, race(lap=1, coins=1, mush=2)),
        (20000, race(lap=3, coins=4, mush=1)),   # still holding one
        (2000, blackout()),                      # finish: HUD gone, ring too
        (4000, result()),
    ])
    errs = a_finished(an)
    if an.runs and "mushroom_use_1to0_ring_exit" in types(an.runs[-1]):
        errs.append("phantom last-mushroom event at the finish")
    return errs


def ring_exit_not_in_tunnel():
    """Same guard for a mid-race HUD dropout with one mushroom left."""
    an = play(norm_start() + [
        (3000, race(lap=1, coins=1, mush=3)),
        (3000, race(lap=1, coins=1, mush=2)),
        (10000, race(lap=1, coins=3, mush=1)),
        (8000, blackout()),                       # tunnel
        (15000, race(lap=2, coins=4, mush=1)),    # mushroom still there
        (2000, blackout()), (4000, result()),
    ])
    errs = a_finished(an)
    if an.runs and "mushroom_use_1to0_ring_exit" in types(an.runs[-1]):
        errs.append("phantom last-mushroom event during a HUD dropout")
    return errs


def isolated_banner_frames_ignored():
    """P2: two single-frame banner correlations 30 s apart are noise, not a
    finish banner — and must not shorten the no-finish abort budget."""
    an = play(norm_start() + [
        (20000, race(lap=1, coins=3)),
        (STEP_MS, race(lap=1, coins=3, finish_banner_won=0.80)),
        (30000, race(lap=2, coins=5)),
        (STEP_MS, race(lap=2, coins=5, finish_banner_won=0.80)),
        (20000, race(lap=3, coins=6)),
        (2000, blackout()), (4000, result()),
    ])
    errs = a_finished(an)
    if an.runs and "banner_won" in types(an.runs[-1]):
        errs.append("isolated noise frames recorded a banner")
    return errs


def real_banner_recorded():
    """The counterpart: a banner that is actually on screen IS recorded."""
    an = play(norm_start() + [
        (40000, race(lap=3, coins=6)),
        (2500, race(lap=3, coins=6, finish_banner_won=0.90)),
        (2000, blackout(finish_banner_won=0.90)),
        (4000, result()),
    ])
    errs = a_finished(an)
    if an.runs and "banner_won" not in types(an.runs[-1]):
        errs.append("real banner not recorded")
    return errs


def result_screen_with_stuck_coin_read():
    """P1: if anything on the result screen keeps read_coins() alive, the
    HUD never reads as 'gone' and the finish gate never runs. The run must
    still close (late strong sidebar), not hang open forever."""
    an = play(norm_start() + [
        (40000, race(lap=3, coins=7)),
        (12000, result() | {"coins": 7}),   # sidebar up, coin read stuck at 7
    ])
    if len(an.runs) != 1:
        return [f"expected the run to close, got {len(an.runs)} run(s), open={an.run is not None}"]
    if an.runs[0].get("aborted"):
        return [f"closed as aborted ({an.runs[0].get('abortReason')}), expected FINISHED"]
    return []


def result_skipped_keeps_reading():
    """P1: a finish banner was seen and the HUD has been gone for 10 s but the
    sidebar gate never fired. The result screen IS up, so the run must be
    handed to the result reader instead of being dropped as a plain abort."""
    an = play(norm_start() + [
        (40000, race(lap=3, coins=6)),
        (2500, race(lap=3, coins=6, finish_banner_won=0.90)),
        (14000, blackout()),                 # result screen up, gate never fires
    ])
    if len(an.runs) != 1:
        return [f"expected 1 run, got {len(an.runs)}"]
    r = an.runs[0]
    if r.get("abortReason") != "result_skipped":
        return [f"reason {r.get('abortReason')} != result_skipped"]
    if not r.get("resultScreenLikely"):
        return ["result_skipped run not flagged for the result reader"]
    return []


def grand_prix_does_not_arm():
    """P2: a non-time-trial race start (coin counter + item slot ring, but no
    3-mushroom stack and no solo/ghost setup screen) must not create a run."""
    an = play([
        (2000, cup_screen()),                                  # context reset
        (1200, countdown("3", mushrooms=False)),
        (20000, race(lap=1, coins=2, mush=None)),
    ])
    if an.runs or an.run is not None:
        return [f"armed on a non-time-trial start ({len(an.runs)} run(s))"]
    return []


def timetrial_arms_without_menu_context():
    """Guard for the case above: a clip that starts AT the countdown has no
    solo/ghost context, so the 3-mushroom stack alone must be enough."""
    an = play([
        (1200, countdown("3")),
        (300, {"countdown_go": 0.90, **race()}),
        (20000, race(lap=1, coins=2)),
        (20000, race(lap=3, coins=5)),
        (2000, blackout()), (4000, result()),
    ])
    return a_finished(an)


CASES = [
    normal_run, seven_lap_run,
    lapcount_corrected_in_race, lapcount_not_corrected_by_noise,
    lapcount_corrected_by_sidebar,
    cup_reset_needs_more_than_one_frame, cup_reset_still_fires_when_sustained,
    hud_dropout_survives, feed_lost_forever_closes_run,
    brief_feed_loss_does_not_close_run, dark_section_confirm_crossmatch,
    scenery_crossmatch_does_not_abort, sustained_cup_screen_aborts,
    quit_to_cup_screen, quit_to_track_confirm, quit_to_character_select,
    pause_resume, long_pause, pause_then_quit, pause_during_countdown,
    missed_go, countdown_vanished_still_aborts,
    restart_without_three, no_restart_from_race_noise,
    ring_exit_genuine, ring_exit_not_at_finish, ring_exit_not_in_tunnel,
    isolated_banner_frames_ignored, real_banner_recorded,
    result_screen_with_stuck_coin_read, result_skipped_keeps_reading,
    grand_prix_does_not_arm, timetrial_arms_without_menu_context,
]


def run() -> int:
    # Record which abort reasons these cases actually drive, so coverage_report
    # can tell "no footage exists for this path" from "no test exists either".
    # Wrapping _close_run is the only place every abort funnels through, so it
    # cannot drift out of date the way a hand-kept list would.
    from livetrial import engine as _eng
    seen: set[str] = set()
    _orig = _eng.Analyzer._close_run

    def _spy(self, aborted, ms, reason=None):
        if aborted and reason:
            seen.add(reason)
        return _orig(self, aborted, ms, reason)

    _eng.Analyzer._close_run = _spy

    failed = 0
    for fn in CASES:
        try:
            errs = fn()
        except Exception as e:  # noqa: BLE001 — a crash is a failure like any other
            import traceback
            errs = [f"exception: {e!r}", traceback.format_exc().splitlines()[-3].strip()]
        if errs:
            failed += 1
            print(f"  FAIL {fn.__name__}")
            for e in errs:
                print(f"         {e}")
        else:
            print(f"  ok   {fn.__name__}")
    _eng.Analyzer._close_run = _orig
    (HERE / "_temporal_coverage.json").write_text(
        json.dumps({"abortReasons": sorted(seen), "cases": len(CASES)}, indent=1),
        encoding="utf-8")
    print(f"\ntemporal regression: {len(CASES) - failed}/{len(CASES)} cases pass")
    print(f"abort paths exercised: {', '.join(sorted(seen)) or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(run())
