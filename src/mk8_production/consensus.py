from __future__ import annotations

import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Literal

from .contracts import ResolvedScenario, WorkflowOcrResult

ConsensusState = Literal["NO_SCREEN", "AIMING", "ANALYZING", "NEEDS_REPOSITION", "LOCKED", "ERROR"]

TIME_RE = re.compile(r"^\d:\d{2}\.\d{3}$")


@dataclass(frozen=True)
class ConsensusConfig:
    min_frames: int = 12
    min_field_support: int = 5
    min_field_margin: int = 2
    # Exact-0 (2026-07-05, docs/zelfbewijs_validatie_principes.md): MK8-laps
    # sommeren exact tot het totaal. Een tolerantie accepteert precies de
    # kleinste digit-fouten die de som juist moet vangen, en levert niets op
    # (een correcte read is exact). Tolerantie alleen nog als expliciete keuze.
    total_lap_tolerance_ms: int = 0
    # Route-trust (2026-07-03 promotion): fields whose per-frame quality marks
    # trust == "refined" came from the guarded refinement fallback (repair
    # quality ~40-60% on hard frames vs zero-wrong for fast-gate fields).
    # A value supported only by refined votes needs stronger agreement before
    # it counts as stable. Fields with enough FAST votes keep the thresholds
    # above unchanged.
    refined_min_field_support: int = 8
    refined_min_field_margin: int = 4
    # Bewijsladder (2026-07-05, docs/zelfbewijs_validatie_principes.md):
    # "off" = klassiek gedrag (alleen veld-stemming); "v1" = de eerste
    # rekenkundig kloppende read wint — direct (som rauw sluitend, 1 frame kan
    # volstaan) -> bevestigd-na-reparatie (één byte-gelijk vervolgframe) ->
    # slot-samenstelling (digit-stemmen per positie) -> veld-stemming (vangnet).
    ladder_mode: str = "off"
    ladder_max_frames: int = 10
    slot_min_votes: int = 2


@dataclass(frozen=True)
class ConsensusSnapshot:
    state: ConsensusState
    progress_pct: int
    scenario: ResolvedScenario | None
    fields: dict[str, str]
    field_votes: dict[str, list[tuple[str, int]]]
    quality_reason: str = ""
    locked_at: float | None = None
    result_key: str = ""
    rejection_reason: str = ""
    total_lap_sanity: dict[str, Any] = field(default_factory=dict)
    # Welk bewijs de lock droeg: direct_lap_som / bevestigd_na_reparatie /
    # slot_samenstelling / veld_stemming. Elk resultaat is zo herleidbaar.
    accept_path: str = ""


def parse_time_ms(value: str | None) -> int | None:
    text = str(value or "")
    if not TIME_RE.match(text):
        return None
    mins = int(text[0])
    secs = int(text[2:4])
    millis = int(text[5:8])
    return ((mins * 60) + secs) * 1000 + millis


def format_time_ms(ms: int) -> str:
    ms = max(0, int(ms))
    mins = ms // 60000
    rem = ms % 60000
    secs = rem // 1000
    millis = rem % 1000
    return f"{mins}:{secs:02d}.{millis:03d}"


def scenario_key(scenario: ResolvedScenario | None) -> str:
    if scenario is None:
        return ""
    return "|".join(
        [
            str(scenario.lap_count or ""),
            "p1" if scenario.has_player else "p0",
            "g1" if scenario.has_ghost else "g0",
            str(scenario.player_position),
            str(scenario.ghost_position),
        ]
    )


def total_lap_sanity(fields: dict[str, str], scenario: ResolvedScenario, tolerance_ms: int = 25) -> tuple[bool, dict[str, Any]]:
    if scenario.lap_count not in {3, 7}:
        return False, {"ok": False, "reason": "unknown_lap_count"}
    owners = ["player"] + (["ghost"] if scenario.has_ghost else [])
    detail: dict[str, Any] = {"ok": True, "owners": {}}
    for owner in owners:
        total_key = f"{owner}_total"
        lap_keys = [f"{owner}_lap_{idx}" for idx in range(1, int(scenario.lap_count) + 1)]
        total = parse_time_ms(fields.get(total_key))
        laps = [parse_time_ms(fields.get(key)) for key in lap_keys]
        if total is None or any(value is None for value in laps):
            detail["ok"] = False
            detail["owners"][owner] = {"ok": False, "reason": "missing_or_invalid_time"}
            continue
        lap_sum = sum(int(value) for value in laps if value is not None)
        delta = int(total) - int(lap_sum)
        owner_ok = abs(delta) <= int(tolerance_ms)
        detail["owners"][owner] = {
            "ok": bool(owner_ok),
            "total": fields.get(total_key),
            "lap_sum": format_time_ms(lap_sum),
            "delta_ms": int(delta),
            "tolerance_ms": int(tolerance_ms),
        }
        if not owner_ok:
            detail["ok"] = False
    return bool(detail["ok"]), detail


class ConsensusSession:
    def __init__(self, config: ConsensusConfig | None = None) -> None:
        self.config = config or ConsensusConfig()
        self._scenario: ResolvedScenario | None = None
        self._scenario_key = ""
        self._field_votes: dict[str, Counter[str]] = defaultdict(Counter)
        self._field_fast_votes: dict[str, Counter[str]] = defaultdict(Counter)
        self._field_quality: dict[str, Counter[str]] = defaultdict(Counter)
        self._frames = 0
        self._locked_snapshot: ConsensusSnapshot | None = None
        self._state: ConsensusState = "NO_SCREEN"
        self._last_reason = ""
        self._ladder_reads: list[dict[str, str]] = []
        self._ladder_repaired: list[dict[str, str]] = []

    @property
    def state(self) -> ConsensusState:
        return self._state

    @property
    def locked(self) -> bool:
        return self._locked_snapshot is not None

    @property
    def locked_snapshot(self) -> ConsensusSnapshot | None:
        return self._locked_snapshot

    def reset(self, reason: str = "reset") -> ConsensusSnapshot:
        self._scenario = None
        self._scenario_key = ""
        self._field_votes.clear()
        self._field_fast_votes.clear()
        self._field_quality.clear()
        self._frames = 0
        self._locked_snapshot = None
        self._state = "NO_SCREEN"
        self._last_reason = str(reason)
        self._ladder_reads.clear()
        self._ladder_repaired.clear()
        return self.snapshot(state="NO_SCREEN", quality_reason=reason)

    def update(self, result: WorkflowOcrResult | None, *, quality_reason: str = "") -> ConsensusSnapshot:
        if result is None:
            return self.reset(quality_reason or "screen_missing")
        if result.state == "ERROR":
            self._state = "ERROR"
            self._last_reason = result.rejection_reason or quality_reason or "workflow_error"
            return self.snapshot(state="ERROR", quality_reason=self._last_reason)
        if result.state == "REJECTED" or result.scenario.rejection_reason:
            reason = result.rejection_reason or result.scenario.rejection_reason or quality_reason or "rejected"
            if reason == "missing_time_fields":
                return self.reset(reason)
            self._state = "NEEDS_REPOSITION"
            self._last_reason = reason
            return self.snapshot(state="NEEDS_REPOSITION", quality_reason=reason, rejection_reason=reason)

        key = scenario_key(result.scenario)
        if key != self._scenario_key:
            self._field_votes.clear()
            self._field_fast_votes.clear()
            self._field_quality.clear()
            self._frames = 0
            self._locked_snapshot = None
            self._scenario = result.scenario
            self._scenario_key = key
            self._ladder_reads.clear()
            self._ladder_repaired.clear()

        self._state = "ANALYZING"
        self._frames += 1
        self._scenario = result.scenario
        self._last_reason = quality_reason
        for field_name in result.scenario.required_fields:
            value = result.fields.get(field_name)
            quality = result.field_quality.get(field_name, {})
            valid = bool(quality.get("valid", False)) and parse_time_ms(value) is not None
            if value and valid:
                self._field_votes[field_name][str(value)] += 1
                # Missing trust info counts as fast (single-flow/back-compat:
                # those modes only emit strict-gate fields).
                if str(quality.get("trust", "") or "") != "refined":
                    self._field_fast_votes[field_name][str(value)] += 1
            elif value:
                self._field_quality[field_name][str(value)] += 1

        if str(self.config.ladder_mode) == "v1" and self._locked_snapshot is None:
            ladder_lock = self._ladder_update(result)
            if ladder_lock is not None:
                return ladder_lock

        candidate_fields, unresolved = self._stable_fields()
        sanity_ok, sanity = (
            total_lap_sanity(candidate_fields, result.scenario, self.config.total_lap_tolerance_ms)
            if len(candidate_fields) == len(result.scenario.required_fields)
            else (False, {"ok": False, "reason": "required_fields_unresolved"})
        )
        if unresolved:
            self._state = "ANALYZING" if self._frames < int(self.config.min_frames) else "NEEDS_REPOSITION"
            return self.snapshot(
                state=self._state,
                fields=candidate_fields,
                quality_reason="field_votes_unstable",
                rejection_reason="field_votes_unstable",
                total_lap_sanity=sanity,
            )
        if self._frames < int(self.config.min_frames):
            return self.snapshot(state="ANALYZING", fields=candidate_fields, quality_reason="collecting_consensus", total_lap_sanity=sanity)
        if not sanity_ok:
            self._state = "NEEDS_REPOSITION"
            return self.snapshot(
                state="NEEDS_REPOSITION",
                fields=candidate_fields,
                quality_reason="total_lap_sanity_failed",
                rejection_reason="total_lap_sanity_failed",
                total_lap_sanity=sanity,
            )

        if self._locked_snapshot is None:
            self._state = "LOCKED"
            self._locked_snapshot = self.snapshot(
                state="LOCKED",
                fields=candidate_fields,
                quality_reason="locked",
                locked_at=time.time(),
                total_lap_sanity=sanity,
                accept_path="veld_stemming",
            )
        return self._locked_snapshot

    def _ladder_lock(self, fields: dict[str, str], sanity: dict[str, Any], accept_path: str) -> ConsensusSnapshot:
        self._state = "LOCKED"
        self._locked_snapshot = self.snapshot(
            state="LOCKED",
            fields=fields,
            quality_reason="locked",
            locked_at=time.time(),
            total_lap_sanity=sanity,
            accept_path=accept_path,
        )
        return self._locked_snapshot

    def _ladder_update(self, result: WorkflowOcrResult) -> ConsensusSnapshot | None:
        """Bewijsladder (docs/zelfbewijs_validatie_principes.md): de eerste
        rekenkundig kloppende read wint. De som is EXACT (tolerantie 0) en
        moet voor ALLE aanwezige kaarten sluiten — een deels gelezen kaart
        (owner-null) mag nooit meeliften op de andere. Reparatie-gedragen
        sommen zijn indirecter bewijs en vragen één byte-gelijk vervolgframe."""
        required = list(result.scenario.required_fields)
        if not required:
            return None
        # Rauwe reads bewaren voor het per-slot-bewijs; ook onvolledige frames
        # (met '?') dragen daar per digit-positie aan bij.
        raw_read = {name: str(result.fields.get(name) or "") for name in required if result.fields.get(name)}
        if raw_read:
            self._ladder_reads.append(raw_read)
            if len(self._ladder_reads) > int(self.config.ladder_max_frames):
                self._ladder_reads.pop(0)
        frame_fields: dict[str, str] = {}
        for name in required:
            value = str(result.fields.get(name) or "")
            quality = result.field_quality.get(name, {})
            if parse_time_ms(value) is None or not bool(quality.get("valid", False)):
                continue
            frame_fields[name] = value
        if len(frame_fields) == len(required):
            sums_ok, sanity = total_lap_sanity(frame_fields, result.scenario, 0)
            if sums_ok:
                repaired = any(bool(result.field_quality.get(name, {}).get("repaired")) for name in required)
                if not repaired:
                    return self._ladder_lock(frame_fields, sanity, "direct_lap_som")
                if any(prev == frame_fields for prev in self._ladder_repaired):
                    return self._ladder_lock(frame_fields, sanity, "bevestigd_na_reparatie")
                self._ladder_repaired.append(dict(frame_fields))
        composed = self._compose_slots(required)
        if composed is not None:
            sums_ok, sanity = total_lap_sanity(composed, result.scenario, 0)
            if sums_ok:
                return self._ladder_lock(composed, sanity, "slot_samenstelling")
        return None

    def _compose_slots(self, required: list[str]) -> dict[str, str] | None:
        """Per-slot bewijs over frames: stem per digit-POSITIE, '?' onthoudt
        zich. Een ONWEERSPROKEN digit telt met één stem (complementaire schade:
        frame A gloed op het totaal, frame B op een lap — elke digit is dan
        maar één keer leesbaar); bij TEGENSPRAAK is een meerderheid van
        >= slot_min_votes vereist. De veiligheid komt van de exacte som van de
        aanroeper — die voorkomt frankenstein-samenstellingen."""
        min_votes = int(self.config.slot_min_votes)
        if len(self._ladder_reads) < 2:
            return None
        out: dict[str, str] = {}
        for name in required:
            vals = [read[name] for read in self._ladder_reads if len(str(read.get(name) or "")) == 8]
            if not vals:
                return None
            chars: list[str] = []
            for pos in range(8):
                counter = Counter(v[pos] for v in vals if v[pos] != "?")
                if not counter:
                    return None
                ranked = counter.most_common()
                ch, votes = ranked[0]
                second = ranked[1][1] if len(ranked) > 1 else 0
                if second and (votes < min_votes or votes <= second):
                    return None
                chars.append(ch)
            composed = "".join(chars)
            if parse_time_ms(composed) is None:
                return None
            out[name] = composed
        return out

    def _field_leader(self, field_name: str) -> tuple[str, bool] | None:
        """Leading value for a field and whether it is stable.

        A value backed by enough FAST votes uses the normal thresholds. A value
        carried only (or mostly) by refined-route votes must clear the stricter
        refined thresholds — guarded-repair errors are frame-local and should
        not survive this bar, while genuine repairs repeat consistently.
        """
        votes = self._field_votes.get(field_name, Counter())
        if not votes:
            return None
        ranked = votes.most_common()
        value, support = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0
        margin = int(support) - int(second)
        fast_support = int(self._field_fast_votes.get(field_name, Counter()).get(value, 0))
        if fast_support >= int(self.config.min_field_support):
            stable = margin >= int(self.config.min_field_margin)
        else:
            stable = (
                int(support) >= int(self.config.refined_min_field_support)
                and margin >= int(self.config.refined_min_field_margin)
            )
        return str(value), bool(stable)

    def _stable_fields(self) -> tuple[dict[str, str], list[str]]:
        fields: dict[str, str] = {}
        unresolved: list[str] = []
        required = self._scenario.required_fields if self._scenario is not None else ()
        for field_name in required:
            leader = self._field_leader(field_name)
            if leader is None:
                unresolved.append(field_name)
                continue
            value, stable = leader
            if not stable:
                unresolved.append(field_name)
            fields[field_name] = value
        return fields, unresolved

    def _progress_pct(self, fields: dict[str, str], sanity: dict[str, Any] | None = None) -> int:
        if self._locked_snapshot is not None or self._state == "LOCKED":
            return 100
        if self._scenario is None or not self._scenario.required_fields:
            return 0
        required = list(self._scenario.required_fields)
        required_count = max(1, len(required))
        present_ratio = len([field for field in required if self._field_votes.get(field)]) / required_count
        stable_count = 0
        for field in required:
            leader = self._field_leader(field)
            if leader is not None and leader[1]:
                stable_count += 1
        stable_ratio = stable_count / required_count
        frame_ratio = min(1.0, self._frames / max(1, int(self.config.min_frames)))
        sanity_bonus = 1.0 if sanity and sanity.get("ok") else 0.0
        progress = int(round((present_ratio * 25.0) + (stable_ratio * 45.0) + (frame_ratio * 20.0) + (sanity_bonus * 10.0)))
        return min(99, max(0, progress))

    def snapshot(
        self,
        *,
        state: ConsensusState | None = None,
        fields: dict[str, str] | None = None,
        quality_reason: str = "",
        locked_at: float | None = None,
        rejection_reason: str = "",
        total_lap_sanity: dict[str, Any] | None = None,
        accept_path: str = "",
    ) -> ConsensusSnapshot:
        out_fields = dict(fields or {})
        vote_rows = {field: [(str(value), int(count)) for value, count in votes.most_common(5)] for field, votes in self._field_votes.items()}
        active_state = state or self._state
        result_key = self._scenario_key
        sanity = total_lap_sanity or {}
        # Her-snapshots van de LOCK (state-endpoint, post-lock-frames) moeten
        # het bewijspad en de som-details blijven dragen — maar alléén voor
        # LOCKED-states: een latere weigering mag niet het pad van een oude
        # lock lenen (gemeten verwarring tijdens de telefoontest).
        if self._locked_snapshot is not None and active_state == "LOCKED":
            accept_path = accept_path or self._locked_snapshot.accept_path
            sanity = sanity or dict(self._locked_snapshot.total_lap_sanity)
        return ConsensusSnapshot(
            state=active_state,
            progress_pct=self._progress_pct(out_fields, sanity),
            scenario=self._scenario,
            fields=out_fields,
            field_votes=vote_rows,
            quality_reason=quality_reason or self._last_reason,
            locked_at=locked_at,
            result_key=result_key,
            rejection_reason=rejection_reason,
            total_lap_sanity=sanity,
            accept_path=accept_path,
        )
