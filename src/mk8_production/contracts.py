from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

WorkflowResultState = Literal["CANDIDATE", "REJECTED", "ERROR"]


@dataclass(frozen=True)
class WorkflowOcrArtifactFlags:
    node_packets_retained: bool = False
    node_packet_count: int = 0
    visual_artifacts_built: bool = False
    stage_count: int = 0
    jsonl_write_attempted: bool = False
    image_write_attempted: bool = False


@dataclass(frozen=True)
class ResolvedScenario:
    lap_count: int | None
    has_player: bool
    has_ghost: bool
    player_position: str
    ghost_position: str
    required_fields: tuple[str, ...]
    optional_fields: tuple[str, ...]
    confidence: float
    rejection_reason: str = ""


@dataclass(frozen=True)
class WorkflowOcrResult:
    state: WorkflowResultState
    scenario: ResolvedScenario
    fields: dict[str, str]
    field_quality: dict[str, dict[str, Any]]
    timings: dict[str, Any]
    artifact_flags: WorkflowOcrArtifactFlags
    execution_mode: str
    workflow_name: str
    label: str = ""
    rejection_reason: str = ""
    step_flags: dict[str, dict[str, Any]] = field(default_factory=dict)
    raw_result_ref: Any | None = field(default=None, repr=False, compare=False)

    @property
    def field_count(self) -> int:
        return len(self.fields)


def packet_meta(result: Mapping[str, Any]) -> dict[str, Any]:
    packet = result.get("packet")
    meta = getattr(packet, "meta", {}) if packet is not None else {}
    return meta if isinstance(meta, dict) else {}


def ocr_meta(result: Mapping[str, Any]) -> dict[str, Any]:
    meta = packet_meta(result)
    ocr = meta.get("seven_segment_ocr") if isinstance(meta.get("seven_segment_ocr"), dict) else {}
    return ocr if isinstance(ocr, dict) else {}


def workflow_fields(result: Mapping[str, Any]) -> dict[str, str]:
    raw = ocr_meta(result).get("fields")
    if not isinstance(raw, dict):
        return {}
    return {str(key): str(value) for key, value in raw.items()}


def workflow_valid_fields(result: Mapping[str, Any]) -> dict[str, bool]:
    raw = ocr_meta(result).get("valid_fields")
    if not isinstance(raw, dict):
        return {}
    return {str(key): bool(value) for key, value in raw.items()}


def required_time_fields(lap_count: int, *, has_player: bool, has_ghost: bool) -> tuple[str, ...]:
    fields: list[str] = []
    for owner, enabled in (("player", has_player), ("ghost", has_ghost)):
        if not enabled:
            continue
        fields.append(f"{owner}_total")
        fields.extend(f"{owner}_lap_{idx}" for idx in range(1, int(lap_count) + 1))
    return tuple(fields)


def workflow_field_trust(result: Mapping[str, Any], fields: Mapping[str, str] | None = None) -> dict[str, str]:
    """Per-field trust derived from the probe's fast-route meta.

    "fast": the field came from the strict per-owner panel-normalized gate
    (measured zero-wrong on the webcam corpus and coco benchmarks).
    "refined": the field was filled by the guarded refinement fallback for an
    untrusted owner (repair quality ~40-60% on hard frames) — the live
    consensus layer should demand stronger multi-frame agreement for these.
    Absent route meta (e.g. panel_normalized_only research mode) yields an
    empty map; consumers treat missing trust as "fast" for back-compat, which
    is correct because that mode only emits strict-gate fields.
    """
    values = dict(fields or workflow_fields(result))
    route = ocr_meta(result).get("standard_grid_fast_route")
    if not isinstance(route, dict) or not values:
        return {}
    reason = str(route.get("reason") or "")
    if not reason:
        return {}
    if reason == "accepted_by_internal_panel_normalized_gate":
        return {str(key): "fast" for key in values}
    trusted_owners = {
        str(owner)
        for owner in (route.get("trusted_owners_applied") or route.get("trusted_owners") or [])
        if owner
    }
    trust: dict[str, str] = {}
    for key in values:
        owner = str(key).split("_", 1)[0]
        trust[str(key)] = "fast" if owner in trusted_owners else "refined"
    return trust


def workflow_lap_sum_repairs(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """R1/R2-reparaties uit de engine (`seven_segment_ocr.lap_sum_repair`).

    Een gerepareerd veld sluit de lap-som per constructie; de consensus-ladder
    moet dat kunnen onderscheiden van een rauw sluitende read (tier direct vs
    bevestigd-na-reparatie, zie docs/zelfbewijs_validatie_principes.md)."""
    raw = ocr_meta(result).get("lap_sum_repair")
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


def build_field_quality(result: Mapping[str, Any], fields: Mapping[str, str] | None = None) -> dict[str, dict[str, Any]]:
    values = dict(fields or workflow_fields(result))
    valid = workflow_valid_fields(result)
    trust = workflow_field_trust(result, values)
    repaired_fields = {str(item.get("field") or "") for item in workflow_lap_sum_repairs(result)}
    quality: dict[str, dict[str, Any]] = {}
    for key, value in values.items():
        quality[str(key)] = {
            "valid": bool(valid.get(str(key), False)) if valid else "?" not in str(value),
            "unknown_count": str(value).count("?"),
            "value_length": len(str(value)),
            "trust": trust.get(str(key), ""),
            "repaired": str(key) in repaired_fields,
        }
    return quality


def resolve_scenario(result: Mapping[str, Any], fields: Mapping[str, str] | None = None) -> ResolvedScenario:
    meta = packet_meta(result)
    ocr = ocr_meta(result)
    dynamic = meta.get("dynamic_lap_grid") if isinstance(meta.get("dynamic_lap_grid"), dict) else {}
    canonical = meta.get("canonical_align") if isinstance(meta.get("canonical_align"), dict) else {}
    values = dict(fields or workflow_fields(result))

    field_owners = {key.split("_", 1)[0] for key in values if "_" in key}
    evidence_owners = set(str(owner) for owner in (ocr.get("resolved_owners") or dynamic.get("active_owners") or []) if owner)
    owners = field_owners | evidence_owners
    has_player = "player" in owners
    has_ghost = "ghost" in owners

    max_lap = 0
    for key in values:
        marker = "_lap_"
        if marker not in key:
            continue
        try:
            max_lap = max(max_lap, int(str(key).rsplit(marker, 1)[1]))
        except Exception:
            continue

    lap_count_raw = ocr.get("active_lap_count") or dynamic.get("active_lap_count") or 0
    try:
        lap_count = int(lap_count_raw)
    except Exception:
        lap_count = 0
    if lap_count not in {3, 7}:
        lap_count = 7 if max_lap >= 7 else 3 if max_lap >= 1 else 0

    player_position = "unknown"
    ghost_position = "none" if not has_ghost else "unknown"
    yellow_slot = str(canonical.get("yellow_player_slot") or "").lower()
    if yellow_slot in {"top", "bottom"}:
        player_position = yellow_slot
        if has_ghost:
            ghost_position = "bottom" if yellow_slot == "top" else "top"
    semantic = ocr.get("semantic_owner_mapping") if isinstance(ocr.get("semantic_owner_mapping"), dict) else {}
    player_semantic = semantic.get("player") if isinstance(semantic.get("player"), dict) else {}
    ghost_semantic = semantic.get("ghost") if isinstance(semantic.get("ghost"), dict) else {}
    player_position = str(player_semantic.get("position") or player_position)
    if has_ghost:
        ghost_position = str(ghost_semantic.get("position") or ghost_position)

    rejection_reason = ""
    if not values:
        rejection_reason = "missing_time_fields"
    elif lap_count not in {3, 7}:
        rejection_reason = "unresolved_lap_count"
    elif not has_player:
        rejection_reason = "missing_player_evidence"

    required = required_time_fields(lap_count, has_player=has_player, has_ghost=has_ghost) if lap_count in {3, 7} else ()
    optional = tuple(sorted(set(values) - set(required)))

    confidence = 0.0
    if lap_count in {3, 7}:
        confidence += 0.35
    if has_player:
        confidence += 0.3
    if values:
        confidence += 0.15
    if has_ghost:
        confidence += 0.05
    if player_position in {"top", "bottom"}:
        confidence += 0.05
    if required and set(required) <= set(values):
        confidence += 0.1
    if rejection_reason:
        confidence = min(confidence, 0.4)

    return ResolvedScenario(
        lap_count=lap_count if lap_count in {3, 7} else None,
        has_player=bool(has_player),
        has_ghost=bool(has_ghost),
        player_position=player_position,
        ghost_position=ghost_position,
        required_fields=required,
        optional_fields=optional,
        confidence=round(min(confidence, 1.0), 3),
        rejection_reason=rejection_reason,
    )


def workflow_result_state(scenario: ResolvedScenario, fields: Mapping[str, str]) -> WorkflowResultState:
    if scenario.rejection_reason or not fields:
        return "REJECTED"
    return "CANDIDATE"
