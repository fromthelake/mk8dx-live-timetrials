from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import workflow_lab as wl  # noqa: E402

from .contracts import (  # noqa: E402
    WorkflowOcrArtifactFlags,
    WorkflowOcrResult,
    build_field_quality,
    ocr_meta,
    packet_meta,
    resolve_scenario,
    workflow_fields,
    workflow_result_state,
    workflow_valid_fields,
)


DEFAULT_WEBCAM_WORKFLOW = (
    ROOT
    / "runtime"
    / "webcam_experiments"
    / "player_card_node_lab"
    / "workflows"
    / "mk8_webcam_card_ocr_v001.json"
)


@dataclass(frozen=True)
class WorkflowOcrEngineConfig:
    workflow_path: Path = DEFAULT_WEBCAM_WORKFLOW
    execution_mode: str = "production"
    keep_node_packets: bool = False
    collect_profile: bool = False
    debug_artifacts: bool = False
    warm_rfdetr: bool = True


@dataclass(frozen=True)
class WorkflowOcrPrewarmResult:
    attempted: bool
    ok: bool
    already_warmed: bool
    loaded_ms: float = 0.0
    warmup_run_ms: float = 0.0
    rfdetr_needed: bool = False
    rfdetr_warmed: bool = False
    rfdetr_warmup: dict[str, Any] = field(default_factory=dict)
    emitted_result: bool = False
    error: str = ""


RunnerFactory = Callable[[Any], Any]
WorkflowLoader = Callable[[Path], Any]
RfdetrWarmup = Callable[[], Mapping[str, Any]]
RfdetrUsageDetector = Callable[[Any], bool]


def _packet_meta(result: Mapping[str, Any]) -> dict[str, Any]:
    return packet_meta(result)


def _ocr_meta(result: Mapping[str, Any]) -> dict[str, Any]:
    return ocr_meta(result)


def extract_workflow_fields(result: Mapping[str, Any]) -> dict[str, str]:
    return workflow_fields(result)


def extract_valid_fields(result: Mapping[str, Any]) -> dict[str, bool]:
    return workflow_valid_fields(result)


def artifact_flags_from_result(result: Mapping[str, Any]) -> WorkflowOcrArtifactFlags:
    node_packets = result.get("node_packets") if isinstance(result.get("node_packets"), dict) else {}
    stages = result.get("stages") if isinstance(result.get("stages"), dict) else {}
    visual_artifacts = [
        str(name)
        for name in stages
        if any(token in str(name).lower() for token in ("overlay", "patch", "preview", "debug", "visual", "box"))
    ]
    return WorkflowOcrArtifactFlags(
        node_packets_retained=bool(node_packets),
        node_packet_count=len(node_packets),
        visual_artifacts_built=bool(visual_artifacts),
        stage_count=len(stages),
        jsonl_write_attempted=False,
        image_write_attempted=False,
    )


def timing_summary_from_result(result: Mapping[str, Any], *, wall_ms: float) -> dict[str, Any]:
    profile = result.get("profile") if isinstance(result.get("profile"), dict) else {}
    rows = profile.get("rows") if isinstance(profile.get("rows"), list) else []
    node_timings: dict[str, float] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        node = str(row.get("node") or row.get("title") or row.get("id") or "unknown")
        try:
            node_timings[node] = node_timings.get(node, 0.0) + float(row.get("total_ms", 0.0) or 0.0)
        except Exception:
            continue
    return {
        "wall_ms": float(wall_ms),
        "profile_total_ms": float(profile.get("total_ms", 0.0) or 0.0) if profile else 0.0,
        "profile_row_count": len(rows),
        "node_timings": node_timings,
        "profile_rows": rows,
    }


def _count_unknowns(fields: Mapping[str, Any]) -> int:
    return sum(str(value).count("?") for value in fields.values())


def _workflow_uses_rfdetr_safely(workflow: Any) -> bool:
    try:
        return bool(wl.workflow_uses_rfdetr(workflow))
    except Exception:
        return False


def _rfdetr_warmup_ok(payload: Mapping[str, Any]) -> bool:
    status = str(payload.get("status", "") or "").lower()
    if not status:
        return False
    return not status.startswith(("import_failed", "load_failed", "predict_failed"))


def production_step_flags_from_result(result: Mapping[str, Any], fields: Mapping[str, str] | None = None) -> dict[str, dict[str, Any]]:
    meta = packet_meta(result)
    ocr = _ocr_meta(result)
    values = dict(fields or extract_workflow_fields(result))
    auto_roi = meta.get("auto_card_roi") if isinstance(meta.get("auto_card_roi"), dict) else {}
    auto_selected = auto_roi.get("selected") if isinstance(auto_roi.get("selected"), dict) else {}
    auto_rfdetr = auto_roi.get("rfdetr") if isinstance(auto_roi.get("rfdetr"), dict) else {}
    auto_gate = meta.get("auto_card_roi_gate") if isinstance(meta.get("auto_card_roi_gate"), dict) else {}
    rf3 = meta.get("rfdetr_3class") if isinstance(meta.get("rfdetr_3class"), dict) else {}
    refine = meta.get("rfdetr_lap_index_refine") if isinstance(meta.get("rfdetr_lap_index_refine"), dict) else {}
    dynamic = meta.get("dynamic_lap_grid") if isinstance(meta.get("dynamic_lap_grid"), dict) else {}
    conditional_quad = meta.get("conditional_quad_select") if isinstance(meta.get("conditional_quad_select"), dict) else {}
    quad_quality = meta.get("quad_quality_gate") if isinstance(meta.get("quad_quality_gate"), dict) else {}
    quad_recovery = meta.get("quad_recovery_select") if isinstance(meta.get("quad_recovery_select"), dict) else {}
    packet = result.get("packet")
    quad_present = bool(getattr(packet, "quad", None) is not None)

    owner_rows = refine.get("owners") if isinstance(refine.get("owners"), dict) else {}
    matched_lap_indexes = sum(int((owner_meta or {}).get("match_count", 0) or 0) for owner_meta in owner_rows.values() if isinstance(owner_meta, dict))
    dynamic_owners = dynamic.get("owners") if isinstance(dynamic.get("owners"), dict) else {}
    dynamic_matches = sum(int((owner_meta or {}).get("match_count", 0) or 0) for owner_meta in dynamic_owners.values() if isinstance(owner_meta, dict))
    field_refinements = refine.get("field_refinements") if isinstance(refine.get("field_refinements"), dict) else {}

    lap_index_count = int(
        auto_selected.get("lap_index_count")
        or rf3.get("lap_index_count")
        or auto_rfdetr.get("lap_index_count")
        or len(meta.get("rfdetr_lap_index_detections") or [])
        or 0
    )
    owner_box_count = int((auto_rfdetr.get("player_count") or 0) + (auto_rfdetr.get("ghost_count") or 0))
    if not owner_box_count and isinstance(rf3.get("taxonomy"), dict):
        taxonomy = rf3.get("taxonomy") or {}
        owner_box_count = int(taxonomy.get("player_timetrail_box", 0) or 0) + int(taxonomy.get("ghost_timetrail_box", 0) or 0)

    valid_fields = workflow_valid_fields(result)
    valid_count = sum(1 for key, value in values.items() if bool(valid_fields.get(key, "?" not in str(value))))
    unknown_count = _count_unknowns(values)

    return {
        "roi": {
            "ok": bool(auto_selected or auto_gate.get("status") == "pass"),
            "reason": str(auto_selected.get("reason") or auto_gate.get("reason") or ""),
            "lap_index_count": lap_index_count,
            "owner_box_count": owner_box_count,
        },
        "lap_index": {
            "ok": bool(lap_index_count or matched_lap_indexes or dynamic_matches or field_refinements),
            "detected": lap_index_count,
            "matched": int(matched_lap_indexes or dynamic_matches),
            "field_refinements": len(field_refinements),
            "race_key": str(dynamic.get("race_key") or refine.get("race_key") or ocr.get("race_key") or ""),
        },
        "quad": {
            "ok": bool(quad_present or quad_quality.get("passed") or conditional_quad.get("selected_branch") in {"primary", "fallback"}),
            "selected": bool(quad_present),
            "branch": str(conditional_quad.get("selected_branch") or quad_recovery.get("selected_source") or ""),
            "reason": str(conditional_quad.get("reason") or quad_quality.get("reason") or quad_recovery.get("reason") or ""),
            "v6_recovery": str(quad_recovery.get("selected_source") or ""),
        },
        "seven_segment": {
            "ok": bool(values) and unknown_count == 0,
            "field_count": len(values),
            "valid_count": int(valid_count),
            "unknown_count": int(unknown_count),
            "lap_count": ocr.get("active_lap_count") or dynamic.get("active_lap_count"),
            "owners": list(ocr.get("resolved_owners") or dynamic.get("active_owners") or []),
            "message": str(ocr.get("message") or ocr.get("ocr_status") or ""),
        },
        # Kart-configuratie (character/kart/band/glider/vlag + naamstrip) per
        # kaart, herkend uit de asset-iconen — reist mee naar de web-UI.
        "kart_config": ocr.get("kart_config") if isinstance(ocr.get("kart_config"), dict) else {},
    }


class WorkflowOcrEngine:
    """Production wrapper around the protected Workflow Lab OCR runner.

    This class intentionally does not alter workflow nodes or OCR internals. It
    centralizes production defaults and adapts the existing runner result into a
    compact typed object for the later scheduler/consensus/web-service layers.
    """

    def __init__(
        self,
        config: WorkflowOcrEngineConfig | None = None,
        *,
        workflow_loader: WorkflowLoader | None = None,
        runner_factory: RunnerFactory | None = None,
        rfdetr_warmup: RfdetrWarmup | None = None,
        rfdetr_usage_detector: RfdetrUsageDetector | None = None,
    ) -> None:
        self.config = config or WorkflowOcrEngineConfig()
        self._workflow_loader = workflow_loader or wl.load_workflow
        self._runner_factory = runner_factory or (lambda workflow: wl.PipelineRunner(workflow))
        self._rfdetr_warmup = rfdetr_warmup or (lambda: wl.warmup_rfdetr_runtime())
        self._rfdetr_usage_detector = rfdetr_usage_detector or _workflow_uses_rfdetr_safely
        self._workflow: Any | None = None
        self._runner: Any | None = None
        self._prewarmed = False
        self._prewarm_count = 0
        self._prewarm_result: WorkflowOcrPrewarmResult | None = None

    @property
    def workflow(self) -> Any:
        self._ensure_runner()
        return self._workflow

    @property
    def runner(self) -> Any:
        self._ensure_runner()
        return self._runner

    @property
    def is_prewarmed(self) -> bool:
        return self._prewarmed

    @property
    def prewarm_count(self) -> int:
        return self._prewarm_count

    @property
    def prewarm_result(self) -> WorkflowOcrPrewarmResult | None:
        return self._prewarm_result

    def _ensure_runner(self) -> None:
        if self._runner is not None:
            return
        workflow_path = Path(self.config.workflow_path)
        self._workflow = self._workflow_loader(workflow_path)
        self._runner = self._runner_factory(self._workflow)

    def _maybe_prewarm_kart_config(self) -> None:
        """Kart-config v2 (clean assets) op de achtergrond voorwarmen zodat
        het eerste lock-frame van een scan er niet ~2s extra op wacht."""
        try:
            nodes = getattr(self._workflow, "nodes", None) or []
            wants_v2 = any(
                str((getattr(n, "params", None) or {}).get("kart_config_recognition", "off")) == "v2_clean_assets"
                for n in nodes
            )
            if not wants_v2 or getattr(self, "_kart_config_prewarm_started", False):
                return
            self._kart_config_prewarm_started = True
            threading.Thread(target=wl.prewarm_kart_config_v2, daemon=True).start()
        except Exception:  # noqa: BLE001 - warmup mag de prewarm nooit breken
            pass

    def prewarm(
        self,
        image: Any | None = None,
        *,
        label: str = "_prewarm",
        raise_on_error: bool = False,
    ) -> WorkflowOcrPrewarmResult:
        """Load the workflow/runner and optionally run a caller-supplied frame.

        The optional frame pass is only for warming model/runtime caches. Its OCR
        output is deliberately discarded and never returned as a candidate result.
        """

        if self._prewarmed and self._prewarm_result is not None:
            return WorkflowOcrPrewarmResult(
                attempted=False,
                ok=True,
                already_warmed=True,
                loaded_ms=0.0,
                warmup_run_ms=0.0,
                rfdetr_needed=self._prewarm_result.rfdetr_needed,
                rfdetr_warmed=self._prewarm_result.rfdetr_warmed,
                rfdetr_warmup=dict(self._prewarm_result.rfdetr_warmup),
                emitted_result=False,
            )
        start = time.perf_counter()
        rfdetr_needed = False
        rfdetr_warmup: dict[str, Any] = {}
        rfdetr_warmed = False
        try:
            self._ensure_runner()
            loaded_ms = (time.perf_counter() - start) * 1000.0
            self._maybe_prewarm_kart_config()
            rfdetr_needed = bool(self.config.warm_rfdetr and self._rfdetr_usage_detector(self._workflow))
            if rfdetr_needed:
                rfdetr_warmup = dict(self._rfdetr_warmup())
                rfdetr_warmed = _rfdetr_warmup_ok(rfdetr_warmup)
                if not rfdetr_warmed:
                    raise RuntimeError(f"RF-DETR warmup failed: {rfdetr_warmup.get('status', 'unknown')}")
            run_ms = 0.0
            if image is not None:
                run_start = time.perf_counter()
                self._runner.run_one(
                    label,
                    image,
                    execution_mode=self.config.execution_mode,
                    collect_profile=False,
                    keep_node_packets=False,
                )
                run_ms = (time.perf_counter() - run_start) * 1000.0
            self._prewarm_count += 1
            self._prewarmed = True
            self._prewarm_result = WorkflowOcrPrewarmResult(
                attempted=True,
                ok=True,
                already_warmed=False,
                loaded_ms=float(loaded_ms),
                warmup_run_ms=float(run_ms),
                rfdetr_needed=bool(rfdetr_needed),
                rfdetr_warmed=bool(rfdetr_warmed),
                rfdetr_warmup=rfdetr_warmup,
                emitted_result=False,
            )
            return self._prewarm_result
        except Exception as exc:
            self._prewarmed = False
            self._prewarm_result = WorkflowOcrPrewarmResult(
                attempted=True,
                ok=False,
                already_warmed=False,
                loaded_ms=(time.perf_counter() - start) * 1000.0,
                rfdetr_needed=bool(rfdetr_needed),
                rfdetr_warmed=bool(rfdetr_warmed),
                rfdetr_warmup=rfdetr_warmup,
                emitted_result=False,
                error=f"{type(exc).__name__}: {exc}",
            )
            if raise_on_error:
                raise
            return self._prewarm_result

    def run_frame(
        self,
        label: str,
        image: Any,
        *,
        collect_profile: bool | None = None,
        include_raw_result: bool | None = None,
    ) -> WorkflowOcrResult:
        self._ensure_runner()
        profile_enabled = self.config.collect_profile if collect_profile is None else bool(collect_profile)
        retain_raw = bool(include_raw_result) if include_raw_result is not None else bool(profile_enabled or self.config.debug_artifacts)
        keep_node_packets = bool(self.config.keep_node_packets or self.config.debug_artifacts)
        start = time.perf_counter()
        result = self._runner.run_one(
            label,
            image,
            execution_mode=self.config.execution_mode,
            collect_profile=profile_enabled,
            keep_node_packets=keep_node_packets,
        )
        wall_ms = (time.perf_counter() - start) * 1000.0
        return self._adapt_result(label, result, wall_ms=wall_ms, include_raw_result=retain_raw)

    def _adapt_result(
        self,
        label: str,
        result: Mapping[str, Any],
        *,
        wall_ms: float,
        include_raw_result: bool,
    ) -> WorkflowOcrResult:
        ocr = _ocr_meta(result)
        fields = extract_workflow_fields(result)
        scenario = resolve_scenario(result, fields)
        workflow_name = str(getattr(self._workflow, "name", "") or "")
        return WorkflowOcrResult(
            state=workflow_result_state(scenario, fields),
            scenario=scenario,
            field_quality=build_field_quality(result, fields),
            label=str(label),
            fields=fields,
            timings=self._with_engine_timings(timing_summary_from_result(result, wall_ms=wall_ms)),
            artifact_flags=artifact_flags_from_result(result),
            execution_mode=str(self.config.execution_mode),
            workflow_name=workflow_name,
            rejection_reason=str(ocr.get("message") or ocr.get("rejection_reason") or ""),
            step_flags=production_step_flags_from_result(result, fields),
            raw_result_ref=result if include_raw_result else None,
        )

    def _with_engine_timings(self, timings: dict[str, Any]) -> dict[str, Any]:
        out = dict(timings)
        out["engine_prewarmed"] = bool(self._prewarmed)
        out["engine_prewarm_count"] = int(self._prewarm_count)
        if self._prewarm_result is not None:
            out["engine_prewarm"] = {
                "ok": self._prewarm_result.ok,
                "attempted": self._prewarm_result.attempted,
                "already_warmed": self._prewarm_result.already_warmed,
                "loaded_ms": self._prewarm_result.loaded_ms,
                "warmup_run_ms": self._prewarm_result.warmup_run_ms,
                "rfdetr_needed": self._prewarm_result.rfdetr_needed,
                "rfdetr_warmed": self._prewarm_result.rfdetr_warmed,
                "rfdetr_warmup": dict(self._prewarm_result.rfdetr_warmup),
                "emitted_result": self._prewarm_result.emitted_result,
                "error": self._prewarm_result.error,
            }
        return out
