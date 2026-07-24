from __future__ import annotations

import os
import platform
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Literal, Protocol

import cv2
import numpy as np

from .camera_gate import Layer0CameraGate, Layer0GateConfig
from .consensus import ConsensusConfig, ConsensusSession, ConsensusSnapshot
from .contracts import WorkflowOcrResult
from .frame_scheduler import FrameJob, FrameScheduler, FrameSchedulerConfig
from .layer0_scheduler import Layer0ScheduledOcrController
from .workflow_ocr_engine import WorkflowOcrEngine


class FrameSource(Protocol):
    def open(self) -> None: ...

    def read(self) -> tuple[bool, np.ndarray | None]: ...

    def close(self) -> None: ...


class OcrEngineLike(Protocol):
    def prewarm(self, image: Any | None = None, *, label: str = "_prewarm", raise_on_error: bool = False) -> Any: ...

    def run_frame(self, label: str, image: Any, *, collect_profile: bool | None = None, include_raw_result: bool | None = None) -> WorkflowOcrResult: ...


StateCallback = Callable[[dict[str, Any]], None]
CameraSourceKind = Literal["camera_index", "dshow_name", "video_file", "browser_upload"]
BASELINE_EXACT_MODE = "baseline_exact"
# Bewijsladder aan voor de telefoon-burst (Fase 1-2 promotieplan): de eerste
# rekenkundig kloppende read lockt — vaak frame 1 — en de resterende
# burst-frames worden door post_lock_policy="reuse" geabsorbeerd. min_frames
# blijft het vangnet voor de veld-stemming (tier 3).
BROWSER_BURST_CONSENSUS = ConsensusConfig(min_frames=5, min_field_support=3, min_field_margin=1, ladder_mode="v1")
# Two-phase pass-1 QuadSelect-kandidaat-cap: een schone kaart geeft 1 kandidaat;
# een rommelig/gedraaid frame vult de clusterpools (honderden kandidaten, ~4-5s).
# Cap=16 laat schone frames onaangeroerd (corpus 960/960 byte-identiek) en
# begrenst het malen. Pass 2 (escalatie) zet de cap terug op 0 (volle zoektocht).
PASS1_QUAD_MAX_CANDIDATES = 16
# Two-phase pass-1 morfologie-cap: elke staged-morfologie-poging is een VOLLE
# pipeline-pass (~1-3s). Op echte telefoonframes lockt ~79% al op poging 1;
# poging 2-3 zijn de trage staart (p90 4.6s -> 2.4s bij cap=1). Pass 2 (escalatie)
# zet dit terug op 0 = alle pogingen, zodat de 4/19 multi-poging-locks niet
# verloren gaan (alleen uitgesteld naar de escalatie).
PASS1_MORPH_MAX_ATTEMPTS = 1
# Escalatie ("langzame modus"): de detector-keten-retry (adaptive->saliency,
# lap-som-gated; zie SaliencyQuadRefine/staged_saliency_quad_retry) doet op de
# holdout-condities het echte herstelwerk. Alleen actief in pass 2; op een
# workflow zonder SaliencyQuadRefine-node (productie-v001) is de param inert.
ESCALATION_SALIENCY_QUAD_RETRY = "v2_chain"
# Hard wall-clock-budget per geescaleerd frame (gebruikersbudget ~5 s): begrenst
# de staged machinerie inclusief retries; 0 in pass 1 = onbegrensd/byte-identiek
# (pass 1 is al gecapt via attempts/kandidaten).
# Env-overridebaar voor budget-experimenten (gebruiker 2026-07-14: budget
# ruim zetten, ladder-timings live meten, daarna het echte budget op data
# kiezen i.p.v. op gevoel).
ESCALATION_STAGED_TIME_BUDGET_MS = int(os.environ.get("MK8_ESCALATION_BUDGET_MS", "5000") or 5000)
# Ghost-anker-quad-retry (taak #37): korte player-poging -> fast ghost-poging ->
# volgende frame. De detectie (~20ms, 0 false positives op ghost-loze frames) is
# de poortwachter; de retry-pass zelf is altijd EEN fast pass (clone: morph-cap 1,
# beeldretries uit). In pass 1 gebudgetteerd zodat een faalframe nooit blijft
# hangen; in de escalatie valt hij onder het bestaande 5s-budget.
PASS1_GHOST_ANCHOR_RETRY = "v1"
ESCALATION_GHOST_ANCHOR_RETRY = "v1"
# Pass-1-budget: met retries uit en morph-cap 1 begrenst dit budget UITSLUITEND
# de ghost-anker-retry (er valt verder niets te cappen) — pass 1 blijft voor de
# rest byte-identiek. 3500 ms ~= 1 player-pass + 1 ghost-pass + marge.
PASS1_STAGED_TIME_BUDGET_MS = int(os.environ.get("MK8_PASS1_BUDGET_MS", "3500") or 3500)
# Fast escalatie (gebruikersfilosofie 2026-07-12: "fast yellow box + fast ghost
# moet al succesvol zijn, anders afbreken — de winst zit in een betere foto"):
# ook geescaleerde frames draaien GECAPTE passes. De oude ontkapte volle
# zoektocht kostte op een woestijnframe 12,5s voor poging 1 alleen — het
# 5s-budget kan een lopende pass niet afbreken, dus ghost/saliency kwamen er
# nooit aan toe. Het herstelwerk hoort bij de retries (ghost eerst, dan
# saliency-keten, dan sharpen/rolloff), allemaal lap-som-gated en binnen het
# budget.
ESCALATION_MORPH_MAX_ATTEMPTS = 1
ESCALATION_QUAD_MAX_CANDIDATES = PASS1_QUAD_MAX_CANDIDATES
# "Goede foto > eindeloos proberen": escaleer alleen de meest kansrijke
# pass-1-frames (gerangschikt op geldige velden uit pass 1), gecapt. Een lock
# stopt de rest (bestaand post-lock-gedrag). Cap 4->2 (fast-fail 2026-07-12):
# replay-data toont dat escalatie-locks uit de eerste frames komen; op een
# verloren scan halveert de wachttijd (~40s -> ~15-20s) waarna de gebruiker
# een betere foto maakt.
BURST_ESCALATION_MAX_FRAMES = 2
# Deliberate phone burst length. The browser scheduler buffers at least this
# many frames so every tapped frame reaches consensus instead of being dropped
# as stale by the live-video latest-frame-wins policy.
BROWSER_BURST_FRAMES = 5
ALL_LAYER0_STATES = {
    "NO_SCREEN",
    "AIMING",
    "CANDIDATE_VISIBLE",
    "TOO_BLURRY",
    "TOO_GLARED",
    "TOO_DARK",
    "TOO_ANGLED",
    "TOO_FAR",
    "ANALYZE_READY",
}


@dataclass(frozen=True)
class OcrBackgroundSessionConfig:
    frame_interval_s: float = 0.1
    jpeg_quality: int = 82


@dataclass(frozen=True)
class CameraSourceRequest:
    kind: CameraSourceKind = "camera_index"
    camera_index: int = 0
    dshow_name: str = ""
    video_path: str = ""
    width: int | None = None
    height: int | None = None
    fps: int | None = None
    record_frames: bool = False
    record_max_frames: int = 30
    record_run_dir: str = ""
    record_run_label: str = ""
    # "player" = alleen de spelerkaart lezen/herkennen (geen ghost-herstelwerk);
    # "both" = huidige gedrag. Moduswissel vergt een nieuwe scan.
    scan_owners: str = "both"

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "CameraSourceRequest":
        raw = dict(payload or {})
        data = dict(raw)
        source = raw.get("source")
        if isinstance(source, dict):
            data.update(source)
        recording = raw.get("recording") if isinstance(raw.get("recording"), dict) else {}
        kind = str(data.get("kind") or data.get("source_kind") or "camera_index")
        if kind in {"local_webcam", "index", "camera"}:
            kind = "camera_index"
        if kind in {"dshow", "directshow", "dshow_device"}:
            kind = "dshow_name"
        if kind in {"video", "file", "input_video"}:
            kind = "video_file"
        if kind in {"browser", "browser_frame", "browser_camera", "upload"}:
            kind = "browser_upload"
        if kind not in {"camera_index", "dshow_name", "video_file", "browser_upload"}:
            kind = "camera_index"
        return cls(
            kind=kind,  # type: ignore[arg-type]
            camera_index=int(data.get("camera_index", data.get("index", 0)) or 0),
            dshow_name=str(data.get("dshow_name", data.get("name", "")) or "").strip(),
            video_path=str(data.get("video_path", data.get("path", "")) or "").strip(),
            width=_optional_int(data.get("width")),
            height=_optional_int(data.get("height")),
            fps=_optional_int(data.get("fps")),
            record_frames=_truthy(data.get("record_frames", raw.get("record_browser_frames", recording.get("enabled", False)))),
            record_max_frames=_positive_int(data.get("record_max_frames", raw.get("record_max_frames", recording.get("max_frames", 30))), default=30),
            record_run_dir=str(data.get("record_run_dir", raw.get("record_run_dir", recording.get("run_dir", ""))) or "").strip(),
            record_run_label=str(data.get("record_run_label", raw.get("record_run_label", recording.get("label", ""))) or "").strip(),
            scan_owners=("player" if str(data.get("scan_owners", raw.get("scan_owners", "both"))).strip().lower() == "player" else "both"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "camera_index": self.camera_index,
            "dshow_name": self.dshow_name,
            "video_path": self.video_path,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "record_frames": self.record_frames,
            "record_max_frames": self.record_max_frames,
            "record_run_dir": self.record_run_dir,
            "record_run_label": self.record_run_label,
            "scan_owners": self.scan_owners,
        }


def _optional_int(value: Any) -> int | None:
    if value in {None, ""}:
        return None
    try:
        parsed = int(value)
    except Exception:
        return None
    return parsed if parsed > 0 else None


def _positive_int(value: Any, *, default: int) -> int:
    parsed = _optional_int(value)
    return int(parsed) if parsed is not None else int(default)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"1", "true", "yes", "on", "enabled"}


def _safe_label(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return cleaned[:80] or "frame"


@dataclass(frozen=True)
class BrowserFrameRecorderConfig:
    enabled: bool = False
    run_dir: Path | None = None
    max_frames: int = 30
    jpeg_quality: int = 92


class BrowserFrameRecorder:
    """Opt-in bounded capture of submitted browser frames for phone canaries."""

    def __init__(self, config: BrowserFrameRecorderConfig | None = None) -> None:
        self.config = config or BrowserFrameRecorderConfig()
        self._records: list[dict[str, Any]] = []
        self._dropped = 0
        self._write_errors: list[str] = []

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    def record_frame(self, frame_id: str, frame: np.ndarray, *, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "written": False}
        run_dir = self.config.run_dir
        if run_dir is None:
            self._write_errors.append("missing_run_dir")
            return {"enabled": True, "written": False, "reason": "missing_run_dir"}
        if len(self._records) >= max(0, int(self.config.max_frames)):
            self._dropped += 1
            return {"enabled": True, "written": False, "reason": "max_frames_reached"}
        index = len(self._records) + 1
        label = _safe_label(frame_id)
        rel_path = Path("frames") / f"{index:04d}_{label}.jpg"
        out_path = run_dir / rel_path
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)])
            if not ok:
                raise ValueError("cv2.imencode returned false")
            out_path.write_bytes(bytes(encoded))
            record = {
                "index": index,
                "frame_id": str(frame_id),
                "path": str(rel_path).replace("\\", "/"),
                "shape": list(frame.shape),
                "meta": dict(meta or {}),
                "ts": time.time(),
            }
            self._records.append(record)
            self.write_manifest()
            return {"enabled": True, "written": True, "path": record["path"], "index": index}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._write_errors.append(error)
            return {"enabled": True, "written": False, "reason": error}

    def write_manifest(self) -> Path | None:
        if not self.enabled or self.config.run_dir is None:
            return None
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.config.run_dir / "manifest.json"
        path.write_text(json_dumps_stable(self.stats()), encoding="utf-8")
        return path

    def stats(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "run_dir": "" if self.config.run_dir is None else str(self.config.run_dir),
            "max_frames": int(self.config.max_frames),
            "captured_frames": len(self._records),
            "dropped_frames": int(self._dropped),
            "write_errors": list(self._write_errors),
            "frames": list(self._records),
        }


def json_dumps_stable(payload: Any) -> str:
    import json

    return json.dumps(payload, indent=2, sort_keys=True)


def make_browser_frame_recorder(request: CameraSourceRequest | None = None) -> BrowserFrameRecorder:
    req = request or CameraSourceRequest(kind="browser_upload")
    if not req.record_frames:
        # Telefoonsessies nemen standaard op (begrensd): elk live-faalgeval is
        # benchmark-materiaal en de gebruiker audit workflows visueel — zonder
        # frames is er niets te reviewen (les uit de telefoontest 2026-07-05).
        run_dir = Path("runtime") / "performance_runs" / f"phone_frames_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        return BrowserFrameRecorder(BrowserFrameRecorderConfig(enabled=True, run_dir=Path.cwd() / run_dir, max_frames=120))
    if req.record_run_dir:
        run_dir = Path(req.record_run_dir)
    else:
        label = _safe_label(req.record_run_label) if req.record_run_label else "manual"
        run_dir = Path("runtime") / "performance_runs" / f"phone_browser_canary_{label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if not run_dir.is_absolute():
        run_dir = Path.cwd() / run_dir
    return BrowserFrameRecorder(BrowserFrameRecorderConfig(enabled=True, run_dir=run_dir, max_frames=max(1, int(req.record_max_frames))))


class Cv2CameraSource:
    def __init__(
        self,
        source: int | str = 0,
        *,
        backend: int | None = None,
        width: int | None = None,
        height: int | None = None,
        fps: int | None = None,
        label: str = "",
    ) -> None:
        self.source = source
        self.backend = backend
        self.width = width
        self.height = height
        self.fps = fps
        self.label = label or str(source)
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> None:
        if self.backend is None:
            self._capture = cv2.VideoCapture(self.source)
        else:
            self._capture = cv2.VideoCapture(self.source, self.backend)
        if not self._capture.isOpened():
            raise RuntimeError(f"Could not open camera source: {self.label}")
        if self.width is not None:
            self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(self.width))
        if self.height is not None:
            self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(self.height))
        if self.fps is not None:
            self._capture.set(cv2.CAP_PROP_FPS, float(self.fps))

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._capture is None:
            return False, None
        ok, frame = self._capture.read()
        return bool(ok), frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None


def make_frame_source(request: CameraSourceRequest | None = None) -> Cv2CameraSource:
    req = request or CameraSourceRequest()
    if req.kind == "browser_upload":
        raise ValueError("browser_upload source is frame-submission based and has no camera source")
    if req.kind == "video_file":
        if not req.video_path:
            raise ValueError("video_file source requires video_path")
        path = Path(req.video_path)
        return Cv2CameraSource(str(path), label=f"video file {path}", width=req.width, height=req.height, fps=req.fps)
    if req.kind == "dshow_name":
        if not req.dshow_name:
            raise ValueError("dshow_name source requires dshow_name")
        source = f"video={req.dshow_name}"
        return Cv2CameraSource(
            source,
            backend=getattr(cv2, "CAP_DSHOW", None),
            width=req.width,
            height=req.height,
            fps=req.fps,
            label=f"DirectShow device {req.dshow_name}",
        )
    backend = getattr(cv2, "CAP_DSHOW", None) if platform.system().lower() == "windows" else None
    return Cv2CameraSource(
        int(req.camera_index),
        backend=backend,
        width=req.width,
        height=req.height,
        fps=req.fps,
        label=f"camera index {int(req.camera_index)}",
    )


def decode_uploaded_frame(data: bytes) -> np.ndarray:
    if not data:
        raise ValueError("empty frame payload")
    encoded = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("could not decode uploaded frame as an image")
    return frame


def consensus_snapshot_to_state(snapshot: ConsensusSnapshot) -> dict[str, Any]:
    fields = dict(snapshot.fields)
    player_laps = [value for key, value in sorted(fields.items()) if key.startswith("player_lap_")]
    ghost_laps = [value for key, value in sorted(fields.items()) if key.startswith("ghost_lap_")]
    scenario = None
    if snapshot.scenario is not None:
        scenario = {
            "lap_count": snapshot.scenario.lap_count,
            "has_player": snapshot.scenario.has_player,
            "has_ghost": snapshot.scenario.has_ghost,
            "player_position": snapshot.scenario.player_position,
            "ghost_position": snapshot.scenario.ghost_position,
            "required_fields": list(snapshot.scenario.required_fields),
            "optional_fields": list(snapshot.scenario.optional_fields),
            "confidence": snapshot.scenario.confidence,
            "rejection_reason": snapshot.scenario.rejection_reason,
        }
    return {
        "state": snapshot.state,
        "progress_pct": snapshot.progress_pct,
        "scenario": scenario,
        "fields": fields,
        "field_votes": snapshot.field_votes,
        "gate_state": "",
        "ocr_reached": False,
        "quality_reason": snapshot.quality_reason,
        "accept_path": snapshot.accept_path,
        "timings": {},
        "locked_at": snapshot.locked_at,
        "result_key": snapshot.result_key,
        "player_total": fields.get("player_total", ""),
        "player_laps": player_laps,
        "ghost_total": fields.get("ghost_total", ""),
        "ghost_laps": ghost_laps,
        "delta": "",
    }


def layer0_state_update(decision: Any) -> dict[str, Any]:
    return {
        "state": decision.user_state,
        "progress_pct": 0,
        "gate_state": decision.gate.state,
        "ocr_reached": False,
        "quality_reason": decision.gate.reason,
        "timings": {"layer0": decision.gate.metrics},
    }


def _set_probe_param(engine: Any, key: str, value: Any) -> None:
    """Zet een param op de SevenSegmentOCRProbe-node van de engine-workflow.
    Best-effort: de engine is gedeeld tussen sessietypes, dus elk sessietype
    zet zijn eigen waarde expliciet (telefoon: gids-retry aan; webcam: uit)."""
    try:
        for node in (getattr(getattr(engine, "workflow", None), "nodes", None) or []):
            params = getattr(node, "params", None)
            if isinstance(params, dict) and getattr(node, "type", "") == "SevenSegmentOCRProbe":
                params[key] = value
    except Exception:  # noqa: BLE001 - mag een sessiestart nooit breken
        pass


def engine_prewarm_status(engine: Any) -> dict[str, Any]:
    prewarm = getattr(engine, "prewarm_result", None)
    if prewarm is None:
        return {"attempted": False, "ok": False, "rfdetr_needed": False, "rfdetr_warmed": False}
    return {
        "attempted": bool(getattr(prewarm, "attempted", False)),
        "ok": bool(getattr(prewarm, "ok", False)),
        "already_warmed": bool(getattr(prewarm, "already_warmed", False)),
        "loaded_ms": float(getattr(prewarm, "loaded_ms", 0.0) or 0.0),
        "warmup_run_ms": float(getattr(prewarm, "warmup_run_ms", 0.0) or 0.0),
        "rfdetr_needed": bool(getattr(prewarm, "rfdetr_needed", False)),
        "rfdetr_warmed": bool(getattr(prewarm, "rfdetr_warmed", False)),
        "rfdetr_warmup": dict(getattr(prewarm, "rfdetr_warmup", {}) or {}),
        "emitted_result": bool(getattr(prewarm, "emitted_result", False)),
        "error": str(getattr(prewarm, "error", "") or ""),
    }


def engine_warm_summary(engine: Any) -> dict[str, Any]:
    """Flatten the prewarm result into a compact, operator-readable status.

    Surfaces whether the RF-DETR model is resident and which device it runs on
    (CUDA vs CPU), so a silent CPU fallback is visible rather than guessed.
    """

    status = engine_prewarm_status(engine)
    warmup = status.get("rfdetr_warmup") if isinstance(status.get("rfdetr_warmup"), dict) else {}
    cuda = warmup.get("cuda") if isinstance(warmup.get("cuda"), dict) else {}
    cuda_available = bool(cuda.get("cuda_available", False))
    device_name = str(cuda.get("device_name", "") or "")
    if cuda_available:
        device = device_name or "cuda"
    else:
        device = "cpu"
    return {
        "warm": bool(status.get("ok")) and (not status.get("rfdetr_needed") or bool(status.get("rfdetr_warmed"))),
        "attempted": bool(status.get("attempted")),
        "rfdetr_needed": bool(status.get("rfdetr_needed")),
        "rfdetr_warmed": bool(status.get("rfdetr_warmed")),
        "device": device,
        "cuda_available": cuda_available,
        "device_name": device_name,
        "rfdetr_ms": float(warmup.get("elapsed_ms", 0.0) or 0.0),
        "loaded_ms": float(status.get("loaded_ms", 0.0) or 0.0),
        "error": str(status.get("error", "") or ""),
    }


# Plain-language hints for the most common no-lock reasons. The phone UI maps
# these further; the operator sees the raw reason verbatim alongside.
_NO_LOCK_HINTS: dict[str, str] = {
    "field_votes_unstable": "readings_disagree",
    "total_lap_sanity_failed": "laps_and_total_disagree",
    "missing_time_fields": "no_time_fields_seen",
}


def build_capture_diagnosis(
    *,
    scheduler_stats: Any,
    snapshot: ConsensusSnapshot,
    result: WorkflowOcrResult | None,
    target_frames: int,
    last_fields: dict[str, str],
) -> dict[str, Any]:
    """Compact 'why did/didn't it lock' summary for operator + phone.

    Reports processed-of-target, the workflow stop reason, the last non-empty
    fields seen, and a one-line reason no lock happened. Pure data; the phone
    layer turns it into friendly guidance.
    """

    state = str(snapshot.state)
    reason = str(snapshot.quality_reason or "")
    if state == "LOCKED":
        why = "locked"
    elif state == "NEEDS_REPOSITION":
        why = _NO_LOCK_HINTS.get(reason, reason or "needs_reposition")
    elif state == "ERROR":
        why = reason or "error"
    elif state in {"ANALYZING", "AIMING"}:
        why = "collecting_frames"
    else:
        why = reason or "no_screen"
    return {
        "processed": int(getattr(scheduler_stats, "processed", 0)),
        "target_frames": int(target_frames),
        "dropped_stale": int(getattr(scheduler_stats, "dropped_stale", 0)),
        "state": state,
        "stop_reason": str(getattr(result, "rejection_reason", "") or ""),
        "why_no_lock": why,
        "last_fields": dict(last_fields),
        "ocr_wall_ms": float(dict(getattr(result, "timings", {}) or {}).get("wall_ms", 0.0) or 0.0),
    }


class OcrBackgroundSession:
    def __init__(
        self,
        *,
        source: FrameSource | None = None,
        source_request: CameraSourceRequest | None = None,
        engine: OcrEngineLike | None = None,
        consensus: ConsensusSession | None = None,
        gate: Layer0CameraGate | None = None,
        on_state: StateCallback | None = None,
        config: OcrBackgroundSessionConfig | None = None,
    ) -> None:
        self.source_request = source_request or CameraSourceRequest()
        self.source = source or make_frame_source(self.source_request)
        self.engine = engine or WorkflowOcrEngine()
        self.consensus = consensus or ConsensusSession()
        self.gate = gate or Layer0CameraGate()
        self.on_state = on_state or (lambda _state: None)
        self.config = config or OcrBackgroundSessionConfig()
        self.scheduler = FrameScheduler(self._process_job, on_result=self._handle_result)
        self.controller = Layer0ScheduledOcrController(self.gate, self.scheduler)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._latest_jpeg: bytes | None = None
        self._latest_lock = threading.Lock()
        self._frame_count = 0
        self._source_error = ""
        self._generation = 0
        self._stale_results_ignored = 0
        self._target_frames = int(self.consensus.config.min_frames)
        self._diag_lock = threading.Lock()
        self._last_fields: dict[str, str] = {}
        self._diagnosis: dict[str, Any] = {}

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def source_error(self) -> str:
        return self._source_error

    def start(self) -> None:
        if self.running:
            return
        self._source_error = ""
        self._stop_event.clear()
        self._generation += 1
        self.consensus.reset("session_started")
        prewarm = self.engine.prewarm()
        if getattr(prewarm, "ok", True) is False:
            self._source_error = str(getattr(prewarm, "error", "prewarm_failed"))
            self.on_state({"state": "ERROR", "quality_reason": self._source_error, "running": False})
            return
        # webcam-sessies hebben geen kaart-gids: gids-quad-retry expliciet uit
        # (de engine is gedeeld met telefoonsessies die hem aanzetten)
        _set_probe_param(self.engine, "staged_guide_quad_retry", "off")
        self.source.open()
        self.scheduler.start()
        self._thread = threading.Thread(target=self._capture_loop, name="mk8-preview-capture", daemon=True)
        self._thread.start()

    def reset(self) -> None:
        self._generation += 1
        self.consensus.reset("session_reset")
        self.gate.reset()
        self.scheduler.clear_locked()
        self.on_state(consensus_snapshot_to_state(self.consensus.snapshot(state="NO_SCREEN", quality_reason="session_reset")))

    def stop(self) -> None:
        self._generation += 1
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.scheduler.stop(drain=False)
        self.source.close()

    def latest_jpeg(self) -> bytes | None:
        with self._latest_lock:
            return self._latest_jpeg

    def stats(self) -> dict[str, Any]:
        sched = self.scheduler.stats()
        return {
            "frame_count": int(self._frame_count),
            "scheduler": {
                "submitted": sched.submitted,
                "processed": sched.processed,
                "dropped_stale": sched.dropped_stale,
                "ignored_post_lock": sched.ignored_post_lock,
                "reused_post_lock": sched.reused_post_lock,
                "preview_frames": sched.preview_frames,
                "max_queue_depth": sched.max_queue_depth,
                "worker_count": sched.worker_count,
            },
            "source_error": self._source_error,
            "source": self.source_request.to_dict(),
            "runtime_mode": "layer0_scheduled",
            "engine": {"prewarm": engine_prewarm_status(self.engine)},
            "warm": engine_warm_summary(self.engine),
            "diagnosis": self.diagnosis(),
            "stale_results_ignored": int(self._stale_results_ignored),
        }

    def diagnosis(self) -> dict[str, Any]:
        with self._diag_lock:
            return dict(self._diagnosis)

    def _record_diagnosis(self, result: WorkflowOcrResult, snapshot: ConsensusSnapshot) -> dict[str, Any]:
        nonempty = {key: value for key, value in dict(snapshot.fields).items() if value}
        with self._diag_lock:
            if nonempty:
                self._last_fields = nonempty
            diag = build_capture_diagnosis(
                scheduler_stats=self.scheduler.stats(),
                snapshot=snapshot,
                result=result,
                target_frames=self._target_frames,
                last_fields=self._last_fields,
            )
            self._diagnosis = diag
            return dict(diag)

    def _capture_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                ok, frame = self.source.read()
                if not ok or frame is None:
                    self._source_error = "camera_read_failed"
                    self.on_state({"state": "ERROR", "quality_reason": self._source_error, "running": False})
                    return
                self._frame_count += 1
                self._store_preview(frame)
                decision = self.controller.handle_frame(f"frame_{self._frame_count:06d}", frame, payload={"generation": self._generation, "frame": frame})
                if not decision.scheduled:
                    self.on_state(layer0_state_update(decision))
                time.sleep(max(0.0, float(self.config.frame_interval_s)))
        finally:
            self.scheduler.stop(drain=False, timeout=0.1)
            self.source.close()

    def _store_preview(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(self.config.jpeg_quality)])
        if ok:
            with self._latest_lock:
                self._latest_jpeg = bytes(buf)

    def _process_job(self, job: FrameJob) -> WorkflowOcrResult:
        payload = job.payload
        image = payload.get("frame") if isinstance(payload, dict) and "frame" in payload else payload
        return self.engine.run_frame(job.frame_id, image, collect_profile=False)

    def _handle_result(self, job: FrameJob, result: WorkflowOcrResult) -> None:
        payload = job.payload if isinstance(job.payload, dict) else {}
        if payload.get("generation") != self._generation:
            self._stale_results_ignored += 1
            return
        snapshot = self.consensus.update(result)
        if snapshot.state == "LOCKED":
            self.scheduler.set_locked(snapshot)
        diag = self._record_diagnosis(result, snapshot)
        state = consensus_snapshot_to_state(snapshot)
        state["timings"] = dict(result.timings)
        state["step_flags"] = dict(result.step_flags)
        state["gate_state"] = "ANALYZE_READY"
        state["ocr_reached"] = True
        state["diagnosis"] = diag
        self.on_state(state)


_ENRICH_ENGINE: Any = None
_ENRICH_LOCK = threading.Lock()


def _enrichment_engine() -> Any:
    """Eén proces-brede engine voor post-lock kart-config: per sessie een
    nieuwe bouwen was traag (koude prewarm na elke moduswissel) en hang-
    gevoelig. Serialiseert via _ENRICH_LOCK (één verrijking tegelijk)."""
    global _ENRICH_ENGINE
    if _ENRICH_ENGINE is None:
        print("[kart-config] verrijkingsengine bouwen...", flush=True)
        eng = WorkflowOcrEngine()
        eng.prewarm()
        _ENRICH_ENGINE = eng
        print("[kart-config] verrijkingsengine klaar", flush=True)
    return _ENRICH_ENGINE


class BrowserFrameSession:
    """Frame-submission runtime for browser/phone camera captures.

    Uploaded frames always use baseline-exact scheduling: every decoded phone
    frame is eligible for the latest-frame scheduler. Layer 0 remains advisory
    metadata only and never blocks the protected workflow path.
    """

    def __init__(
        self,
        *,
        source_request: CameraSourceRequest | None = None,
        engine: OcrEngineLike | None = None,
        consensus: ConsensusSession | None = None,
        gate: Layer0CameraGate | None = None,
        on_state: StateCallback | None = None,
        jpeg_quality: int = 82,
        frame_recorder: BrowserFrameRecorder | None = None,
        two_phase_burst: bool = False,
    ) -> None:
        self.source_request = source_request or CameraSourceRequest(kind="browser_upload")
        self.engine = engine or WorkflowOcrEngine()
        self.consensus = consensus or ConsensusSession(BROWSER_BURST_CONSENSUS)
        self.gate = gate or Layer0CameraGate(Layer0GateConfig(stable_frames_required=3))
        self.on_state = on_state or (lambda _state: None)
        self.jpeg_quality = int(jpeg_quality)
        self.frame_recorder = frame_recorder or make_browser_frame_recorder(self.source_request)
        self.scheduler = FrameScheduler(
            self._process_job,
            on_result=self._handle_result,
            config=FrameSchedulerConfig(queue_size=BROWSER_BURST_FRAMES + 1),
        )
        self.controller = Layer0ScheduledOcrController(self.gate, self.scheduler, analyzable_states=set(ALL_LAYER0_STATES))
        self._latest_jpeg: bytes | None = None
        self._latest_lock = threading.Lock()
        self._frame_count = 0
        self._running = False
        self._source_error = ""
        self._generation = 0
        self._stale_results_ignored = 0
        self._target_frames = int(self.consensus.config.min_frames)
        self._diag_lock = threading.Lock()
        self._last_fields: dict[str, str] = {}
        self._diagnosis: dict[str, Any] = {}
        # Two-phase burst (default off = huidige inline-retry-gedrag). Aan: elke
        # burst-frame draait EERST met de dure herstel-retries UIT (goed frame
        # lockt goedkoop via de ladder); pas als de hele burst niet lockt vraagt
        # de client een escalatie -> gebufferde frames opnieuw MET retries. Zo
        # betaalt de veelvoorkomende weg (er is een goed frame) niets voor de
        # 2-3s retries op slechte frames, zonder de reddende retry te verliezen.
        self._two_phase = bool(two_phase_burst)
        self._burst_lock = threading.Lock()
        self._burst_buffer: list[tuple[str, np.ndarray]] = []
        # Pass-1-bewijs per frame_id (geldige velden + leesbare staat) voor de
        # beste-eerst-rangschikking van de escalatie.
        self._burst_scores: dict[str, float] = {}
        # "player" = alleen de spelerkaart lezen (geen ghost-herstelwerk/kart-
        # config); node-param `owner` op de OCR-node stuurt velden, lap-som-lock
        # en kart-config-lus in één keer aan.
        self._owner_mode = "player" if str(getattr(self.source_request, "scan_owners", "both")) == "player" else "both"
        self._postlock_frames: list[np.ndarray] = []
        self._set_owner_mode()

    def _set_owner_mode(self) -> None:
        try:
            workflow = getattr(self.engine, "workflow", None)
            for node in (getattr(workflow, "nodes", None) or []):
                params = getattr(node, "params", None)
                if isinstance(params, dict) and getattr(node, "type", "") == "SevenSegmentOCRProbe":
                    # "player_semantic" volgt de ECHTE (gele) spelerkaart,
                    # onafhankelijk van de fysieke positie boven/onder.
                    params["owner"] = "player_semantic" if self._owner_mode == "player" else "both"
        except Exception:  # noqa: BLE001 - modus-toggle mag de read nooit breken
            pass

    @property
    def running(self) -> bool:
        return bool(self._running)

    @property
    def source_error(self) -> str:
        return self._source_error

    def start(self) -> None:
        if self._running:
            return
        self._source_error = ""
        self._generation += 1
        self.consensus.reset("session_started")
        prewarm = self.engine.prewarm()
        if getattr(prewarm, "ok", True) is False:
            self._source_error = str(getattr(prewarm, "error", "prewarm_failed"))
            self.on_state({"state": "ERROR", "quality_reason": self._source_error, "running": False})
            return
        # Telefoonsessies scannen met de gecentreerde kaart-gids: de gids-rect
        # is dan een gemeten sterke quad-prior (2026-07-13: ~10-40px). Live
        # 2026-07-14 won de gids ELKE deep-lock terwijl de primaire poging
        # 2-9s in de quad-zoektocht maalde => gids VÓÓR alles ("v1_first").
        # Webcam/gauntlet-paden zetten de param niet; v001-default is off.
        _set_probe_param(self.engine, "staged_guide_quad_retry", "v1_first")
        self.scheduler.start()
        if self._two_phase:
            with self._burst_lock:
                self._burst_buffer.clear()
                self._burst_scores.clear()
            self._set_burst_retries(False)
        with self._burst_lock:
            self._postlock_frames = []
        self._running = True

    def reset(self) -> None:
        self._generation += 1
        self.consensus.reset("session_reset")
        self.gate.reset()
        self.scheduler.clear_locked()
        if self._two_phase:
            with self._burst_lock:
                self._burst_buffer.clear()
                self._burst_scores.clear()
            self._set_burst_retries(False)
        with self._burst_lock:
            self._postlock_frames = []
        self.on_state(consensus_snapshot_to_state(self.consensus.snapshot(state="NO_SCREEN", quality_reason="session_reset")))

    def stop(self) -> None:
        self._generation += 1
        self._running = False
        # korte join: een worker die nog in een diepe herlezing van de vorige
        # scan zit kan seconden bezig zijn; de generation-guard maakt zijn
        # late resultaat toch al onschadelijk, en de thread is daemon. Met de
        # standaard 5s blokkeerde /api/session/start ("Get ready — hold
        # still…" op de telefoon) tot ~7s (gebruiker 2026-07-14).
        self.scheduler.stop(drain=False, timeout=1.0)

    def latest_jpeg(self) -> bytes | None:
        with self._latest_lock:
            return self._latest_jpeg

    def submit_frame(self, frame: np.ndarray, *, frame_id: str | None = None) -> dict[str, Any]:
        if not self._running:
            return {"accepted": False, "scheduled": False, "reason": "session_not_running"}
        self._frame_count += 1
        label = frame_id or f"browser_{self._frame_count:06d}"
        self._store_preview(frame)
        # Diagnostisch (gebruikersidee 2026-07-14): goedkope framekwaliteits-
        # score (~2ms, strip-ankers op gids-posities + scherpte) per upload
        # meeloggen; pas als live blijkt dat trage locks met lage scores
        # correleren bouwen we best-eerst-verwerking.
        frame_meta: dict[str, Any] = {"source": self.source_request.to_dict()}
        try:
            import workflow_lab as _wl_score
            frame_meta["guide_score"] = _wl_score.guide_frame_cheap_score(frame)
        except Exception:  # noqa: BLE001 - diagnostiek mag de upload nooit raken
            pass
        recording = self.frame_recorder.record_frame(label, frame, meta=frame_meta)
        decision = self.controller.handle_frame(label, frame, payload={"generation": self._generation, "frame": frame})
        if not decision.scheduled:
            submit_status = "" if decision.submit_result is None else decision.submit_result.status
            locked = self.consensus.locked_snapshot
            if locked is not None and submit_status in ("ignored_post_lock", "reused_post_lock"):
                # Post-lock burst-frames: de client blijft de LOCKED-status
                # (incl. accept_path — het bewijspad) zien, geen kale layer0.
                # Bewaar er max 2 als STEM-materiaal voor de kart-config-
                # verrijking (bij een snelle lock is de pass-1-buffer leeg).
                with self._burst_lock:
                    if len(self._postlock_frames) < 2:
                        self._postlock_frames.append(frame)
                self.on_state(consensus_snapshot_to_state(locked))
            else:
                self.on_state(layer0_state_update(decision))
        return {
            "accepted": True,
            "scheduled": bool(decision.scheduled),
            "frame_id": decision.frame_id,
            "gate_state": decision.gate.state,
            "quality_reason": decision.gate.reason,
            "submit_status": "" if decision.submit_result is None else decision.submit_result.status,
            "recording": recording,
        }

    def stats(self) -> dict[str, Any]:
        sched = self.scheduler.stats()
        return {
            "frame_count": int(self._frame_count),
            "scheduler": {
                "submitted": sched.submitted,
                "processed": sched.processed,
                "dropped_stale": sched.dropped_stale,
                "ignored_post_lock": sched.ignored_post_lock,
                "reused_post_lock": sched.reused_post_lock,
                "preview_frames": sched.preview_frames,
                "max_queue_depth": sched.max_queue_depth,
                "worker_count": sched.worker_count,
            },
            "source_error": self._source_error,
            "source": self.source_request.to_dict(),
            "runtime_mode": BASELINE_EXACT_MODE,
            "two_phase_burst": bool(self._two_phase),
            "consensus": {
                "min_frames": int(self.consensus.config.min_frames),
                "min_field_support": int(self.consensus.config.min_field_support),
                "min_field_margin": int(self.consensus.config.min_field_margin),
            },
            "engine": {"prewarm": engine_prewarm_status(self.engine)},
            "warm": engine_warm_summary(self.engine),
            "diagnosis": self.diagnosis(),
            "recording": self.frame_recorder.stats(),
            "stale_results_ignored": int(self._stale_results_ignored),
        }

    def diagnosis(self) -> dict[str, Any]:
        with self._diag_lock:
            return dict(self._diagnosis)

    def _record_diagnosis(self, result: WorkflowOcrResult, snapshot: ConsensusSnapshot) -> dict[str, Any]:
        nonempty = {key: value for key, value in dict(snapshot.fields).items() if value}
        with self._diag_lock:
            if nonempty:
                self._last_fields = nonempty
            diag = build_capture_diagnosis(
                scheduler_stats=self.scheduler.stats(),
                snapshot=snapshot,
                result=result,
                target_frames=self._target_frames,
                last_fields=self._last_fields,
            )
            self._diagnosis = diag
            return dict(diag)

    def _store_preview(self, frame: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            with self._latest_lock:
                self._latest_jpeg = bytes(buf)

    def _set_burst_retries(self, on: bool) -> None:
        """Configureert het pass-profiel (two-phase). on=False = goedkope pass 1:
        herstel-retries UIT + QuadSelect-kandidaat-cap AAN (rommel/gedraaide
        frames malen anders honderden quad-kandidaten). on=True = escalatie:
        retries AAN + volle quad-zoektocht. Defensief zodat een fake-engine
        (zonder QuadSelect-node) niet breekt."""
        try:
            workflow = getattr(self.engine, "workflow", None)
            nodes = getattr(workflow, "nodes", None) or []
            for node in nodes:
                params = getattr(node, "params", None)
                if not isinstance(params, dict):
                    continue
                ntype = getattr(node, "type", "")
                if ntype == "SevenSegmentOCRProbe":
                    val = "v1" if on else "off"
                    params["staged_sharpen_retry"] = val
                    params["staged_highlight_rolloff_retry"] = val
                    # Beide fases gecapt op 1 morfologie-poging (fast escalatie
                    # 2026-07-12): herstel loopt via de retries, niet via extra
                    # dure morfologie-passes.
                    params["staged_morphology_max_attempts"] = ESCALATION_MORPH_MAX_ATTEMPTS if on else PASS1_MORPH_MAX_ATTEMPTS
                    # Detector-keten-retry alleen in de escalatie; hard
                    # tijdsbudget begrenst de "langzame modus" per frame.
                    params["staged_saliency_quad_retry"] = ESCALATION_SALIENCY_QUAD_RETRY if on else "off"
                    # Ghost-anker-retry in BEIDE fases: pass 1 = korte player-
                    # poging -> fast ghost-poging -> volgende frame; escalatie
                    # = na de saliency-keten binnen het 5s-budget.
                    params["staged_ghost_anchor_retry"] = ESCALATION_GHOST_ANCHOR_RETRY if on else PASS1_GHOST_ANCHOR_RETRY
                    params["staged_time_budget_ms"] = ESCALATION_STAGED_TIME_BUDGET_MS if on else PASS1_STAGED_TIME_BUDGET_MS
                    # Kart-config hoort NIET in het burst-pad: het maakte elk
                    # som-sluitend frame ~0.4-2s zwaarder waardoor de latest-
                    # frame-scheduler te weinig frames verwerkte voor de lock
                    # (live 2026-07-12). Eén run ná de lock levert hetzelfde
                    # resultaat buiten het kritieke pad.
                    if not hasattr(self, "_kc_mode_orig"):
                        # De engine wordt GEDEELD over runtimes: een eerdere
                        # sessie kan de param al op "off" hebben gezet. Anker
                        # het workflow-origineel daarom eenmalig op het
                        # engine-object (live 2026-07-12: na elke sessie-
                        # herstart sloeg de verrijking stilletjes over).
                        orig = getattr(self.engine, "_kc_mode_workflow_default", None)
                        if orig is None:
                            orig = str(params.get("kart_config_recognition", "off"))
                            try:
                                self.engine._kc_mode_workflow_default = orig
                            except Exception:  # noqa: BLE001
                                pass
                        self._kc_mode_orig = str(orig)
                    params["kart_config_recognition"] = "off"
                elif ntype == "QuadSelect":
                    # Ook in de escalatie gecapt (fast escalatie 2026-07-12): de
                    # ontkapte volle zoektocht maalt op geel-verzadigde frames
                    # honderden kandidaten en blaast het budget in poging 1.
                    params["quad_select_max_candidates"] = ESCALATION_QUAD_MAX_CANDIDATES if on else PASS1_QUAD_MAX_CANDIDATES
        except Exception:  # noqa: BLE001 - profiel-toggle mag de read nooit breken
            pass

    def _process_job(self, job: FrameJob) -> WorkflowOcrResult:
        payload = job.payload if isinstance(job.payload, dict) else {}
        image = payload.get("frame") if "frame" in payload else job.payload
        if self._two_phase:
            escalation = bool(payload.get("retries", False))
            self._set_burst_retries(escalation)
            if not escalation:
                # Pass 1: buffer het rauwe frame zodat de escalatie het later
                # MET retries kan herlezen als de burst niet lockt.
                with self._burst_lock:
                    self._burst_buffer.append((job.frame_id, image))
        return self.engine.run_frame(job.frame_id, image, collect_profile=False)

    def flush_burst(self) -> dict[str, Any]:
        """Escalatie: als de burst (pass 1, retries uit) niet lockte, herlees de
        gebufferde frames MET de herstel-retries aan. De client roept dit aan
        nadat zijn burst-lus zonder lock eindigt. Idempotent/veilig als uit."""
        if not self._two_phase:
            return {"escalated": False, "reason": "two_phase_disabled"}
        if not self._running:
            return {"escalated": False, "reason": "session_not_running"}
        if self.consensus.locked_snapshot is not None:
            return {"escalated": False, "reason": "already_locked"}
        with self._burst_lock:
            buffered = list(self._burst_buffer)
            scores = dict(self._burst_scores)
            self._burst_buffer.clear()
            self._burst_scores.clear()
        if not buffered:
            return {"escalated": False, "reason": "empty_buffer"}
        # Beste-eerst: frames met het meeste pass-1-bewijs eerst (stabiele sort
        # behoudt opnamevolgorde bij gelijke score), gecapt — een goed frame
        # locken is meer waard dan elk slecht frame eindeloos herkauwen.
        buffered.sort(key=lambda item: scores.get(item[0], 0.0), reverse=True)
        dropped = max(0, len(buffered) - BURST_ESCALATION_MAX_FRAMES)
        buffered = buffered[:BURST_ESCALATION_MAX_FRAMES]
        submitted = 0
        for frame_id, image in buffered:
            result = self.scheduler.submit(f"{frame_id}_retry", {"generation": self._generation, "frame": image, "retries": True})
            if result.status in ("queued", "dropped_stale_then_queued"):
                submitted += 1
        # voortgang voor de client: "frame n/N opnieuw lezen (max ~5s per frame)"
        self._escalation_total = int(submitted)
        self._escalation_done = 0
        order = [f"{fid}({scores.get(fid, 0.0):.1f})" for fid, _ in buffered]
        print(f"[two-phase] burst did not lock in pass 1 -> escalating {submitted} best frame(s) WITH retries "
              f"(order: {order}, dropped_by_cap: {dropped})", flush=True)
        return {"escalated": True, "frames": int(submitted), "dropped_by_cap": int(dropped)}

    @staticmethod
    def _pass1_frame_score(result: WorkflowOcrResult) -> float:
        """Kansrijkheid van een pass-1-frame voor de escalatie: geldige velden
        wegen het zwaarst; een leesbare staat telt licht mee als tiebreaker."""
        quality = getattr(result, "field_quality", None) or {}
        valid = sum(1 for q in quality.values() if isinstance(q, dict) and q.get("valid"))
        state_bonus = 0.5 if str(getattr(result, "state", "")) not in ("", "NO_SCREEN") else 0.0
        return float(valid) + state_bonus

    def _handle_result(self, job: FrameJob, result: WorkflowOcrResult) -> None:
        payload = job.payload if isinstance(job.payload, dict) else {}
        if payload.get("generation") != self._generation:
            self._stale_results_ignored += 1
            return
        if self.consensus.locked_snapshot is not None:
            # Al gelockt: een frame dat nog onderweg was mag de lock niet
            # degraderen (live 2026-07-12: LOCKED->ANALYZING-flip binnen 0.5s,
            # waardoor ook de kart-config-verrijking zijn snapshot kwijt was).
            self.on_state(consensus_snapshot_to_state(self.consensus.locked_snapshot))
            return
        if self._two_phase and not bool(payload.get("retries", False)):
            with self._burst_lock:
                self._burst_scores[job.frame_id] = self._pass1_frame_score(result)
        if bool(payload.get("retries", False)) and getattr(self, "_escalation_total", 0):
            self._escalation_done = int(getattr(self, "_escalation_done", 0)) + 1
        snapshot = self.consensus.update(result)
        if snapshot.state == "LOCKED":
            self.scheduler.set_locked(snapshot)
            extra_frames = []
            if self._two_phase:
                # Gelockt -> geen escalatie meer nodig; buffer leeg. De twee
                # kansrijkste bufferframes gaan mee naar de kart-config-
                # verrijking: consensus-stemmen over 3 frames vangt het ene
                # uitgewassen frame af (ghost-Toadette->Metal-Mario-case).
                pass1 = not bool(payload.get("retries", False))
                with self._burst_lock:
                    ranked = sorted(self._burst_buffer, key=lambda it: self._burst_scores.get(it[0], 0.0), reverse=True)
                    extra_frames = [img for fid, img in ranked if fid != job.frame_id][:2]
                    self._burst_buffer.clear()
                    self._burst_scores.clear()
                print(f"[two-phase] LOCKED via {snapshot.accept_path} "
                      f"({'pass1 cheap' if pass1 else 'pass2 escalation'})", flush=True)
            self._maybe_start_post_lock_kart_config(job, payload, snapshot, extra_frames)
        diag = self._record_diagnosis(result, snapshot)
        state = consensus_snapshot_to_state(snapshot)
        state["timings"] = dict(result.timings)
        state["step_flags"] = dict(result.step_flags)
        state["gate_state"] = "ANALYZE_READY"
        state["ocr_reached"] = True
        state["diagnosis"] = diag
        if snapshot.state != "LOCKED" and getattr(self, "_escalation_total", 0):
            state["escalation"] = {"done": int(getattr(self, "_escalation_done", 0)),
                                   "total": int(self._escalation_total),
                                   "budget_s_per_frame": ESCALATION_STAGED_TIME_BUDGET_MS / 1000.0}
        else:
            # expliciet resetten: het sessie-statemodel bewaart de laatste
            # waarde over pushes heen
            state["escalation"] = None
        # de kaartherkenning volgt in een achtergrondrun (~2-3s): de client
        # toont een skelet met wieltje tot het :kc-bericht komt. Altijd
        # expliciet zetten (True/False): het statemodel bewaart de vlag anders
        # over pushes heen.
        state["kart_config_pending"] = bool(
            snapshot.state == "LOCKED"
            and getattr(self, "_kc_mode_orig", "off") != "off"
            and not ((state.get("step_flags") or {}).get("kart_config") or {})
        )
        self.on_state(state)

    def _maybe_start_post_lock_kart_config(self, job: FrameJob, payload: dict, snapshot: Any, extra_frames: list | None = None) -> None:
        """Kart-config draait buiten het kritieke pad: één keer, op het
        gelockte frame, in een achtergrondthread. Het verrijkte LOCKED-state-
        bericht volgt zodra het klaar is (de client rendert dan bij)."""
        if getattr(self, "_kc_post_lock_done", None) == self._generation:
            return
        self._kc_post_lock_done = self._generation
        kc_mode = getattr(self, "_kc_mode_orig", "off")
        frame = payload.get("frame") if isinstance(payload, dict) else None
        if kc_mode == "off" or frame is None:
            return
        gen = self._generation
        frame_id = str(job.frame_id)
        locked_snapshot = snapshot
        stem_frames = list(extra_frames or [])

        def werk() -> None:
            kc_flags = None
            try:
                # EIGEN engine voor de verrijking: een run op de sessie-engine
                # botste met een direct volgende scan (twee run_one's op één
                # runner -> runnerstaat kapot; live 2026-07-12: eerste scans
                # lockten, daarna bleef alles op ~55% hangen). Modelcaches
                # zijn module-globaal, dus de tweede engine is goedkoop.
                main_wf = getattr(self.engine, "workflow", None)
                owner_param = None
                guide_retry_param = "off"
                for node in (getattr(main_wf, "nodes", None) or []):
                    params = getattr(node, "params", None)
                    if isinstance(params, dict) and getattr(node, "type", "") == "SevenSegmentOCRProbe":
                        owner_param = params.get("owner")
                        guide_retry_param = str(params.get("staged_guide_quad_retry", "off"))
                        break
                with _ENRICH_LOCK:
                    eng = _enrichment_engine()
                    for node in (getattr(getattr(eng, "workflow", None), "nodes", None) or []):
                        params = getattr(node, "params", None)
                        if isinstance(params, dict) and getattr(node, "type", "") == "SevenSegmentOCRProbe":
                            params["kart_config_recognition"] = kc_mode
                            params["kart_config_consensus_frames"] = 1 + len(stem_frames)
                            # gids-quad-retry meenemen: op zandframes moest de
                            # verrijking anders de VOLLE diepe ladder opnieuw
                            # doorlopen voordat kart-config aan bod kwam
                            # ("identifying character & gear" duurde lang,
                            # gebruiker 2026-07-14)
                            params["staged_guide_quad_retry"] = guide_retry_param
                            # de verrijking draaide ONgebudgetteerd (live:
                            # 8,4s poging 1 + solidify + gids = 15-18s):
                            # zelfde budget als een geëscaleerd frame
                            params["staged_time_budget_ms"] = ESCALATION_STAGED_TIME_BUDGET_MS
                            if owner_param:
                                params["owner"] = owner_param
                    res = eng.run_frame(f"{frame_id}_kartcfg", frame, collect_profile=False)
                    # eerste resultaat direct pushen (snelle feedback), daarna
                    # stemmen met extra frames en zo nodig een tweede push
                    flags1 = dict(getattr(res, "step_flags", None) or {})
                    kc1 = flags1.get("kart_config")
                    if isinstance(kc1, dict) and (kc1.get("player") or kc1.get("ghost")) and gen == self._generation:
                        st1 = consensus_snapshot_to_state(locked_snapshot)
                        st1["step_flags"] = flags1
                        st1["gate_state"] = "ANALYZE_READY"
                        st1["ocr_reached"] = True
                        st1["kart_config_pending"] = False
                        self.on_state(st1)
                    # bij een snelle lock is de pass-1-buffer leeg: wacht kort
                    # op post-lock burst-frames als stemmateriaal
                    wait_tot = 0.0
                    while len(stem_frames) < 2 and wait_tot < 2.5:
                        time.sleep(0.25); wait_tot += 0.25
                        with self._burst_lock:
                            for extra in self._postlock_frames:
                                if len(stem_frames) < 2:
                                    stem_frames.append(extra)
                            self._postlock_frames = []
                    for node in (getattr(getattr(eng, "workflow", None), "nodes", None) or []):
                        params = getattr(node, "params", None)
                        if isinstance(params, dict) and getattr(node, "type", "") == "SevenSegmentOCRProbe":
                            params["kart_config_consensus_frames"] = 1 + len(stem_frames)
                    # stem-frames: zelfde velden -> cache accumuleert character/
                    # vlag-stemmen; het LAATSTE resultaat draagt de merge
                    for i, extra in enumerate(stem_frames):
                        res2 = eng.run_frame(f"{frame_id}_kartcfg_v{i}", extra, collect_profile=False)
                        flags2 = dict(getattr(res2, "step_flags", None) or {})
                        if (flags2.get("kart_config") or {}).get("player") or (flags2.get("kart_config") or {}).get("ghost"):
                            res = res2
                flags = dict(getattr(res, "step_flags", None) or {})
                kc = flags.get("kart_config")
                if isinstance(kc, dict) and (kc.get("player") or kc.get("ghost")):
                    kc_flags = flags
                print(f"[kart-config] post-lock run klaar: {str(kc)[:200]}", flush=True)
            except Exception as exc:  # noqa: BLE001 - verrijking mag de lock nooit breken
                print(f"[kart-config] post-lock run faalde: {type(exc).__name__}: {exc}", flush=True)
                kc_flags = None
            if gen != self._generation:
                return
            if kc_flags is None:
                # verrijking leverde niets: spinner/skelet netjes afmelden in
                # plaats van eeuwig "identifying…" op de telefoon
                st_fail = consensus_snapshot_to_state(locked_snapshot)
                st_fail["gate_state"] = "ANALYZE_READY"
                st_fail["ocr_reached"] = True
                st_fail["kart_config_pending"] = False
                self.on_state(st_fail)
                return
            # de bij de lock meegegeven snapshot: onafhankelijk van wat er
            # daarna met de consensus gebeurt (late frames, flips)
            state = consensus_snapshot_to_state(locked_snapshot)
            state["step_flags"] = kc_flags
            state["gate_state"] = "ANALYZE_READY"
            state["ocr_reached"] = True
            state["kart_config_pending"] = False
            self.on_state(state)

        threading.Thread(target=werk, daemon=True).start()
