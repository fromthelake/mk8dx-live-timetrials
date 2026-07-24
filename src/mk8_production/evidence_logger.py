from __future__ import annotations

import json
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Mapping

EvidenceMode = Literal["production", "profile", "debug"]


@dataclass(frozen=True)
class EvidenceLoggerConfig:
    mode: EvidenceMode = "production"
    run_dir: Path | None = None
    max_events: int = 200
    max_profile_traces: int = 500


class EvidenceLogger:
    """Mode-gated evidence collection for production OCR sessions.

    Production mode is intentionally bounded and file-silent. Profile mode can
    emit compact summaries on explicit request. Debug mode is the only mode that
    allows JSONL and artifact files.
    """

    def __init__(self, config: EvidenceLoggerConfig | None = None) -> None:
        self.config = config or EvidenceLoggerConfig()
        self._events: deque[dict[str, Any]] = deque(maxlen=max(1, int(self.config.max_events)))
        self._profile_traces: deque[dict[str, Any]] = deque(maxlen=max(1, int(self.config.max_profile_traces)))
        self._counters: Counter[str] = Counter()
        self._timings_ms: dict[str, list[float]] = {}
        self._dropped_events = 0
        self._jsonl_write_attempted = False
        self._image_write_attempted = False
        self._artifact_write_attempted = False

    @property
    def mode(self) -> EvidenceMode:
        return self.config.mode

    @property
    def allows_node_packets(self) -> bool:
        return self.mode == "debug"

    @property
    def allows_visual_artifacts(self) -> bool:
        return self.mode == "debug"

    @property
    def allows_jsonl(self) -> bool:
        return self.mode == "debug"

    @property
    def allows_profile_traces(self) -> bool:
        return self.mode in {"profile", "debug"}

    def record_event(self, event: str, payload: Mapping[str, Any] | None = None) -> None:
        if len(self._events) == self._events.maxlen:
            self._dropped_events += 1
        self._events.append({"ts": time.time(), "event": str(event), "payload": dict(payload or {})})

    def increment(self, counter: str, amount: int = 1) -> None:
        self._counters[str(counter)] += int(amount)

    def record_timing(self, name: str, ms: float) -> None:
        self._timings_ms.setdefault(str(name), []).append(float(ms))

    def record_profile_trace(self, trace: Mapping[str, Any]) -> None:
        if self.allows_profile_traces:
            self._profile_traces.append(dict(trace))

    def write_jsonl_event(self, event: str, payload: Mapping[str, Any] | None = None) -> bool:
        self._jsonl_write_attempted = True
        if not self.allows_jsonl or self.config.run_dir is None:
            return False
        self.config.run_dir.mkdir(parents=True, exist_ok=True)
        path = self.config.run_dir / "debug_events.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"ts": time.time(), "event": str(event), "payload": dict(payload or {})}, sort_keys=True))
            handle.write("\n")
        return True

    def write_artifact_bytes(self, relative_path: str | Path, data: bytes) -> bool:
        self._artifact_write_attempted = True
        suffix = Path(relative_path).suffix.lower()
        if suffix in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            self._image_write_attempted = True
        if not self.allows_visual_artifacts or self.config.run_dir is None:
            return False
        out_path = self.config.run_dir / relative_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(bytes(data))
        return True

    def write_profile_summary(self, relative_path: str | Path = "summary.json") -> Path | None:
        if self.mode not in {"profile", "debug"} or self.config.run_dir is None:
            return None
        out_path = self.config.run_dir / relative_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.summary(), indent=2, sort_keys=True), encoding="utf-8")
        return out_path

    def artifact_flags(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "node_packets_allowed": self.allows_node_packets,
            "visual_artifacts_allowed": self.allows_visual_artifacts,
            "jsonl_allowed": self.allows_jsonl,
            "jsonl_write_attempted": bool(self._jsonl_write_attempted),
            "image_write_attempted": bool(self._image_write_attempted),
            "artifact_write_attempted": bool(self._artifact_write_attempted),
        }

    def summary(self) -> dict[str, Any]:
        timing_summary = {}
        for name, values in self._timings_ms.items():
            if not values:
                continue
            ordered = sorted(float(value) for value in values)
            timing_summary[name] = {
                "count": len(ordered),
                "total_ms": round(sum(ordered), 3),
                "min_ms": round(ordered[0], 3),
                "max_ms": round(ordered[-1], 3),
                "avg_ms": round(sum(ordered) / len(ordered), 3),
            }
        return {
            "mode": self.mode,
            "events": list(self._events),
            "dropped_event_count": int(self._dropped_events),
            "counters": dict(self._counters),
            "timings_ms": timing_summary,
            "profile_traces": list(self._profile_traces),
            "artifact_flags": self.artifact_flags(),
        }
