from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Candidate:
    source: str
    score: float = 0.0
    geometry: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    rejection_reason: str = ""
    selected: bool = False
    debug_stage: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "score": float(self.score),
            "geometry": dict(self.geometry),
            "metrics": dict(self.metrics),
            "rejection_reason": self.rejection_reason,
            "selected": bool(self.selected),
            "debug_stage": self.debug_stage,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "Candidate":
        return Candidate(
            source=str(data.get("source", "")),
            score=float(data.get("score", 0.0) or 0.0),
            geometry=dict(data.get("geometry", {})) if isinstance(data.get("geometry", {}), dict) else {},
            metrics={str(k): float(v) for k, v in dict(data.get("metrics", {})).items()} if isinstance(data.get("metrics", {}), dict) else {},
            rejection_reason=str(data.get("rejection_reason", "")),
            selected=bool(data.get("selected", False)),
            debug_stage=str(data.get("debug_stage", "")),
        )


def normalize_candidate(item: Candidate | dict[str, Any]) -> Candidate:
    if isinstance(item, Candidate):
        return Candidate.from_dict(item.to_dict())
    data = dict(item)
    geometry: dict[str, Any] = {}
    metrics: dict[str, float] = {}
    for key in ("quad", "box", "center", "points"):
        if key in data:
            geometry[key] = data[key]
    for key in (
        "aspect",
        "extent",
        "edge_support",
        "row_support",
        "hsv_support",
        "line_support",
        "quad_residual",
        "lap_index_alignment_error",
        "ocr_confidence",
        "valid_field_count",
        "mask_coverage",
        "contour_count",
    ):
        if key in data:
            try:
                metrics[key] = float(data[key])
            except (TypeError, ValueError):
                pass
    source = str(data.get("source", data.get("kind", "candidate")))
    score = float(data.get("score", 0.0) or 0.0)
    return Candidate(
        source=source,
        score=score,
        geometry=geometry,
        metrics=metrics,
        rejection_reason=str(data.get("rejection_reason", data.get("reason", ""))),
        selected=bool(data.get("selected", False)),
        debug_stage=str(data.get("debug_stage", "")),
    )


def candidate_summary(candidates: list[Candidate | dict[str, Any]]) -> dict[str, Any]:
    normalized = [normalize_candidate(candidate) for candidate in candidates]
    selected = [candidate for candidate in normalized if candidate.selected]
    rejected = [candidate for candidate in normalized if candidate.rejection_reason]
    metrics: dict[str, dict[str, float]] = {}
    for candidate in normalized:
        for key, value in candidate.metrics.items():
            bucket = metrics.setdefault(key, {"min": value, "max": value, "sum": 0.0, "count": 0.0})
            bucket["min"] = min(bucket["min"], value)
            bucket["max"] = max(bucket["max"], value)
            bucket["sum"] += value
            bucket["count"] += 1.0
    for bucket in metrics.values():
        bucket["avg"] = bucket["sum"] / max(1.0, bucket["count"])
    return {
        "candidate_count": len(normalized),
        "selected_count": len(selected),
        "rejected_count": len(rejected),
        "metrics": metrics,
        "candidates": [candidate.to_dict() for candidate in normalized],
    }
