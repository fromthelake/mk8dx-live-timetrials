from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .candidates import Candidate, candidate_summary, normalize_candidate


@dataclass
class Packet:
    image: np.ndarray | None = None
    mask: np.ndarray | None = None
    edges: np.ndarray | None = None
    lines: list[dict[str, float]] = field(default_factory=list)
    h_lines: list[dict[str, float]] = field(default_factory=list)
    v_lines: list[dict[str, float]] = field(default_factory=list)
    h_clusters: list[dict[str, float]] = field(default_factory=list)
    v_clusters: list[dict[str, float]] = field(default_factory=list)
    contours: list[np.ndarray] = field(default_factory=list)
    mask_candidates: list[np.ndarray] = field(default_factory=list)
    anchors: dict[str, list[dict[str, float]]] = field(default_factory=dict)
    anchor_scores: dict[str, float] = field(default_factory=dict)
    geometry_residual: dict[str, Any] = field(default_factory=dict)
    gate_result: dict[str, Any] = field(default_factory=dict)
    candidate_quads: list[dict[str, Any]] = field(default_factory=list)
    candidates: list[Candidate] = field(default_factory=list)
    quad: list[list[float]] | None = None
    roi_box: list[int] | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    stages: dict[str, np.ndarray] = field(default_factory=dict)

    def copy(self) -> "Packet":
        return Packet(
            image=None if self.image is None else self.image.copy(),
            mask=None if self.mask is None else self.mask.copy(),
            edges=None if self.edges is None else self.edges.copy(),
            lines=list(self.lines),
            h_lines=list(self.h_lines),
            v_lines=list(self.v_lines),
            h_clusters=list(self.h_clusters),
            v_clusters=list(self.v_clusters),
            contours=[contour.copy() for contour in self.contours],
            mask_candidates=[mask.copy() for mask in self.mask_candidates],
            anchors={key: [dict(item) for item in val] for key, val in self.anchors.items()},
            anchor_scores=dict(self.anchor_scores),
            geometry_residual=dict(self.geometry_residual),
            gate_result=dict(self.gate_result),
            candidate_quads=[dict(item) for item in self.candidate_quads],
            candidates=[normalize_candidate(candidate) for candidate in self.candidates],
            quad=None if self.quad is None else [list(pt) for pt in self.quad],
            roi_box=None if self.roi_box is None else list(self.roi_box),
            meta=dict(self.meta),
            stages=dict(self.stages),
        )


def quad_aspect(quad: list[list[float]] | np.ndarray | None) -> float | None:
    if quad is None:
        return None
    pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 4:
        return None
    top = float(np.linalg.norm(pts[1] - pts[0]))
    bottom = float(np.linalg.norm(pts[2] - pts[3]))
    left = float(np.linalg.norm(pts[3] - pts[0]))
    right = float(np.linalg.norm(pts[2] - pts[1]))
    return max(1.0, 0.5 * (top + bottom)) / max(1.0, 0.5 * (left + right))


def quad_bounds(quad: list[list[float]] | np.ndarray | None) -> list[float] | None:
    if quad is None:
        return None
    pts = np.asarray(quad, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return None
    return [float(np.min(pts[:, 0])), float(np.min(pts[:, 1])), float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))]


def annotate_packet_quality(packet: Packet) -> None:
    metrics: dict[str, float] = {}
    if packet.mask is not None:
        metrics["mask_coverage"] = float(np.mean(packet.mask > 0))
    if packet.contours:
        metrics["contour_count"] = float(len(packet.contours))
    if packet.quad is not None:
        bounds = quad_bounds(packet.quad)
        aspect = quad_aspect(packet.quad)
        if aspect is not None:
            metrics["quad_aspect"] = float(aspect)
        if bounds is not None:
            metrics["quad_width"] = float(bounds[2] - bounds[0])
            metrics["quad_height"] = float(bounds[3] - bounds[1])
    if packet.geometry_residual:
        for key in ("max_column_drift_px", "max_total_edge_error_px", "max_lap_strip_error_px", "score"):
            if key in packet.geometry_residual:
                try:
                    metrics[f"geometry_{key}"] = float(packet.geometry_residual[key])
                except (TypeError, ValueError):
                    pass
    ocr = packet.meta.get("seven_segment_ocr")
    if isinstance(ocr, dict):
        fields = ocr.get("fields") or {}
        if isinstance(fields, dict):
            valid = 0
            confidences: list[float] = []
            for value in fields.values():
                if isinstance(value, dict):
                    valid += int(bool(value.get("valid", False)))
                    if "confidence" in value:
                        try:
                            confidences.append(float(value["confidence"]))
                        except (TypeError, ValueError):
                            pass
            metrics["valid_field_count"] = float(valid)
            if confidences:
                metrics["ocr_confidence"] = float(np.mean(confidences))
    if packet.candidate_quads and not packet.candidates:
        packet.candidates = [normalize_candidate(item) for item in packet.candidate_quads]
        if packet.candidates:
            best_idx = max(range(len(packet.candidates)), key=lambda idx: packet.candidates[idx].score)
            packet.candidates[best_idx].selected = True
    if packet.candidates:
        packet.meta["candidate_summary"] = candidate_summary(packet.candidates)
    if metrics:
        packet.meta["quality_metrics"] = {**dict(packet.meta.get("quality_metrics") or {}), **metrics}
