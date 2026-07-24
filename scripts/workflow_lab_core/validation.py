from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Any

from .registry import DATA_TYPE_ANY, DATA_TYPE_QUAD, node_input_type, node_output_type


GUIDED_DEBUG_HINTS: dict[str, str] = {
    "yellow_leaks_to_background": "Inspect HSVMask/LabColorMask/LabYellowMask/ColorEdgeVoteMask first. The card/yellow evidence should be white and most background black; if scenery leaks in, raise saturation/lightness gates or add MaskCleanup before edges.",
    "no_contour_found": "Inspect MaskCleanup and Dilation. The card/frame must form connected binary evidence before FindContours; if CLEAN is solid but cropped at the edge, widen SpatialROI before tuning contours.",
    "quad_wrong": "Inspect SpatialROI -> MaskCleanup -> CannyEdges -> HoughLinesP -> ClusterLines -> QuadSelect. QUAD needs at least two useful horizontal and two useful vertical card-side clusters; missing sides usually mean ROI is too tight or Hough is too strict.",
    "warp_skewed": "Inspect OrderQuadPoints and PerspectiveWarp mode. ROI-local quads need RoiRestore before full-frame warp, and TL/TR/BR/BL labels must follow the real card corners.",
    "grid_next_to_digits": "Inspect CanonicalPlayerBoxAlign, FixedMK8Grid mode, and RFDetrDynamicLapGrid alignment before OCR. A whole-grid shift is warp/alignment; row-only drift is DYGRID.",
    "ocr_mismatch": "Inspect SevenSegmentOCRProbe and 7SEG Debug. Check final OCR boxes, winning template footprint, and a..g segment states; use total=sum(laps) as confidence only, never as runtime fallback.",
}


@dataclass(frozen=True)
class WorkflowValidationWarning:
    code: str
    severity: str
    node_id: str
    node_type: str
    node_title: str
    message: str
    guidance: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "node_id": self.node_id,
            "node_type": self.node_type,
            "node_title": self.node_title,
            "message": self.message,
            "guidance": self.guidance,
        }


def _get(node: Any, key: str, default: Any = None) -> Any:
    if isinstance(node, dict):
        return node.get(key, default)
    return getattr(node, key, default)


def _node_id(node: Any) -> str:
    return str(_get(node, "id", ""))


def _node_type(node: Any) -> str:
    return str(_get(node, "type", ""))


def _node_title(node: Any) -> str:
    return str(_get(node, "title", _node_type(node)))


def _node_inputs(node: Any) -> list[str]:
    inputs = _get(node, "inputs", [])
    return [str(item) for item in inputs] if isinstance(inputs, list) else []


def _node_params(node: Any) -> dict[str, Any]:
    params = _get(node, "params", {})
    return params if isinstance(params, dict) else {}


def _warning(node: Any, code: str, severity: str, message: str, guidance: str) -> WorkflowValidationWarning:
    return WorkflowValidationWarning(
        code=code,
        severity=severity,
        node_id=_node_id(node),
        node_type=_node_type(node),
        node_title=_node_title(node),
        message=message,
        guidance=guidance,
    )


def _upstream_types(node_id: str, node_by_id: dict[str, Any]) -> set[str]:
    seen: set[str] = set()
    types: set[str] = set()
    stack = list(_node_inputs(node_by_id[node_id]))
    while stack:
        src = stack.pop()
        if src in seen or src not in node_by_id:
            continue
        seen.add(src)
        types.add(_node_type(node_by_id[src]))
        stack.extend(_node_inputs(node_by_id[src]))
    return types


def _reachable_from_input(nodes: list[Any], node_by_id: dict[str, Any]) -> set[str]:
    roots = [_node_id(node) for node in nodes if _node_type(node) == "InputImage"]
    if not roots and nodes:
        roots = [_node_id(nodes[0])]
    outgoing: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        node_id = _node_id(node)
        for src in _node_inputs(node):
            if src in node_by_id:
                outgoing[src].append(node_id)
    seen: set[str] = set()
    queue = deque(roots)
    while queue:
        current = queue.popleft()
        if current in seen or current not in node_by_id:
            continue
        seen.add(current)
        queue.extend(outgoing.get(current, []))
    return seen


def validate_workflow_graph(nodes: list[Any]) -> list[WorkflowValidationWarning]:
    node_by_id = {_node_id(node): node for node in nodes if _node_id(node)}
    reachable = _reachable_from_input(nodes, node_by_id)
    warnings: list[WorkflowValidationWarning] = []
    quad_sources = {
        "ContourApproximation",
        "QuadGeometryFilter",
        "OrderQuadPoints",
        "GridIntersections",
        "QuadSelect",
        "YellowEdgeLineQuadSelect",
        "SemanticAnchorQuad",
        "MK8PlayerBoxCandidateSelect",
        "RoiRestore",
        "IterativeRefit",
        "PostWarpGate",
    }

    for node in nodes:
        node_id = _node_id(node)
        node_type = _node_type(node)
        inputs = _node_inputs(node)
        upstream = _upstream_types(node_id, node_by_id) if node_id in node_by_id else set()
        params = _node_params(node)

        if node_id and node_id not in reachable:
            warnings.append(_warning(
                node,
                "disconnected_from_input",
                "warning",
                "This block is not reachable from Input.",
                "Connect it from Input or a reachable upstream block before relying on its output.",
            ))

        if node_type == "FlowJoin" and len([src for src in inputs if src in node_by_id]) < 2:
            warnings.append(_warning(
                node,
                "join_without_multiple_inputs",
                "info",
                "JOIN has fewer than two connected inputs.",
                "A JOIN is useful when multiple branches feed one downstream block; otherwise a direct connection is clearer.",
            ))

        if node_type == "ContourApproximation" and "FindContours" not in upstream:
            warnings.append(_warning(
                node,
                "contour_approx_without_find_contours",
                "warning",
                "ContourApproximation has no upstream FindContours block.",
                GUIDED_DEBUG_HINTS["no_contour_found"],
            ))

        if node_type in {"PerspectiveWarp", "FullFrameWarpPreview"} and not (upstream & quad_sources):
            warnings.append(_warning(
                node,
                "warp_without_quad",
                "warning",
                f"{node_type} has no upstream quad-producing block.",
                GUIDED_DEBUG_HINTS["warp_skewed"],
            ))

        if node_type == "PerspectiveWarp":
            mode = str(params.get("mode", "")).lower()
            if "full image" in mode and "SpatialROI" in upstream and "RoiRestore" not in upstream:
                warnings.append(_warning(
                    node,
                    "roi_quad_without_restore",
                    "warning",
                    "Full-image warp follows an ROI-local path without RoiRestore.",
                    GUIDED_DEBUG_HINTS["warp_skewed"],
                ))

        if node_type == "SevenSegmentOCRProbe":
            if "ResizeToCanonical" not in upstream and "CanonicalPlayerBoxAlign" not in upstream:
                warnings.append(_warning(
                    node,
                    "ocr_without_canonical_frame",
                    "warning",
                    "OCR is missing a canonical-frame normalization step upstream.",
                    GUIDED_DEBUG_HINTS["ocr_mismatch"],
                ))
            if "FixedMK8Grid" not in upstream and "RFDetrDynamicLapGrid" not in upstream:
                warnings.append(_warning(
                    node,
                    "ocr_without_grid",
                    "warning",
                    "OCR has no upstream fixed or dynamic MK8 grid block.",
                    GUIDED_DEBUG_HINTS["grid_next_to_digits"],
                ))

        expected_input = node_input_type(node_type)
        if expected_input != DATA_TYPE_ANY and inputs:
            for src in inputs:
                if src not in node_by_id:
                    warnings.append(_warning(
                        node,
                        "missing_input_source",
                        "warning",
                        f"Input references missing block id {src}.",
                        "Remove the stale connection or reconnect it to an existing block.",
                    ))
                    continue
                src_type = node_output_type(_node_type(node_by_id[src]))
                if expected_input == DATA_TYPE_QUAD and src_type != DATA_TYPE_QUAD and not (upstream & quad_sources):
                    warnings.append(_warning(
                        node,
                        "datatype_mismatch",
                        "warning",
                        f"{_node_type(node_by_id[src])} outputs {src_type}, but {node_type} expects {expected_input}.",
                        "Route through the block that produces the required datatype, or add a JOIN only when the target can consume mixed evidence.",
                    ))
    return warnings
