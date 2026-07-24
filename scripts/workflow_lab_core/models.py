from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .serialization import NODE_FIELDS, WORKFLOW_SCHEMA_VERSION, normalize_workflow_document


FLOW_SLOT_WIDTH = 260
FLOW_SLOT_HEIGHT = 205
FLOW_SLOT_GAP_X = 70
FLOW_SLOT_GAP_Y = 40
FLOW_SLOT_GRID_X = FLOW_SLOT_WIDTH + FLOW_SLOT_GAP_X
FLOW_SLOT_GRID_Y = FLOW_SLOT_HEIGHT + FLOW_SLOT_GAP_Y
FLOW_SLOT_PAD_X = 48
FLOW_SLOT_PAD_Y = 48

MK8_INTERNAL_ANCHOR_SLOT_LAYOUT: dict[tuple[str, str, int], tuple[int, int]] = {
    ("InputImage", "", 0): (0, 0),
    ("SpatialROI", "", 0): (1, 0),
    ("BrightnessContrast", "", 0): (2, 0),
    ("HSVMask", "", 0): (3, 0),
    ("Morphology", "HSV Morphology", 0): (4, 0),
    ("LapIndexTemplateMatch", "", 0): (5, 0),
    ("Grayscale", "", 0): (3, 1),
    ("CLAHE", "", 0): (4, 1),
    ("AdaptiveThreshold", "", 0): (5, 1),
    ("TotalTimeEdgeAnchor", "", 0): (6, 1),
    ("LapStripEdgeAnchor", "", 0): (6, 2),
    ("CannyEdges", "", 0): (6, 3),
    ("HoughLinesP", "", 0): (7, 3),
    ("AngleFilterLines", "", 0): (8, 3),
    ("ClusterLines", "", 0): (9, 3),
    ("FlowJoin", "Anchor Evidence Join", 0): (10, 0),
    ("SemanticAnchorQuad", "", 0): (11, 0),
    ("FullFrameWarpPreview", "", 0): (12, 0),
    ("GeometryResidualScore", "Geometry Score A", 0): (13, 0),
    ("IterativeRefit", "", 0): (14, 0),
    ("GeometryResidualScore", "Geometry Score B", 0): (15, 0),
    ("PostWarpGate", "", 0): (16, 0),
    ("FixedMK8Grid", "", 0): (17, 0),
    ("DigitCentering", "", 0): (18, 0),
}


def safe_node_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


@dataclass
class NodeSpec:
    id: str
    type: str
    title: str
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)
    input_ports: dict[str, str] = field(default_factory=dict)
    output_ports: dict[str, int] = field(default_factory=dict)
    x: int = 0
    y: int = 0


@dataclass
class Workflow:
    name: str
    version: int
    nodes: list[NodeSpec]
    workflow_schema_version: int = WORKFLOW_SCHEMA_VERSION
    notes: str = ""
    last_updated: str = ""
    apk_flow_source: str = ""
    apk_stage_order: list[str] = field(default_factory=list)
    template_source: str | None = None
    is_template_copy: bool = False
    display_name: str = ""
    input_state: dict[str, Any] = field(default_factory=dict)
    autosave_enabled: bool = True
    saved_path: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "workflow_schema_version": self.workflow_schema_version,
            "name": self.name,
            "version": self.version,
            "notes": self.notes,
            "last_updated": self.last_updated,
            "apk_flow_source": self.apk_flow_source,
            "apk_stage_order": list(self.apk_stage_order),
            "template_source": self.template_source,
            "is_template_copy": self.is_template_copy,
            "display_name": self.display_name or self.name,
            "input_state": dict(self.input_state),
            "autosave_enabled": bool(self.autosave_enabled),
            "saved_path": self.saved_path,
            "history": self.history,
            "nodes": [node.__dict__ for node in self.nodes],
        }

    @staticmethod
    def from_json(data: dict[str, Any]) -> "Workflow":
        data = normalize_workflow_document(data)
        nodes: list[NodeSpec] = []
        for raw_node in data.get("nodes", []):
            node = dict(raw_node)
            if not node.get("id"):
                node["id"] = safe_node_id(str(node.get("type", "node")).lower())
            nodes.append(NodeSpec(**{key: node[key] for key in NODE_FIELDS if key in node}))
        return Workflow(
            name=str(data.get("name", "workflow")),
            version=int(data.get("version", 1)),
            workflow_schema_version=int(data.get("workflow_schema_version", WORKFLOW_SCHEMA_VERSION)),
            notes=str(data.get("notes", "")),
            last_updated=str(data.get("last_updated", "")),
            apk_flow_source=str(data.get("apk_flow_source", "")),
            apk_stage_order=[str(item) for item in data.get("apk_stage_order", [])] if isinstance(data.get("apk_stage_order", []), list) else [],
            template_source=data.get("template_source"),
            is_template_copy=bool(data.get("is_template_copy", False)),
            display_name=str(data.get("display_name", data.get("name", "workflow"))),
            input_state=dict(data.get("input_state", {})) if isinstance(data.get("input_state", {}), dict) else {},
            autosave_enabled=bool(data.get("autosave_enabled", True)),
            saved_path=str(data.get("saved_path", "")),
            history=list(data.get("history", [])) if isinstance(data.get("history", []), list) else [],
            nodes=nodes,
        )


def flow_slot_origin(col: int, row: int) -> tuple[int, int]:
    return FLOW_SLOT_PAD_X + int(col) * FLOW_SLOT_GRID_X, FLOW_SLOT_PAD_Y + int(row) * FLOW_SLOT_GRID_Y


def mk8_internal_anchor_slots_by_node(nodes: list[NodeSpec]) -> dict[str, tuple[int, int]]:
    counters: defaultdict[tuple[str, str], int] = defaultdict(int)
    slots: dict[str, tuple[int, int]] = {}
    fallback_col = 0
    for node in nodes:
        exact_key = (node.type, node.title, counters[(node.type, node.title)])
        title_key = node.title if exact_key in MK8_INTERNAL_ANCHOR_SLOT_LAYOUT else ""
        counter_key = (node.type, title_key)
        ordinal = counters[counter_key]
        counters[counter_key] += 1
        col, row = MK8_INTERNAL_ANCHOR_SLOT_LAYOUT.get((node.type, title_key, ordinal), (fallback_col, 4 + ordinal))
        fallback_col = max(fallback_col + 1, col + 1)
        slots[node.id] = (col, row)
    return slots


def apply_mk8_internal_anchor_slot_layout(workflow: Workflow) -> None:
    slots = mk8_internal_anchor_slots_by_node(workflow.nodes)
    for node in workflow.nodes:
        slot = slots.get(node.id)
        if slot is not None:
            node.x, node.y = flow_slot_origin(slot[0], slot[1])
