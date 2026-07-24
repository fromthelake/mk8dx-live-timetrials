from __future__ import annotations

from copy import deepcopy
from typing import Any


WORKFLOW_SCHEMA_VERSION = 2

NODE_FIELDS = {
    "id",
    "type",
    "title",
    "enabled",
    "params",
    "inputs",
    "input_ports",
    "output_ports",
    "x",
    "y",
}


def normalize_workflow_node(raw: dict[str, Any]) -> dict[str, Any]:
    node = {key: deepcopy(raw.get(key)) for key in NODE_FIELDS if key in raw}
    node["id"] = str(node.get("id") or "")
    node["type"] = str(node.get("type") or "InputImage")
    node["title"] = str(node.get("title") or node["type"])
    node["enabled"] = bool(node.get("enabled", True))
    node["params"] = dict(node.get("params", {})) if isinstance(node.get("params", {}), dict) else {}
    node["inputs"] = [str(item) for item in node.get("inputs", [])] if isinstance(node.get("inputs", []), list) else []
    node["input_ports"] = dict(node.get("input_ports", {})) if isinstance(node.get("input_ports", {}), dict) else {}
    node["output_ports"] = dict(node.get("output_ports", {})) if isinstance(node.get("output_ports", {}), dict) else {}
    node["x"] = int(node.get("x", 0) or 0)
    node["y"] = int(node.get("y", 0) or 0)
    return node


def normalize_workflow_document(raw: dict[str, Any]) -> dict[str, Any]:
    data = deepcopy(raw) if isinstance(raw, dict) else {}
    data["workflow_schema_version"] = int(data.get("workflow_schema_version") or data.get("schema_version") or WORKFLOW_SCHEMA_VERSION)
    data["name"] = str(data.get("name", "workflow"))
    data["version"] = int(data.get("version", 1) or 1)
    data["notes"] = str(data.get("notes", ""))
    data["last_updated"] = str(data.get("last_updated", ""))
    data["apk_flow_source"] = str(data.get("apk_flow_source", ""))
    data["apk_stage_order"] = list(data.get("apk_stage_order", [])) if isinstance(data.get("apk_stage_order", []), list) else []
    data["display_name"] = str(data.get("display_name", data.get("name", "workflow")))
    data["input_state"] = dict(data.get("input_state", {})) if isinstance(data.get("input_state", {}), dict) else {}
    data["autosave_enabled"] = bool(data.get("autosave_enabled", True))
    data["saved_path"] = str(data.get("saved_path", ""))
    data["history"] = list(data.get("history", [])) if isinstance(data.get("history", []), list) else []
    data["nodes"] = [
        normalize_workflow_node(node)
        for node in data.get("nodes", [])
        if isinstance(node, dict)
    ]
    return data
