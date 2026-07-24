from __future__ import annotations

from typing import Any


def build_submission_preview(fields: dict[str, Any], run_id: str = "preview") -> dict[str, Any]:
    player = fields.get("player", {}) if isinstance(fields.get("player", {}), dict) else {}
    ghost = fields.get("ghost", {}) if isinstance(fields.get("ghost", {}), dict) else {}
    return {
        "run_id": run_id,
        "submissions": [
            {
                "source": "workflow_lab_preview",
                "player": player,
                "ghost": ghost,
                "delta_ms": None,
                "track": None,
                "mode": None,
                "metadata": {
                    "canonical_export": "scripts/submission_builder.py",
                    "status": "preview_only",
                },
            }
        ],
    }
