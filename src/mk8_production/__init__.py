"""MK8 webcam OCR engine (lean subset for LiveTrial).

Only the workflow OCR engine and its data contracts are retained. The live
web-service runtime, camera gate, frame scheduler, layer-0 scheduler, consensus
session and evidence logger are part of the original server product and are not
used by the standalone LiveTrial pipeline, so they were removed.
"""

from .contracts import ResolvedScenario, WorkflowResultState
from .workflow_ocr_engine import (
    DEFAULT_WEBCAM_WORKFLOW,
    WorkflowOcrArtifactFlags,
    WorkflowOcrEngine,
    WorkflowOcrEngineConfig,
    WorkflowOcrPrewarmResult,
    WorkflowOcrResult,
)

__all__ = [
    "DEFAULT_WEBCAM_WORKFLOW",
    "ResolvedScenario",
    "WorkflowOcrArtifactFlags",
    "WorkflowOcrEngine",
    "WorkflowOcrEngineConfig",
    "WorkflowOcrPrewarmResult",
    "WorkflowOcrResult",
    "WorkflowResultState",
]
