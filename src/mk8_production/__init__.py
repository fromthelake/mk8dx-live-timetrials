"""Production-facing MK8 webcam OCR components."""

from .consensus import ConsensusConfig, ConsensusSession, ConsensusSnapshot, ConsensusState
from .contracts import ResolvedScenario, WorkflowResultState
from .camera_gate import Layer0CameraGate, Layer0GateConfig, Layer0GateResult, Layer0State
from .evidence_logger import EvidenceLogger, EvidenceLoggerConfig, EvidenceMode
from .frame_scheduler import (
    FrameJob,
    FrameScheduler,
    FrameSchedulerConfig,
    FrameSchedulerStats,
    FrameSubmitResult,
)
from .layer0_scheduler import Layer0ScheduledOcrController, Layer0SchedulingDecision
from .web_runtime import (
    BrowserFrameRecorder,
    BrowserFrameRecorderConfig,
    BrowserFrameSession,
    CameraSourceRequest,
    OcrBackgroundSession,
    decode_uploaded_frame,
    make_browser_frame_recorder,
)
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
    "ConsensusConfig",
    "ConsensusSession",
    "ConsensusSnapshot",
    "ConsensusState",
    "BrowserFrameRecorder",
    "BrowserFrameRecorderConfig",
    "BrowserFrameSession",
    "CameraSourceRequest",
    "EvidenceLogger",
    "EvidenceLoggerConfig",
    "EvidenceMode",
    "FrameJob",
    "FrameScheduler",
    "FrameSchedulerConfig",
    "FrameSchedulerStats",
    "FrameSubmitResult",
    "Layer0CameraGate",
    "Layer0GateConfig",
    "Layer0GateResult",
    "Layer0ScheduledOcrController",
    "Layer0SchedulingDecision",
    "Layer0State",
    "OcrBackgroundSession",
    "ResolvedScenario",
    "WorkflowOcrArtifactFlags",
    "WorkflowOcrEngine",
    "WorkflowOcrEngineConfig",
    "WorkflowOcrPrewarmResult",
    "WorkflowOcrResult",
    "WorkflowResultState",
    "decode_uploaded_frame",
    "make_browser_frame_recorder",
]
