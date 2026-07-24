from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .camera_gate import Layer0CameraGate, Layer0GateResult, Layer0State
from .frame_scheduler import FrameScheduler, FrameSubmitResult


@dataclass(frozen=True)
class Layer0SchedulingDecision:
    frame_id: str
    gate: Layer0GateResult
    user_state: str
    scheduled: bool
    submit_result: FrameSubmitResult | None = None


class Layer0ScheduledOcrController:
    """Connect Layer 0 gate output to the heavy OCR scheduler."""

    def __init__(
        self,
        gate: Layer0CameraGate,
        scheduler: FrameScheduler,
        *,
        analyzable_states: set[Layer0State] | None = None,
    ) -> None:
        self.gate = gate
        self.scheduler = scheduler
        self.analyzable_states = analyzable_states or {"ANALYZE_READY"}

    def handle_frame(self, frame_id: str, frame_bgr: np.ndarray, *, payload: Any | None = None) -> Layer0SchedulingDecision:
        self.scheduler.submit_preview_frame()
        gate_result = self.gate.analyze(frame_bgr)
        if gate_result.state not in self.analyzable_states:
            return Layer0SchedulingDecision(
                frame_id=str(frame_id),
                gate=gate_result,
                user_state=self._user_state_for_gate(gate_result.state),
                scheduled=False,
                submit_result=None,
            )
        submit = self.scheduler.submit(str(frame_id), frame_bgr if payload is None else payload)
        if submit.status in {"ignored_post_lock", "reused_post_lock"}:
            user_state = "LOCKED"
        else:
            user_state = "ANALYZING"
        return Layer0SchedulingDecision(
            frame_id=str(frame_id),
            gate=gate_result,
            user_state=user_state,
            scheduled=submit.status in {"queued", "dropped_stale_then_queued"},
            submit_result=submit,
        )

    @staticmethod
    def _user_state_for_gate(state: Layer0State) -> str:
        if state == "NO_SCREEN":
            return "NO_SCREEN"
        if state in {"TOO_BLURRY", "TOO_GLARED", "TOO_DARK", "TOO_ANGLED", "TOO_FAR"}:
            return "NEEDS_REPOSITION"
        if state in {"CANDIDATE_VISIBLE", "AIMING"}:
            return "AIMING"
        if state == "ANALYZE_READY":
            return "ANALYZING"
        return "AIMING"
