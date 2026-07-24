from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from ..models import NodeSpec
from ..packets import Packet


NodeHandler = Callable[[NodeSpec, Packet, list[Packet], Any], Packet]


@dataclass(frozen=True)
class WorkflowNodeContext:
    as_bgr: Callable[[Any], Any]
    adjust_brightness_contrast: Callable[[Any, int, int], Any]
    auto_card_roi_select: Callable[[Any, dict[str, Any]], dict[str, Any]]
    auto_brightness_contrast_choice: Callable[[Any, dict[str, Any]], dict[str, Any]]
    odd: Callable[[int, int], int]
    rfdetr_metadata: Callable[..., dict[str, Any]]


class WorkflowNodeDispatcher:
    """Dispatch node execution without owning node implementation details."""

    def __init__(self, fallback_handler: NodeHandler) -> None:
        self.fallback_handler = fallback_handler
        self.handlers: dict[str, NodeHandler] = {}

    def register(self, node_type: str, handler: NodeHandler) -> None:
        self.handlers[str(node_type)] = handler

    def run_node(self, node: NodeSpec, packet: Packet, inputs: list[Packet], original: Any) -> Packet:
        handler = self.handlers.get(node.type, self.fallback_handler)
        return handler(node, packet, inputs, original)
