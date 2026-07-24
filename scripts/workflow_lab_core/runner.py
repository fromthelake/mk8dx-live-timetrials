from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from .models import NodeSpec, Workflow
from .packets import Packet


class BasePipelineRunner:
    """Workflow execution orchestration.

    Node behavior is intentionally supplied by subclasses. This keeps the
    scheduling/cache/profile logic reusable without importing the large
    Workflow Lab implementation module back into core.
    """

    def __init__(
        self,
        workflow: Workflow,
        rel_grid: dict[str, Any] | None = None,
        cache: dict[tuple[str, str, str], Any] | None = None,
    ) -> None:
        self.workflow = workflow
        self.rel_grid = rel_grid or {}
        self.cache = cache if cache is not None else {}
        self._ordered_nodes: list[NodeSpec] | None = None

    def order(self) -> list[NodeSpec]:
        if self._ordered_nodes is not None:
            return self._ordered_nodes
        node_by_id = {node.id: node for node in self.workflow.nodes}
        indegree = {node.id: 0 for node in self.workflow.nodes}
        outgoing: dict[str, list[str]] = defaultdict(list)
        for node in self.workflow.nodes:
            for src in node.inputs:
                if src in node_by_id:
                    indegree[node.id] += 1
                    outgoing[src].append(node.id)
        queue = deque([node.id for node in self.workflow.nodes if indegree[node.id] == 0])
        ordered: list[NodeSpec] = []
        while queue:
            nid = queue.popleft()
            ordered.append(node_by_id[nid])
            for dst in outgoing[nid]:
                indegree[dst] -= 1
                if indegree[dst] == 0:
                    queue.append(dst)
        if len(ordered) != len(self.workflow.nodes):
            self._ordered_nodes = self.workflow.nodes
            return self._ordered_nodes
        self._ordered_nodes = ordered
        return ordered

    def make_initial_packet(self, image: Any, stages: dict[str, Any]) -> Packet:
        return Packet(image=image, stages=stages)

    def copy_packet(self, packet: Any) -> Any:
        return packet.copy()

    def annotate_packet_quality(self, packet: Any) -> None:
        return None

    def preferred_stage_for_node(self, node_type: str) -> str:
        return ""

    def _run_node(self, node: NodeSpec, pkt: Any, inputs: list[Any], original: Any) -> Any:
        raise NotImplementedError

    def should_skip_node(self, node: NodeSpec, inputs: list[Any], execution_mode: str) -> tuple[bool, str]:
        if any(bool(getattr(packet, "meta", {}).get("skipped_by_condition")) for packet in inputs):
            return True, "upstream_skipped_by_condition"
        return False, ""

    def make_skipped_packet(self, primary: Any, node: NodeSpec, reason: str) -> Any:
        skipped = self.copy_packet(primary)
        skipped.meta = dict(getattr(skipped, "meta", {}) or {})
        skipped.meta["skipped_by_condition"] = True
        skipped.meta["skip_reason"] = str(reason)
        skipped.meta["skipped_node_id"] = node.id
        skipped.meta["skipped_node_type"] = node.type
        skipped.stages = {}
        return skipped

    def downstream_node_ids(self, node_id: str) -> list[str]:
        return [node.id for node in self.workflow.nodes if node_id in node.inputs]

    def dependency_node_ids(self, target_node_ids: set[str]) -> set[str]:
        node_by_id = {node.id: node for node in self.workflow.nodes}
        required: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in required or node_id not in node_by_id:
                return
            required.add(node_id)
            for src in node_by_id[node_id].inputs:
                visit(src)

        for target_node_id in target_node_ids:
            visit(target_node_id)
        return required

    def focused_node_ids(self, target_node_id: str, *, include_next: bool = False) -> set[str]:
        targets = {target_node_id}
        if include_next:
            targets.update(self.downstream_node_ids(target_node_id))
        return self.dependency_node_ids(targets)

    def run_one(
        self,
        label: str,
        image: Any,
        *,
        execution_mode: str = "lab",
        collect_profile: bool = False,
        keep_node_packets: bool = True,
    ) -> dict[str, Any]:
        return self._run_one_limited(
            label,
            image,
            execution_mode=execution_mode,
            collect_profile=collect_profile,
            keep_node_packets=keep_node_packets,
            active_node_ids=None,
            preferred_result_node_id=None,
        )

    def run_focused(
        self,
        label: str,
        image: Any,
        target_node_id: str,
        *,
        include_next: bool = False,
        execution_mode: str = "lab",
        collect_profile: bool = False,
        keep_node_packets: bool = True,
    ) -> dict[str, Any]:
        active_node_ids = self.focused_node_ids(target_node_id, include_next=include_next)
        result = self._run_one_limited(
            label,
            image,
            execution_mode=execution_mode,
            collect_profile=collect_profile,
            keep_node_packets=keep_node_packets,
            active_node_ids=active_node_ids,
            preferred_result_node_id=target_node_id,
        )
        result["focused"] = {
            "target_node_id": target_node_id,
            "include_next": bool(include_next),
            "active_node_ids": sorted(active_node_ids),
        }
        return result

    def _run_one_limited(
        self,
        label: str,
        image: Any,
        *,
        execution_mode: str,
        collect_profile: bool,
        keep_node_packets: bool,
        active_node_ids: set[str] | None,
        preferred_result_node_id: str | None,
    ) -> dict[str, Any]:
        mode = str(execution_mode).lower()
        fast = mode in {"fast", "production"}
        production = mode == "production"
        packets: dict[str, Any] = {}
        signatures: dict[str, str] = {}
        stages: dict[str, Any] = {"Raw": image.copy()} if not fast else {}
        profile_rows: list[dict[str, Any]] = []
        ordered_nodes = self.order()
        visual_only_leaf_types = {"SevenSegmentOCRInspect"}
        outgoing_count: dict[str, int] = defaultdict(int)
        if production:
            node_ids = {node.id for node in ordered_nodes}
            for node in ordered_nodes:
                for src in node.inputs:
                    if src in node_ids:
                        outgoing_count[src] += 1
        for node in ordered_nodes:
            if active_node_ids is not None and node.id not in active_node_ids:
                continue
            node_t0 = time.perf_counter()
            input_packets = [packets[src] for src in node.inputs if src in packets]
            input_ms = (time.perf_counter() - node_t0) * 1000.0
            primary_t0 = time.perf_counter()
            if input_packets:
                primary = input_packets[0] if fast else self.copy_packet(input_packets[0])
            else:
                primary_image = image if fast else image.copy()
                primary = self.make_initial_packet(primary_image, dict(stages))
            primary_ms = (time.perf_counter() - primary_t0) * 1000.0
            signature_ms = 0.0
            cache_ms = 0.0
            node_sig = ""
            cache_hit = False
            if production and node.type in visual_only_leaf_types and outgoing_count.get(node.id, 0) == 0:
                packets[node.id] = primary
                if collect_profile:
                    profile_rows.append({
                        "id": node.id,
                        "node": node.type,
                        "title": node.title,
                        "enabled": bool(node.enabled),
                        "cache_hit": False,
                        "skipped": True,
                        "skip_reason": "production_visual_only_leaf",
                        "input_ms": input_ms,
                        "primary_ms": primary_ms,
                        "signature_ms": 0.0,
                        "cache_ms": 0.0,
                        "node_ms": 0.0,
                        "post_ms": 0.0,
                        "total_ms": (time.perf_counter() - node_t0) * 1000.0,
                    })
                continue
            skip_node, skip_reason = self.should_skip_node(node, input_packets, mode)
            if skip_node:
                skipped = self.make_skipped_packet(primary, node, skip_reason)
                packets[node.id] = skipped
                if node_sig:
                    signatures[node.id] = node_sig
                if collect_profile:
                    profile_rows.append({
                        "id": node.id,
                        "node": node.type,
                        "title": node.title,
                        "enabled": bool(node.enabled),
                        "cache_hit": False,
                        "skipped": True,
                        "skip_reason": skip_reason,
                        "input_ms": input_ms,
                        "primary_ms": primary_ms,
                        "signature_ms": signature_ms,
                        "cache_ms": cache_ms,
                        "node_ms": 0.0,
                        "post_ms": 0.0,
                        "total_ms": (time.perf_counter() - node_t0) * 1000.0,
                    })
                continue
            if not fast:
                sig_t0 = time.perf_counter()
                input_sigs = [signatures[src] for src in node.inputs if src in signatures]
                node_sig = json.dumps(
                    {
                        "type": node.type,
                        "enabled": node.enabled,
                        "params": node.params,
                        "inputs": input_sigs,
                        "image_shape": list(image.shape),
                    },
                    sort_keys=True,
                    default=str,
                )
                signature_ms = (time.perf_counter() - sig_t0) * 1000.0
                cache_key = (label, node.id, node_sig)
                cache_t0 = time.perf_counter()
                if cache_key in self.cache:
                    cached = self.copy_packet(self.cache[cache_key])
                    stages.update(cached.stages)
                    packets[node.id] = cached
                    signatures[node.id] = node_sig
                    cache_hit = True
                    cache_ms = (time.perf_counter() - cache_t0) * 1000.0
                    if collect_profile:
                        profile_rows.append({
                            "id": node.id,
                            "node": node.type,
                            "title": node.title,
                            "enabled": bool(node.enabled),
                            "cache_hit": True,
                            "input_ms": input_ms,
                            "primary_ms": primary_ms,
                            "signature_ms": signature_ms,
                            "cache_ms": cache_ms,
                            "node_ms": 0.0,
                            "post_ms": 0.0,
                            "total_ms": (time.perf_counter() - node_t0) * 1000.0,
                        })
                    continue
                cache_ms = (time.perf_counter() - cache_t0) * 1000.0
            if not node.enabled:
                packets[node.id] = primary
                if node_sig:
                    signatures[node.id] = node_sig
                if collect_profile:
                    profile_rows.append({
                        "id": node.id,
                        "node": node.type,
                        "title": node.title,
                        "enabled": False,
                        "cache_hit": False,
                        "input_ms": input_ms,
                        "primary_ms": primary_ms,
                        "signature_ms": signature_ms,
                        "cache_ms": cache_ms,
                        "node_ms": 0.0,
                        "post_ms": 0.0,
                        "total_ms": (time.perf_counter() - node_t0) * 1000.0,
                    })
                continue
            run_t0 = time.perf_counter()
            out = self._run_node(node, primary, input_packets, image)
            node_ms = (time.perf_counter() - run_t0) * 1000.0
            post_t0 = time.perf_counter()
            self.annotate_packet_quality(out)
            if production:
                out.stages = {}
            elif fast:
                stages.update(out.stages)
                if len(out.stages) > 1:
                    preferred = self.preferred_stage_for_node(node.type)
                    keep = {}
                    if preferred in out.stages:
                        keep[preferred] = out.stages[preferred]
                    out.stages = keep
            else:
                out.stages = {**primary.stages, **out.stages}
                stages.update(out.stages)
            packets[node.id] = out
            if node_sig:
                signatures[node.id] = node_sig
                self.cache[(label, node.id, node_sig)] = self.copy_packet(out)
            post_ms = (time.perf_counter() - post_t0) * 1000.0
            if collect_profile:
                profile_rows.append({
                    "id": node.id,
                    "node": node.type,
                    "title": node.title,
                    "enabled": bool(node.enabled),
                    "cache_hit": cache_hit,
                    "input_ms": input_ms,
                    "primary_ms": primary_ms,
                    "signature_ms": signature_ms,
                    "cache_ms": cache_ms,
                    "node_ms": node_ms,
                    "post_ms": post_ms,
                    "total_ms": (time.perf_counter() - node_t0) * 1000.0,
                })
        last_node_id = ""
        if preferred_result_node_id and preferred_result_node_id in packets:
            last_node_id = preferred_result_node_id
        elif active_node_ids is not None:
            for node in reversed(ordered_nodes):
                if node.id in packets:
                    last_node_id = node.id
                    break
        elif ordered_nodes and ordered_nodes[-1].id in packets:
            last_node_id = ordered_nodes[-1].id
        last = packets[last_node_id] if last_node_id else self.make_initial_packet(image.copy(), stages)
        result = {"label": label, "packet": last, "stages": {**stages, **last.stages}, "node_packets": packets if keep_node_packets else {}}
        if collect_profile:
            result["profile"] = {
                "execution_mode": mode if fast else "lab",
                "rows": profile_rows,
                "total_ms": float(sum(float(row.get("total_ms", 0.0)) for row in profile_rows)),
            }
        return result

    def run_batch(self, frames: list[tuple[str, Path, Any]], *, execution_mode: str = "lab", collect_profile: bool = False) -> list[dict[str, Any]]:
        return [self.run_one(label, img, execution_mode=execution_mode, collect_profile=collect_profile) | {"path": str(path)} for label, path, img in frames]
