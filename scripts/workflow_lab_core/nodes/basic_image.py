from __future__ import annotations

import time
from typing import Any

import cv2
import numpy as np

from ..models import NodeSpec
from ..packets import Packet
from .dispatcher import WorkflowNodeContext, WorkflowNodeDispatcher


BASIC_IMAGE_NODE_TYPES = {
    "InputImage",
    "ResizeToCanonical",
    "AutoCardROI",
    "SpatialROI",
    "AutoBrightnessContrast",
    "BrightnessContrast",
    "Grayscale",
    "ChannelExtract",
    "ScaleImage",
    "CLAHE",
    "IlluminationFlatten",
    "EdgePreservingDenoise",
    "PercentileThreshold",
    "ColorDistanceMask",
    "PanelPolarityDetect",
    "SauvolaThreshold",
    "DirectionalMorphology",
    "MorphologicalReconstruction",
    "StrokeExtract",
    "DigitStripNormalize",
    "ProjectionSlotRefine",
    "SevenSegmentStrokeEnhance",
    "SegmentLikelihoodMap",
    "TimeStripQualityScore",
    "Blur",
    "Sharpen",
}


def register_basic_image_nodes(dispatcher: WorkflowNodeDispatcher, context: WorkflowNodeContext) -> None:
    handlers = {
        "InputImage": run_input_image,
        "ResizeToCanonical": run_resize_to_canonical,
        "AutoCardROI": run_auto_card_roi,
        "SpatialROI": run_spatial_roi,
        "AutoBrightnessContrast": run_auto_brightness_contrast,
        "BrightnessContrast": run_brightness_contrast,
        "Grayscale": run_grayscale,
        "ChannelExtract": run_channel_extract,
        "ScaleImage": run_scale_image,
        "CLAHE": run_clahe,
        "IlluminationFlatten": run_illumination_flatten,
        "EdgePreservingDenoise": run_edge_preserving_denoise,
        "PercentileThreshold": run_percentile_threshold,
        "ColorDistanceMask": run_color_distance_mask,
        "PanelPolarityDetect": run_panel_polarity_detect,
        "SauvolaThreshold": run_sauvola_threshold,
        "DirectionalMorphology": run_directional_morphology,
        "MorphologicalReconstruction": run_morphological_reconstruction,
        "StrokeExtract": run_stroke_extract,
        "DigitStripNormalize": run_digit_strip_normalize,
        "ProjectionSlotRefine": run_projection_slot_refine,
        "SevenSegmentStrokeEnhance": run_seven_segment_stroke_enhance,
        "SegmentLikelihoodMap": run_segment_likelihood_map,
        "TimeStripQualityScore": run_time_strip_quality_score,
        "Blur": run_blur,
        "Sharpen": run_sharpen,
    }
    for node_type, handler in handlers.items():
        dispatcher.register(node_type, lambda node, pkt, inputs, original, h=handler: h(context, node, pkt, inputs, original))


def _node_image(pkt: Packet, original: Any) -> Any:
    return pkt.image if pkt.image is not None else original


def _basic_bool_param(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "on"}


def _gray_image(image: Any) -> Any:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def _clean_binary_mask(mask: Any, open_size: tuple[int, int] = (2, 2), dilate_size: tuple[int, int] | None = None) -> Any:
    out = (mask > 0).astype(np.uint8) * 255
    if open_size[0] > 1 or open_size[1] > 1:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, open_size), iterations=1)
    if dilate_size is not None and (dilate_size[0] > 1 or dilate_size[1] > 1):
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_RECT, dilate_size), iterations=1)
    return out


def _interpolation_flag(name: str) -> int:
    return {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "area": cv2.INTER_AREA,
        "cubic": cv2.INTER_CUBIC,
        "lanczos": cv2.INTER_LANCZOS4,
    }.get(str(name).strip().lower(), cv2.INTER_CUBIC)


def _odd_value(value: Any, minimum: int = 3) -> int:
    out = max(minimum, int(value))
    return out if out % 2 else out + 1


def _clip_u8(image: Any, clip_min: int = 0, clip_max: int = 255) -> Any:
    lo = max(0, min(255, int(clip_min)))
    hi = max(lo, min(255, int(clip_max)))
    return np.clip(image, lo, hi).astype(np.uint8)


def _basic_normalize_u8(image: Any) -> Any:
    arr = np.asarray(image, dtype=np.float32)
    if arr.size == 0:
        return np.zeros_like(arr, dtype=np.uint8)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)


def _score_to_u8(score: Any) -> Any:
    return np.clip(np.asarray(score, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)


def _node_timing_ms(started_at: float) -> float:
    return float((time.perf_counter() - started_at) * 1000.0)


def _put_timing(out: Packet, key: str, started_at: float) -> None:
    meta = out.meta.get(key) if isinstance(out.meta.get(key), dict) else {}
    out.meta[key] = {**dict(meta or {}), "timing_ms": _node_timing_ms(started_at)}


def _basic_packet_binary_source(pkt: Packet, image: Any) -> Any:
    if pkt.mask is not None:
        return (pkt.mask > 0).astype(np.uint8) * 255
    gray = _gray_image(image)
    _t, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def _safe_box_xyxy(raw: Any, shape: tuple[int, int]) -> list[int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    h, w = shape[:2]
    vals = [float(v) for v in raw]
    x1, y1, x2, y2 = vals
    if x2 <= x1 or y2 <= y1:
        x2 = x1 + max(1.0, vals[2])
        y2 = y1 + max(1.0, vals[3])
    ix1 = max(0, min(w - 1, int(round(x1))))
    iy1 = max(0, min(h - 1, int(round(y1))))
    ix2 = max(ix1 + 1, min(w, int(round(x2))))
    iy2 = max(iy1 + 1, min(h, int(round(y2))))
    return [ix1, iy1, ix2, iy2]


def _param_or_meta_box(params: dict[str, Any], pkt: Packet, image: Any) -> list[int]:
    h, w = image.shape[:2]
    raw_box = params.get("box_xyxy") or params.get("strip_box_xyxy")
    box = _safe_box_xyxy(raw_box, (h, w))
    if box is not None:
        return box
    if all(k in params for k in ("x", "y", "w", "h")):
        box = _safe_box_xyxy([params.get("x"), params.get("y"), float(params.get("x", 0)) + float(params.get("w", w)), float(params.get("y", 0)) + float(params.get("h", h))], (h, w))
        if box is not None:
            return box
    for key in ("digit_strip_normalize", "projection_slot_refine", "panel_polarity", "strip"):
        meta = pkt.meta.get(key) if isinstance(pkt.meta.get(key), dict) else {}
        box = _safe_box_xyxy(meta.get("box_xyxy") or meta.get("source_box_xyxy"), (h, w))
        if box is not None:
            return box
    return [0, 0, w, h]


def _bgr_from_hex(text: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    value = str(text or "").strip().lstrip("#")
    if len(value) != 6:
        return fallback
    try:
        r = int(value[0:2], 16)
        g = int(value[2:4], 16)
        b = int(value[4:6], 16)
        return b, g, r
    except ValueError:
        return fallback


TARGET_BGR: dict[str, tuple[int, int, int]] = {
    "yellow_panel": (45, 210, 235),
    "amber_total_digits": (30, 165, 255),
    "white_digits": (235, 235, 235),
    "grey_lap_digits": (90, 110, 125),
    "black_panel": (22, 22, 22),
}


SEGMENT_DIGITS: dict[str, set[str]] = {
    "0": {"a", "b", "c", "d", "e", "f"},
    "1": {"b", "c"},
    "2": {"a", "b", "g", "e", "d"},
    "3": {"a", "b", "c", "d", "g"},
    "4": {"f", "g", "b", "c"},
    "5": {"a", "f", "g", "c", "d"},
    "6": {"a", "f", "g", "c", "d", "e"},
    "7": {"a", "b", "c"},
    "8": {"a", "b", "c", "d", "e", "f", "g"},
    "9": {"a", "b", "c", "d", "f", "g"},
}


def run_input_image(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    out = pkt.copy()
    out.image = original.copy()
    out.stages["Raw"] = out.image
    return out


def run_resize_to_canonical(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    width = max(1, int(p.get("width", 1280)))
    height = max(1, int(p.get("height", 720)))
    mode = str(p.get("mode", "letterbox")).lower()
    if mode == "stretch":
        resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        meta = {"mode": "stretch", "scale_x": width / max(1, image.shape[1]), "scale_y": height / max(1, image.shape[0]), "pad_x": 0, "pad_y": 0}
    else:
        ih, iw = image.shape[:2]
        scale = min(float(width) / max(1, iw), float(height) / max(1, ih))
        nw, nh = int(round(iw * scale)), int(round(ih * scale))
        resized_img = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
        resized = np.zeros((height, width, 3), dtype=np.uint8)
        x0 = (width - nw) // 2
        y0 = (height - nh) // 2
        resized[y0 : y0 + nh, x0 : x0 + nw] = context.as_bgr(resized_img)
        meta = {"mode": "letterbox", "scale": scale, "pad_x": x0, "pad_y": y0, "content_width": nw, "content_height": nh}
    out.image = resized
    out.meta["resize_to_canonical"] = meta
    out.stages["Canonical Input"] = resized
    return out


def _auto_card_roi_yellow_component_box(roi: np.ndarray, min_area_frac: float) -> tuple[list[int] | None, dict[str, Any]]:
    if roi.size == 0:
        return None, {"status": "empty_roi"}
    bgr = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR) if roi.ndim == 2 else roi
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Broad MK8DX player-card yellow range. This is intentionally permissive:
    # it is only used to detect whether the selected ROI cut into the card.
    mask = cv2.inRange(hsv, (12, 28, 70), (45, 255, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, 8)
    roi_area = max(1, int(mask.shape[0] * mask.shape[1]))
    min_area = max(16, int(float(min_area_frac) * roi_area))
    best: tuple[int, int, int, int, int] | None = None
    for idx in range(1, count):
        x, y, w, h, area = [int(v) for v in stats[idx]]
        if area < min_area:
            continue
        aspect = float(w) / max(1.0, float(h))
        if aspect < 1.2:
            continue
        if best is None or area > best[4]:
            best = (x, y, w, h, area)
    if best is None:
        return None, {
            "status": "no_component",
            "component_count": int(max(0, count - 1)),
            "min_area": int(min_area),
            "mask_coverage": float(np.count_nonzero(mask)) / float(roi_area),
        }
    x, y, w, h, area = best
    return [x, y, x + w, y + h], {
        "status": "component_found",
        "component_box_local_xyxy": [int(x), int(y), int(x + w), int(y + h)],
        "component_area": int(area),
        "component_count": int(max(0, count - 1)),
        "min_area": int(min_area),
        "mask_coverage": float(np.count_nonzero(mask)) / float(roi_area),
    }


def _auto_card_roi_edge_contact_expand(
    image_shape: tuple[int, int],
    box_xyxy: list[int],
    component_local_xyxy: list[int] | None,
    params: dict[str, Any],
) -> tuple[list[int], dict[str, Any]]:
    h, w = image_shape
    x1, y1, x2, y2 = [int(v) for v in box_xyxy]
    if not bool(params.get("edge_contact_guard_enabled", False)):
        return [x1, y1, x2, y2], {"enabled": False, "expanded": False}
    if component_local_xyxy is None:
        return [x1, y1, x2, y2], {"enabled": True, "expanded": False, "reason": "missing_yellow_component"}
    margin = max(0, int(params.get("edge_contact_margin_px", 12)))
    base_expand = max(0, int(params.get("edge_contact_expand_px", 36)))
    expand_frac = max(0.0, float(params.get("edge_contact_expand_frac", 0.06)))
    roi_w = max(1, x2 - x1)
    roi_h = max(1, y2 - y1)
    expand_x = max(base_expand, int(round(roi_w * expand_frac)))
    expand_y = max(base_expand, int(round(roi_h * expand_frac)))
    cx1, cy1, cx2, cy2 = [int(v) for v in component_local_xyxy]
    touches = {
        "left": cx1 <= margin,
        "top": cy1 <= margin,
        "right": cx2 >= roi_w - margin,
        "bottom": cy2 >= roi_h - margin,
    }
    nx1 = max(0, x1 - expand_x) if touches["left"] else x1
    ny1 = max(0, y1 - expand_y) if touches["top"] else y1
    nx2 = min(w, x2 + expand_x) if touches["right"] else x2
    ny2 = min(h, y2 + expand_y) if touches["bottom"] else y2
    expanded = [int(nx1), int(ny1), int(nx2), int(ny2)]
    return expanded, {
        "enabled": True,
        "expanded": expanded != [x1, y1, x2, y2],
        "margin_px": int(margin),
        "expand_x_px": int(expand_x),
        "expand_y_px": int(expand_y),
        "touches": touches,
        "original_box_xyxy": [int(x1), int(y1), int(x2), int(y2)],
        "expanded_box_xyxy": expanded,
    }


def _auto_card_roi_lap_profile_evidence(selected: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    def as_int(value: Any) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return 0

    def lap_index_centers() -> list[float]:
        rfdetr_result = result.get("rfdetr") if isinstance(result.get("rfdetr"), dict) else {}
        detections = rfdetr_result.get("detections") if isinstance(rfdetr_result.get("detections"), list) else []
        centers: list[float] = []
        for det in detections:
            if not isinstance(det, dict):
                continue
            label = str(det.get("label") or "").lower()
            info = det.get("label_info") if isinstance(det.get("label_info"), dict) else {}
            kind = str(info.get("kind") or "").lower()
            if "lap_index" not in label and kind != "lap_index":
                continue
            box = det.get("box")
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            try:
                y1 = float(box[1])
                y2 = float(box[3])
            except (TypeError, ValueError):
                continue
            centers.append((y1 + y2) * 0.5)
        return sorted(centers)

    def total_lap_layout_hint(count: int) -> dict[str, Any]:
        centers = lap_index_centers()
        if len(centers) < 5 or len(centers) > 8:
            return {"layout": "", "centers": centers}
        gaps = [centers[i + 1] - centers[i] for i in range(len(centers) - 1)]
        if not gaps:
            return {"layout": "", "centers": centers}
        sorted_gaps = sorted(gaps)
        median_gap = float(sorted_gaps[len(sorted_gaps) // 2])
        local_gap = float(sorted_gaps[max(0, min(len(sorted_gaps) - 1, (len(sorted_gaps) - 1) // 2))])
        max_gap = float(max(gaps))
        split_idx = int(gaps.index(max_gap)) + 1
        first = centers[:split_idx]
        second = centers[split_idx:]
        two_three_lap_groups = (
            count <= 8
            and local_gap > 0
            and max_gap >= local_gap * 2.0
            and 2 <= len(first) <= 4
            and 2 <= len(second) <= 4
        )
        return {
            "layout": "two_three_lap_groups" if two_three_lap_groups else "single_lap_stack",
            "centers": centers,
            "gaps": gaps,
            "max_gap": max_gap,
            "median_gap": median_gap,
            "local_gap": local_gap,
            "split_sizes": [len(first), len(second)],
        }

    selected_count = as_int(selected.get("lap_index_count"))
    rfdetr_result = result.get("rfdetr") if isinstance(result.get("rfdetr"), dict) else {}
    rfdetr_count = as_int(rfdetr_result.get("lap_index_count"))
    player_count = as_int(selected.get("player_lap_index_count") or rfdetr_result.get("player_lap_index_count"))
    ghost_count = as_int(selected.get("ghost_lap_index_count") or rfdetr_result.get("ghost_lap_index_count"))
    owner_support = max(player_count, ghost_count)
    if selected_count > 0:
        support = selected_count
        support_source = "selected_roi_lap_group"
    elif owner_support > 0:
        support = owner_support
        support_source = "owner_lap_group"
    else:
        support = rfdetr_count
        support_source = "total_lap_indexes_fallback"
    layout_hint = total_lap_layout_hint(support) if support_source == "total_lap_indexes_fallback" else {"layout": ""}
    if support_source == "total_lap_indexes_fallback" and layout_hint.get("layout") == "two_three_lap_groups":
        race_key = "race3"
        reason = "total_lap_indexes_two_three_lap_groups"
    elif support >= 5:
        race_key = "race7"
        reason = "lap_index_support_5plus"
    elif support >= 2:
        race_key = "race3"
        reason = "lap_index_support_2_to_4"
    else:
        race_key = "race7"
        reason = "insufficient_lap_index_support_fallback_race7"
    return {
        "inferred_race_key": race_key,
        "reason": reason,
        "lap_index_count": int(support),
        "selected_lap_index_count": int(selected_count),
        "rfdetr_lap_index_count": int(rfdetr_count),
        "player_lap_index_count": int(player_count),
        "ghost_lap_index_count": int(ghost_count),
        "selection_available": bool(support > 0),
        "source": "auto_card_roi",
        "support_source": support_source,
        "lap_index_layout_hint": layout_hint,
    }


def run_auto_card_roi(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    h, w = image.shape[:2]
    result = context.auto_card_roi_select(image, p)
    selected = dict(result.get("selected") or {})
    if selected.get("reason") in {"fallback_manual", "no_supported_yellow_roi"} and not bool(p.get("allow_manual_fallback", False)):
        overlay = context.as_bgr(image)
        cv2.putText(
            overlay,
            "Auto ROI FAIL: no physical/yellow/lap-index ROI",
            (18, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.78,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        out.image = image.copy()
        out.roi_box = None
        out.meta["auto_card_roi"] = {
            "selected": selected,
            "candidate_count": len(result.get("candidates") or []),
            "source": str(result.get("source") or selected.get("reason", "")),
            "rfdetr": result.get("rfdetr") or {},
            "fallback_used": False,
            "manual_fallback_disabled": True,
        }
        out.meta["step01_lap_profile_evidence"] = _auto_card_roi_lap_profile_evidence(selected, result)
        out.meta["skipped_by_condition"] = True
        out.meta["skip_reason"] = "auto_card_roi_no_supported_roi"
        out.meta["endscreen_gate"] = {
            "status": "fail",
            "reason": "auto_card_roi_no_supported_roi",
            "message": "AutoCardROI did not find a supported physical ROI; manual fallback is disabled",
        }
        out.stages["Auto Card ROI"] = overlay
        out.stages["ROI"] = overlay
        return out
    box = [int(v) for v in selected.get("box", [0, 0, w, h])]
    x1 = max(0, min(w - 1, box[0]))
    y1 = max(0, min(h - 1, box[1]))
    x2 = max(x1 + 1, min(w, x1 + max(1, box[2])))
    y2 = max(y1 + 1, min(h, y1 + max(1, box[3])))
    initial_box = [x1, y1, x2, y2]
    try:
        selected_lap_count = int(selected.get("lap_index_count", 0) or 0)
    except (TypeError, ValueError):
        selected_lap_count = 0
    max_guard_laps = int(p.get("edge_contact_guard_max_lap_count", 0) or 0)
    if max_guard_laps > 0 and selected_lap_count > max_guard_laps:
        component_box = None
        component_meta = {"status": "skipped_by_lap_count", "selected_lap_index_count": int(selected_lap_count), "max_lap_count": int(max_guard_laps)}
        expanded_box = initial_box
        edge_guard_meta = {
            "enabled": bool(p.get("edge_contact_guard_enabled", False)),
            "expanded": False,
            "reason": "selected_lap_count_above_guard_limit",
            "selected_lap_index_count": int(selected_lap_count),
            "max_lap_count": int(max_guard_laps),
        }
    else:
        component_box, component_meta = _auto_card_roi_yellow_component_box(
            image[y1:y2, x1:x2],
            float(p.get("edge_contact_min_area_frac", 0.02)),
        )
        expanded_box, edge_guard_meta = _auto_card_roi_edge_contact_expand(
            (h, w),
            initial_box,
            component_box,
            p,
        )
    if expanded_box != initial_box:
        x1, y1, x2, y2 = expanded_box
        selected = dict(selected)
        selected["edge_contact_guard_expanded"] = True
        selected["edge_contact_guard_original_box_xyxy"] = initial_box
        selected["edge_contact_guard_expanded_box_xyxy"] = expanded_box
        selected["box"] = [x1, y1, x2 - x1, y2 - y1]
        selected["box_xyxy"] = [x1, y1, x2, y2]
    overlay = context.as_bgr(image)
    if edge_guard_meta.get("expanded"):
        ox1, oy1, ox2, oy2 = [int(v) for v in initial_box]
        cv2.rectangle(overlay, (ox1, oy1), (ox2, oy2), (0, 120, 255), 2)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (80, 255, 160), 3)
    cv2.putText(
        overlay,
        f"Auto ROI {selected.get('reason', '')} score={float(selected.get('score', 0.0)):.2f}",
        (x1 + 8, max(24, y1 + 28)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (80, 255, 160),
        2,
        cv2.LINE_AA,
    )
    for cand in list(result.get("candidates") or [])[1:]:
        cbox = cand.get("box") or []
        if len(cbox) == 4:
            cx1, cy1, cw, ch = [int(v) for v in cbox]
            cv2.rectangle(overlay, (cx1, cy1), (cx1 + cw, cy1 + ch), (0, 220, 255), 1)
    out.image = image[y1:y2, x1:x2].copy()
    out.roi_box = [x1, y1, x2, y2]
    if edge_guard_meta.get("expanded"):
        cv2.putText(
            overlay,
            "edge-contact guard expanded ROI",
            (x1 + 8, min(h - 12, max(52, y1 + 56))),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
    out.meta["auto_card_roi"] = {
        "selected": selected,
        "candidate_count": len(result.get("candidates") or []),
        "source": str(result.get("source") or selected.get("reason", "")),
        "rfdetr": result.get("rfdetr") or {},
        "fallback_used": selected.get("reason") == "fallback_manual",
        "edge_contact_guard": {**edge_guard_meta, "yellow_component": component_meta},
    }
    out.meta["step01_lap_profile_evidence"] = _auto_card_roi_lap_profile_evidence(selected, result)
    rfdetr_result = result.get("rfdetr") if isinstance(result.get("rfdetr"), dict) else {}
    roi_detections = list((rfdetr_result or {}).get("detections") or [])
    if roi_detections:
        out.meta["rfdetr_pre_roi"] = context.rfdetr_metadata(
            roi_detections,
            str((rfdetr_result or {}).get("status", "unknown")),
            image,
            float(p.get("rfdetr_threshold", 0.2)),
            str(p.get("checkpoint_dir", "")),
            str(p.get("dataset_root", "")),
            coordinate_space="pre_roi_full_frame",
        )
    out.stages["Auto Card ROI"] = overlay
    out.stages["ROI"] = overlay
    out.stages["Adjusted ROI"] = out.image
    return out


def run_spatial_roi(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    h, w = image.shape[:2]
    x1 = max(0, min(w - 1, int(p.get("x", 0))))
    y1 = max(0, min(h - 1, int(p.get("y", 0))))
    x2 = max(x1 + 1, min(w, x1 + int(p.get("w", w))))
    y2 = max(y1 + 1, min(h, y1 + int(p.get("h", h))))
    overlay = image.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 190, 50), 3)
    out.image = image[y1:y2, x1:x2].copy()
    out.roi_box = [x1, y1, x2, y2]
    out.stages["ROI"] = overlay
    out.stages["Adjusted ROI"] = out.image
    return out


def _auto_bc_measurement_roi_xyxy(image: Any, params: dict[str, Any], pkt: Packet) -> tuple[list[int] | None, dict[str, Any]]:
    mode = str(params.get("measurement_roi", "full_roi"))
    if mode == "full_roi":
        return None, {"mode": mode, "applied": False, "reason": "full_roi"}
    if mode != "lap_index_projected_small":
        return None, {"mode": mode, "applied": False, "reason": "unknown_mode"}
    auto = pkt.meta.get("auto_card_roi") if isinstance(pkt.meta.get("auto_card_roi"), dict) else {}
    selected = auto.get("selected") if isinstance(auto.get("selected"), dict) else {}
    source_box = selected.get("source_box_xyxy")
    if not isinstance(source_box, list) or len(source_box) != 4 or pkt.roi_box is None:
        return None, {"mode": mode, "applied": False, "reason": "missing_lap_index_metadata"}
    lap_w = float(selected.get("lap_index_width") or max(1.0, (float(source_box[2]) - float(source_box[0])) / 1.3))
    lap_h = float(selected.get("lap_index_height") or max(1.0, (float(source_box[3]) - float(source_box[1])) / 7.0))
    full_box = [
        float(source_box[0]) - lap_w * float(params.get("measure_left_lap_widths", 12.0)),
        float(source_box[1]) - lap_h * float(params.get("measure_top_lap_heights", 1.4)),
        float(source_box[2]) + lap_w * float(params.get("measure_right_lap_widths", 3.0)),
        float(source_box[3]) + lap_h * float(params.get("measure_bottom_lap_heights", 0.45)),
    ]
    rx1, ry1, _rx2, _ry2 = [float(v) for v in pkt.roi_box]
    local = [
        int(round(full_box[0] - rx1)),
        int(round(full_box[1] - ry1)),
        int(round(full_box[2] - rx1)),
        int(round(full_box[3] - ry1)),
    ]
    h, w = image.shape[:2]
    x1 = max(0, min(w - 2, local[0]))
    y1 = max(0, min(h - 2, local[1]))
    x2 = max(x1 + 1, min(w, local[2]))
    y2 = max(y1 + 1, min(h, local[3]))
    if x2 <= x1 + 2 or y2 <= y1 + 2:
        return None, {"mode": mode, "applied": False, "reason": "invalid_box", "box_xyxy": [x1, y1, x2, y2]}
    return [x1, y1, x2, y2], {
        "mode": mode,
        "applied": True,
        "reason": "lap_index_projected_small",
        "box_xyxy": [x1, y1, x2, y2],
        "full_frame_box_xyxy": [int(round(v)) for v in full_box],
        "source_box_xyxy": [int(round(float(v))) for v in source_box],
        "lap_index_width": float(lap_w),
        "lap_index_height": float(lap_h),
    }


def run_auto_brightness_contrast(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    effective_params = dict(p)
    measurement_box, measurement_meta = _auto_bc_measurement_roi_xyxy(image, effective_params, pkt)
    if measurement_box is not None:
        effective_params["_measurement_roi_xyxy"] = measurement_box
    choice = context.auto_brightness_contrast_choice(image, effective_params)
    brightness = int(choice.get("brightness", p.get("fallback_brightness", -54)))
    contrast = int(choice.get("contrast", p.get("fallback_contrast", 44)))
    out.image = context.adjust_brightness_contrast(image, brightness, contrast)
    choice_measurement = choice.get("measurement_roi") if isinstance(choice.get("measurement_roi"), dict) else None
    top_candidate = next((row for row in list(choice.get("candidates") or []) if isinstance(row, dict) and isinstance(row.get("measurement_roi"), dict)), None)
    if choice_measurement is None and top_candidate is not None:
        choice_measurement = top_candidate.get("measurement_roi")
    measurement_meta = {**measurement_meta, **dict(choice_measurement or {})}
    out.meta["auto_brightness_contrast"] = {
        "brightness": brightness,
        "contrast": contrast,
        "score": float(choice.get("score", 0.0)),
        "reason": str(choice.get("reason", "")),
        "scoring_scope": choice.get("scoring_scope"),
        "candidate_count": int(choice.get("candidate_count", len(choice.get("candidates") or []))),
        "timings_ms": choice.get("timings_ms"),
        "counters": choice.get("counters"),
        "estimated_brightness": choice.get("estimated_brightness"),
        "estimated_contrast": choice.get("estimated_contrast"),
        "estimated_alpha": choice.get("estimated_alpha"),
        "estimated_beta": choice.get("estimated_beta"),
        "predicted_yellow_error": choice.get("predicted_yellow_error"),
        "max_adaptive_predicted_yellow_error": choice.get("max_adaptive_predicted_yellow_error"),
        "adaptive_guard_applied": choice.get("adaptive_guard_applied"),
        "yellow_error_before": choice.get("yellow_error_before"),
        "yellow_error_after": choice.get("yellow_error_after", choice.get("yellow_error")),
        "raw_median_bgr": choice.get("raw_median_bgr"),
        "raw_median_luma": choice.get("raw_median_luma"),
        "raw_yellow_coverage": choice.get("raw_yellow_coverage"),
        "measurement_roi": measurement_meta,
        "top_candidates": list(choice.get("candidates") or [])[:5],
    }
    preview_image = out.image
    if measurement_box is not None and _basic_bool_param(p.get("build_measurement_overlay", True), True):
        overlay = context.as_bgr(out.image).copy()
        x1, y1, x2, y2 = measurement_box
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 220, 255), 2)
        cv2.putText(overlay, "ABC measurement ROI", (x1 + 6, max(22, y1 + 22)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 255), 2, cv2.LINE_AA)
        out.stages["ABC Measurement ROI"] = overlay
        preview_image = overlay
    out.stages["Auto Brightness/Contrast"] = preview_image
    out.stages["Adjusted ROI"] = out.image
    return out


def run_brightness_contrast(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    image = _node_image(pkt, original)
    out = pkt.copy()
    out.image = context.adjust_brightness_contrast(image, int(node.params.get("brightness", 0)), int(node.params.get("contrast", 0)))
    out.stages["Adjusted ROI"] = out.image
    return out


def run_grayscale(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    image = _node_image(pkt, original)
    out = pkt.copy()
    out.image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image.copy()
    out.stages["Grayscale"] = out.image
    return out


def run_channel_extract(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    bgr = context.as_bgr(image)
    space = str(p.get("space", "Lab"))
    channel = str(p.get("channel", "b"))
    if space == "HSV":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        names = ["H", "S", "V"]
    elif space == "Lab":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        names = ["L", "a", "b"]
    elif space == "YCrCb":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        names = ["Y", "Cr", "Cb"]
    elif space == "RGB":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        names = ["R", "G", "B"]
    elif space == "Gray":
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        out.image = gray
        out.stages["Channel Extract"] = gray
        out.meta["channel_extract"] = {"space": "Gray", "channel": "Gray"}
        return out
    else:
        converted = bgr
        names = ["B", "G", "R"]
    idx = names.index(channel) if channel in names else len(names) - 1
    extracted = converted[:, :, idx].copy()
    out.image = extracted
    out.meta["channel_extract"] = {"space": space, "channel": names[idx]}
    out.stages["Channel Extract"] = extracted
    return out


def run_scale_image(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    scale = max(0.05, float(p.get("scale", 3.0)))
    scale_x = max(0.05, float(p.get("scale_x", scale)))
    scale_y = max(0.05, float(p.get("scale_y", scale)))
    out.image = cv2.resize(image, None, fx=scale_x, fy=scale_y, interpolation=_interpolation_flag(str(p.get("interpolation", "cubic"))))
    out.meta["scale_image"] = {"scale_x": scale_x, "scale_y": scale_y, "interpolation": str(p.get("interpolation", "cubic"))}
    out.stages["Scaled Image"] = out.image
    _put_timing(out, "scale_image", started)
    return out


def run_clahe(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    tile = max(2, int(p.get("tile", 8)))
    out.image = cv2.createCLAHE(clipLimit=float(p.get("clip", 2.2)), tileGridSize=(tile, tile)).apply(gray)
    out.stages["CLAHE Gray"] = out.image
    return out


def _illumination_flatten_array(image: Any, params: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    method = str(params.get("method", "divide_blur"))
    preserve_color = _basic_bool_param(params.get("preserve_color", False), False)
    src = image.copy() if preserve_color else _gray_image(image)
    k = _odd_value(params.get("kernel_size", 31), 3)
    if method == "morph_open":
        bg = cv2.morphologyEx(src, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    else:
        bg = cv2.GaussianBlur(src, (k, k), 0)
    src_f = src.astype(np.float32)
    bg_f = np.maximum(bg.astype(np.float32), 1.0)
    if method == "subtract_blur":
        flat = src_f - bg_f + 128.0
    elif method == "homomorphic":
        log_src = np.log1p(src_f)
        log_bg = cv2.GaussianBlur(log_src, (k, k), 0)
        flat = np.expm1(log_src - log_bg + float(np.mean(log_bg)))
    else:
        mean_bg = np.mean(bg_f, axis=(0, 1), keepdims=True) if bg_f.ndim == 3 else float(np.mean(bg_f))
        flat = src_f / bg_f * mean_bg
    out = _clip_u8(flat, int(params.get("clip_min", 0)), int(params.get("clip_max", 255)))
    return out, _clip_u8(bg), {"method": method, "kernel_size": int(k), "preserve_color": preserve_color}


def run_illumination_flatten(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    image = _node_image(pkt, original)
    out = pkt.copy()
    flattened, background, meta = _illumination_flatten_array(image, node.params)
    out.image = flattened
    out.meta["illumination_flatten"] = {
        **meta,
        "input_shape": list(image.shape),
        "output_shape": list(flattened.shape),
        "roi_box": None if pkt.roi_box is None else list(pkt.roi_box),
    }
    out.stages["Illumination Flatten"] = flattened
    out.stages["Illumination Background"] = background
    _put_timing(out, "illumination_flatten", started)
    return out


def run_edge_preserving_denoise(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    method = str(p.get("method", "bilateral"))
    if method == "nlmeans":
        strength = max(0.0, float(p.get("strength", 8.0)))
        if image.ndim == 3:
            denoised = cv2.fastNlMeansDenoisingColored(context.as_bgr(image), None, strength, strength, 7, 21)
        else:
            denoised = cv2.fastNlMeansDenoising(image, None, strength, 7, 21)
    elif method == "median":
        k = _odd_value(p.get("diameter", 3), 1)
        denoised = cv2.medianBlur(image, k)
    else:
        denoised = cv2.bilateralFilter(image, max(1, int(p.get("diameter", 5))), float(p.get("color_sigma", 35.0)), float(p.get("space_sigma", 35.0)))
    out.image = denoised
    out.meta["edge_preserving_denoise"] = {"method": method, "strength": float(p.get("strength", 8.0)), "diameter": int(p.get("diameter", 5))}
    out.stages["Edge Preserving Denoise"] = denoised
    out.stages["Denoise Difference"] = cv2.absdiff(context.as_bgr(image), context.as_bgr(denoised)) if image.ndim == 3 or denoised.ndim == 3 else cv2.absdiff(image, denoised)
    _put_timing(out, "edge_preserving_denoise", started)
    return out


def run_percentile_threshold(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    bgr = context.as_bgr(image)
    space = str(p.get("space", "HSV"))
    channel = str(p.get("channel", "V"))
    if space == "HSV":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        names = ["H", "S", "V"]
    elif space == "Lab":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        names = ["L", "a", "b"]
    elif space == "YCrCb":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
        names = ["Y", "Cr", "Cb"]
    elif space == "RGB":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        names = ["R", "G", "B"]
    elif space == "Gray":
        converted = _gray_image(bgr)
        names = ["Gray"]
    else:
        converted = bgr
        names = ["B", "G", "R"]
    idx = names.index(channel) if channel in names else len(names) - 1
    src = converted if converted.ndim == 2 else converted[:, :, idx]
    pct = max(0.0, min(100.0, float(p.get("percentile", 85.0))))
    floor = max(0, min(255, int(p.get("floor", 120))))
    threshold = max(floor, int(np.percentile(src, pct)))
    mask = src > threshold
    if _basic_bool_param(p.get("invert", False), False):
        mask = np.logical_not(mask)
    open_w = max(1, int(p.get("open_w", 2)))
    open_h = max(1, int(p.get("open_h", 2)))
    dilate_w = max(0, int(p.get("dilate_w", 0)))
    dilate_h = max(0, int(p.get("dilate_h", 0)))
    dilate_size = (dilate_w, dilate_h) if dilate_w > 0 and dilate_h > 0 else None
    out.mask = _clean_binary_mask(mask, (open_w, open_h), dilate_size)
    out.meta["percentile_threshold"] = {
        "space": space,
        "channel": names[idx],
        "percentile": pct,
        "floor": floor,
        "threshold": int(threshold),
        "invert": _basic_bool_param(p.get("invert", False), False),
        "coverage": float(np.mean(out.mask > 0)),
    }
    out.stages["Percentile Threshold"] = out.mask
    _put_timing(out, "percentile_threshold", started)
    return out


def _target_color_in_space(target: str, p: dict[str, Any], color_space: str) -> np.ndarray:
    fallback = TARGET_BGR.get(target, TARGET_BGR["yellow_panel"])
    if target == "custom":
        bgr = (
            int(p.get("custom_b", fallback[0])),
            int(p.get("custom_g", fallback[1])),
            int(p.get("custom_r", fallback[2])),
        )
        bgr = _bgr_from_hex(str(p.get("custom_hex", "")), bgr)
    else:
        bgr = fallback
    sample = np.array([[bgr]], dtype=np.uint8)
    if color_space == "lab":
        return cv2.cvtColor(sample, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    if color_space == "hsv":
        return cv2.cvtColor(sample, cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)
    if color_space == "rgb":
        return np.array([bgr[2], bgr[1], bgr[0]], dtype=np.float32)
    return np.array(bgr, dtype=np.float32)


def run_color_distance_mask(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    bgr = context.as_bgr(image)
    color_space = str(p.get("color_space", "lab")).lower()
    if color_space == "hsv":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        max_dist = 255.0
    elif color_space == "rgb":
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32)
        max_dist = 441.7
    else:
        color_space = "lab"
        converted = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        max_dist = 441.7
    target = str(p.get("target", "yellow_panel"))
    target_vec = _target_color_in_space(target, p, color_space)
    delta = converted - target_vec.reshape(1, 1, 3)
    metric = str(p.get("distance_metric", "euclidean"))
    if metric == "weighted":
        weights = np.array([float(p.get("weight_0", 1.0)), float(p.get("weight_1", 1.0)), float(p.get("weight_2", 1.0))], dtype=np.float32)
        dist = np.sqrt(np.sum((delta * weights.reshape(1, 1, 3)) ** 2, axis=2))
        max_dist *= float(np.max(weights))
    elif metric == "mahalanobis":
        variances = np.array([float(p.get("var_0", 900.0)), float(p.get("var_1", 400.0)), float(p.get("var_2", 400.0))], dtype=np.float32)
        dist = np.sqrt(np.sum((delta**2) / np.maximum(variances.reshape(1, 1, 3), 1.0), axis=2))
        max_dist = 6.0
    else:
        dist = np.sqrt(np.sum(delta**2, axis=2))
    score = np.clip(1.0 - (dist / max(1.0, max_dist)), 0.0, 1.0).astype(np.float32)
    if _basic_bool_param(p.get("invert", False), False):
        score = 1.0 - score
    threshold = max(0.0, min(1.0, float(p.get("threshold", 0.65))))
    mask = (score >= threshold).astype(np.uint8) * 255
    if _basic_bool_param(p.get("cleanup", True), True):
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)
    out.mask = mask
    if _basic_bool_param(p.get("soft_output", False), False):
        out.image = score
    out.meta["color_distance_mask"] = {
        "color_space": color_space,
        "target": target,
        "distance_metric": metric,
        "threshold": threshold,
        "coverage": float(np.mean(mask > 0)),
        "score_mean": float(np.mean(score)),
        "score_p90": float(np.percentile(score, 90)),
        "histogram": [int(v) for v in np.histogram(score, bins=10, range=(0.0, 1.0))[0]],
    }
    out.stages["Color Distance Score"] = _score_to_u8(score)
    out.stages["Color Distance Mask"] = mask
    _put_timing(out, "color_distance_mask", started)
    return out


def run_panel_polarity_detect(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    image = _node_image(pkt, original)
    out = pkt.copy()
    bgr = context.as_bgr(image)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    h, w = gray.shape[:2]
    border = np.zeros(gray.shape, dtype=bool)
    pad = max(1, int(min(h, w) * 0.12))
    border[:pad, :] = True
    border[-pad:, :] = True
    border[:, :pad] = True
    border[:, -pad:] = True
    center = ~border
    border_luma = float(np.median(gray[border]))
    center_luma = float(np.median(gray[center])) if np.any(center) else float(np.median(gray))
    yellow_score = float(np.mean((hsv[:, :, 0] >= 12) & (hsv[:, :, 0] <= 45) & (hsv[:, :, 1] > 35) & (hsv[:, :, 2] > 80)))
    amber_score = float(np.mean((hsv[:, :, 0] >= 4) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] > 55) & (hsv[:, :, 2] > 90)))
    white_score = float(np.mean((hsv[:, :, 2] > 150) & (hsv[:, :, 1] < 95)))
    dark_score = float(np.mean(gray < 80))
    if yellow_score > 0.25 and center_luma < border_luma + 20:
        polarity = "grey_on_yellow"
        mask = (gray < max(180, int(np.percentile(gray, 45)))).astype(np.uint8) * 255
        conf = min(1.0, 0.45 + yellow_score + max(0.0, (border_luma - center_luma) / 255.0))
        mode = "dark_stroke"
    elif border_luma < 95 and amber_score > 0.08:
        polarity = "amber_on_dark"
        mask = ((hsv[:, :, 1] > 50) & (hsv[:, :, 2] > 90)).astype(np.uint8) * 255
        conf = min(1.0, 0.45 + amber_score + dark_score)
        mode = "bright_color_stroke"
    elif border_luma < 120 and white_score > 0.04:
        polarity = "light_on_dark"
        mask = (gray > max(115, int(np.percentile(gray, 75)))).astype(np.uint8) * 255
        conf = min(1.0, 0.45 + white_score + dark_score)
        mode = "bright_stroke"
    elif border_luma > 140 and center_luma < border_luma - 20:
        polarity = "dark_on_light"
        mask = (gray < min(180, int(np.percentile(gray, 35)))).astype(np.uint8) * 255
        conf = min(1.0, 0.45 + (border_luma - center_luma) / 255.0)
        mode = "inverted_or_dark_stroke"
    else:
        polarity = "unknown"
        _t, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        conf = 0.2
        mode = "inspect"
    mask = _clean_binary_mask(mask, (2, 2), None)
    out.mask = mask
    out.meta["panel_polarity"] = {
        "polarity": polarity,
        "recommended_threshold_mode": mode,
        "recommended_branch": mode,
        "confidence": float(conf),
        "border_luma_median": border_luma,
        "center_luma_median": center_luma,
        "yellow_score": yellow_score,
        "amber_score": amber_score,
        "white_score": white_score,
        "dark_score": dark_score,
    }
    out.stages["Panel Polarity Mask"] = mask
    _put_timing(out, "panel_polarity", started)
    return out


def run_sauvola_threshold(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    gray = _gray_image(image)
    blur_k = int(p.get("pre_blur", 0) or 0)
    if blur_k > 1:
        gray = cv2.GaussianBlur(gray, (_odd_value(blur_k, 3), _odd_value(blur_k, 3)), 0)
    window = _odd_value(p.get("window_size", 25), 3)
    gray_f = gray.astype(np.float32)
    mean = cv2.boxFilter(gray_f, -1, (window, window), normalize=True)
    mean_sq = cv2.boxFilter(gray_f * gray_f, -1, (window, window), normalize=True)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    k = float(p.get("k", 0.2))
    r = max(1.0, float(p.get("r", 128.0)))
    thresh = mean * (1.0 + k * ((std / r) - 1.0))
    mask = (gray_f < thresh if _basic_bool_param(p.get("invert", False), False) else gray_f > thresh).astype(np.uint8) * 255
    if _basic_bool_param(p.get("post_cleanup", True), True):
        mask = _clean_binary_mask(mask, (2, 2), None)
    out.mask = mask
    out.meta["sauvola_threshold"] = {"window_size": int(window), "k": k, "r": r, "invert": _basic_bool_param(p.get("invert", False), False), "coverage": float(np.mean(mask > 0))}
    out.stages["Sauvola Threshold"] = mask
    out.stages["Sauvola Threshold Map"] = _basic_normalize_u8(thresh)
    _put_timing(out, "sauvola_threshold", started)
    return out


def _morph_op(name: str) -> int:
    return {
        "open": cv2.MORPH_OPEN,
        "close": cv2.MORPH_CLOSE,
        "dilate": cv2.MORPH_DILATE,
        "erode": cv2.MORPH_ERODE,
    }.get(str(name).lower(), cv2.MORPH_CLOSE)


def run_directional_morphology(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    src = _basic_packet_binary_source(pkt, image)
    out = pkt.copy()
    direction = str(p.get("direction", "horizontal"))
    operation = str(p.get("operation", "close"))
    hw = max(1, int(p.get("horizontal_w", 5)))
    hh = max(1, int(p.get("horizontal_h", 1)))
    vw = max(1, int(p.get("vertical_w", 1)))
    vh = max(1, int(p.get("vertical_h", 5)))
    iterations = max(1, int(p.get("iterations", 1)))
    op = _morph_op(operation)
    h_result = cv2.morphologyEx(src, op, cv2.getStructuringElement(cv2.MORPH_RECT, (hw, hh)), iterations=iterations)
    v_result = cv2.morphologyEx(src, op, cv2.getStructuringElement(cv2.MORPH_RECT, (vw, vh)), iterations=iterations)
    if direction == "both":
        result = cv2.bitwise_or(h_result, v_result)
    elif direction == "vertical":
        result = v_result
    else:
        result = h_result
    out.mask = (result > 0).astype(np.uint8) * 255
    out.image = out.mask
    out.meta["directional_morphology"] = {"direction": direction, "operation": operation, "iterations": iterations, "coverage": float(np.mean(out.mask > 0))}
    out.stages["Directional Morphology"] = out.mask
    out.stages["Directional Morphology Difference"] = cv2.absdiff(src, out.mask)
    _put_timing(out, "directional_morphology", started)
    return out


def run_morphological_reconstruction(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    src = _basic_packet_binary_source(pkt, image)
    mode = str(p.get("mode", "reconstruct_by_dilation"))
    out = pkt.copy()
    iterations = 0
    if mode == "fill_holes":
        h, w = src.shape[:2]
        flood = src.copy()
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood, flood_mask, (0, 0), 255)
        result = cv2.bitwise_or(src, cv2.bitwise_not(flood))
        iterations = 1
    elif mode == "remove_border_touching":
        n, labels, stats, _cent = cv2.connectedComponentsWithStats((src > 0).astype(np.uint8), connectivity=8)
        h, w = src.shape[:2]
        result = np.zeros_like(src)
        for idx in range(1, n):
            x, y, bw, bh = [int(stats[idx, key]) for key in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)]
            if x <= 0 or y <= 0 or x + bw >= w or y + bh >= h:
                continue
            result[labels == idx] = 255
        iterations = 1
    else:
        k = max(1, int(p.get("seed_erode_kernel", 3)))
        max_iter = max(1, int(p.get("max_iterations", 64)))
        marker = cv2.erode(src, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)), iterations=1)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        result = marker
        for iterations in range(1, max_iter + 1):
            nxt = cv2.bitwise_and(cv2.dilate(result, kernel, iterations=1), src)
            if np.array_equal(nxt, result):
                result = nxt
                break
            result = nxt
    out.mask = (result > 0).astype(np.uint8) * 255
    out.image = out.mask
    out.meta["morphological_reconstruction"] = {"mode": mode, "iterations": int(iterations), "coverage": float(np.mean(out.mask > 0))}
    out.stages["Morphological Reconstruction"] = out.mask
    out.stages["Morphological Reconstruction Difference"] = cv2.absdiff(src, out.mask)
    _put_timing(out, "morphological_reconstruction", started)
    return out


def run_stroke_extract(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    gray = _gray_image(image)
    mode = str(p.get("mode", "blackhat_dark"))
    if mode == "local_dark":
        sigma = max(0.1, float(p.get("sigma", 5.0)))
        diff = cv2.subtract(cv2.GaussianBlur(gray, (0, 0), sigma), gray)
        threshold = max(int(p.get("floor", 8)), int(np.mean(diff) + float(p.get("std_weight", 0.75)) * np.std(diff)))
        raw = diff > threshold
        source = diff
    else:
        default_kernel = (15, 5) if mode == "tophat_bright" else (17, 7)
        kernel_w = max(1, int(p.get("kernel_w", default_kernel[0])))
        kernel_h = max(1, int(p.get("kernel_h", default_kernel[1])))
        op = cv2.MORPH_TOPHAT if mode == "tophat_bright" else cv2.MORPH_BLACKHAT
        source = cv2.morphologyEx(gray, op, cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, kernel_h)))
        threshold, raw = cv2.threshold(source, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    open_w = max(1, int(p.get("open_w", 2)))
    open_h = max(1, int(p.get("open_h", 2)))
    dilate_w = max(1, int(p.get("dilate_w", 2)))
    dilate_h = max(1, int(p.get("dilate_h", 1)))
    out.mask = _clean_binary_mask(raw, (open_w, open_h), (dilate_w, dilate_h))
    out.meta["stroke_extract"] = {
        "mode": mode,
        "threshold": int(threshold),
        "coverage": float(np.mean(out.mask > 0)),
    }
    out.stages["Stroke Extract"] = out.mask
    out.stages["Stroke Source"] = source
    _put_timing(out, "stroke_extract", started)
    return out


def run_digit_strip_normalize(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    box = _param_or_meta_box(p, pkt, image)
    x1, y1, x2, y2 = box
    strip = image[y1:y2, x1:x2].copy()
    if _basic_bool_param(p.get("normalize_lighting", True), True):
        strip, background, _flat_meta = _illumination_flatten_array(strip, {"method": "divide_blur", "kernel_size": int(p.get("lighting_kernel", 31)), "preserve_color": False})
        out.stages["Digit Strip Background"] = background
    elif strip.ndim == 3:
        strip = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
    polarity_meta = pkt.meta.get("panel_polarity") if isinstance(pkt.meta.get("panel_polarity"), dict) else {}
    polarity = str(p.get("polarity", polarity_meta.get("polarity", "auto")))
    gray = _gray_image(strip)
    if _basic_bool_param(p.get("normalize_polarity", True), True):
        if polarity in {"dark_on_light", "grey_on_yellow"} or (polarity == "auto" and float(np.mean(gray)) > 128.0):
            strip = cv2.bitwise_not(gray)
        elif strip.ndim == 3:
            strip = gray
    ow = max(1, int(p.get("output_width", 240)))
    oh = max(1, int(p.get("output_height", 40)))
    pad = max(0, int(p.get("padding", 4)))
    interpolation = _interpolation_flag(str(p.get("scale_method", "cubic")))
    if _basic_bool_param(p.get("keep_aspect", True), True):
        ih, iw = strip.shape[:2]
        inner_w = max(1, ow - 2 * pad)
        inner_h = max(1, oh - 2 * pad)
        scale = min(inner_w / max(1, iw), inner_h / max(1, ih))
        rw, rh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = cv2.resize(strip, (rw, rh), interpolation=interpolation)
        canvas = np.zeros((oh, ow), dtype=np.uint8) if resized.ndim == 2 else np.zeros((oh, ow, resized.shape[2]), dtype=np.uint8)
        ox = (ow - rw) // 2
        oy = (oh - rh) // 2
        canvas[oy : oy + rh, ox : ox + rw] = resized
        normalized = canvas
        transform = {"scale": float(scale), "pad_x": int(ox), "pad_y": int(oy), "resized_width": int(rw), "resized_height": int(rh)}
    else:
        normalized = cv2.resize(strip, (ow, oh), interpolation=interpolation)
        transform = {"scale_x": ow / max(1, strip.shape[1]), "scale_y": oh / max(1, strip.shape[0]), "pad_x": 0, "pad_y": 0}
    out.image = normalized
    out.roi_box = list(pkt.roi_box) if pkt.roi_box is not None else None
    out.meta["digit_strip_normalize"] = {
        "box_xyxy": box,
        "output_width": ow,
        "output_height": oh,
        "polarity": polarity,
        "normalized_foreground": "bright",
        "transform": transform,
        "source_roi_box": None if pkt.roi_box is None else list(pkt.roi_box),
    }
    out.stages["Digit Strip Normalize"] = normalized
    _put_timing(out, "digit_strip_normalize", started)
    return out


def _smooth_projection(values: np.ndarray, window: int) -> np.ndarray:
    if values.size == 0:
        return values.astype(np.float32)
    k = max(1, int(window))
    if k <= 1:
        return values.astype(np.float32)
    kernel = np.ones(k, dtype=np.float32) / float(k)
    return np.convolve(values.astype(np.float32), kernel, mode="same")


def _projection_debug_image(projection: np.ndarray, width: int = 360, height: int = 120) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if projection.size == 0:
        return canvas
    vals = projection.astype(np.float32)
    vals = vals / max(float(vals.max()), 1e-6)
    xs = np.linspace(0, width - 1, num=vals.size).astype(np.int32)
    pts = []
    for x, val in zip(xs, vals):
        y = height - 1 - int(round(float(val) * (height - 10)))
        pts.append((int(x), int(y)))
    for a, b in zip(pts, pts[1:]):
        cv2.line(canvas, a, b, (80, 220, 255), 1, cv2.LINE_AA)
    return canvas


def _default_slot_boxes(shape: tuple[int, int], slots: int, padding: int = 4) -> list[list[int]]:
    h, w = shape[:2]
    usable_w = max(1, w - 2 * padding)
    slot_w = usable_w / max(1, slots)
    return [
        [int(round(padding + idx * slot_w)), max(0, padding), int(round(padding + (idx + 1) * slot_w)), max(padding + 1, h - padding)]
        for idx in range(slots)
    ]


def run_projection_slot_refine(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    binary = _basic_packet_binary_source(pkt, image)
    if binary.shape[:2] != image.shape[:2]:
        binary = cv2.resize(binary, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    projection = np.mean(binary > 0, axis=0).astype(np.float32)
    smooth = _smooth_projection(projection, int(p.get("smooth_window", 5)))
    expected_slots = max(1, int(p.get("expected_slots", 8)))
    boxes = _default_slot_boxes(binary.shape, expected_slots)
    allowed = max(0, int(p.get("allow_small_shift_px", 4)))
    threshold = max(float(np.max(smooth)) * float(p.get("min_peak_prominence", 0.25)), 0.01) if smooth.size else 0.01
    active = np.where(smooth >= threshold)[0] if smooth.size else np.array([], dtype=np.int32)
    groups: list[tuple[int, int, float]] = []
    if active.size:
        start = int(active[0])
        prev = int(active[0])
        for val in active[1:]:
            cur = int(val)
            if cur > prev + 1:
                groups.append((start, prev, float(np.max(smooth[start : prev + 1]))))
                start = cur
            prev = cur
        groups.append((start, prev, float(np.max(smooth[start : prev + 1]))))
    refined: list[list[int]] = []
    for box in boxes:
        x1, y1, x2, y2 = box
        center = 0.5 * (x1 + x2)
        nearby = [g for g in groups if abs(0.5 * (g[0] + g[1]) - center) <= max(allowed, (x2 - x1) * 0.55)]
        if nearby:
            best = max(nearby, key=lambda item: item[2])
            target_center = 0.5 * (best[0] + best[1])
            dx = int(round(np.clip(target_center - center, -allowed, allowed)))
            refined.append([x1 + dx, y1, x2 + dx, y2])
        else:
            refined.append(box)
    overlay = context.as_bgr(image).copy()
    for idx, box in enumerate(refined, start=1):
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (80, 255, 160), 1)
        cv2.putText(overlay, str(idx), (x1 + 1, max(10, y1 + 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 255, 160), 1, cv2.LINE_AA)
    out.image = overlay if _basic_bool_param(p.get("debug", True), True) else image.copy()
    out.meta["projection_slot_refine"] = {
        "expected_format": str(p.get("expected_format", "M:SS.mmm")),
        "expected_slots": expected_slots,
        "digit_slots": int(p.get("digit_slots", 6)),
        "boxes": refined,
        "peak_groups": [[int(a), int(b), float(score)] for a, b, score in groups],
        "projection_threshold": float(threshold),
    }
    out.stages["Projection Slot Refine"] = overlay
    out.stages["Projection Profile"] = _projection_debug_image(smooth)
    _put_timing(out, "projection_slot_refine", started)
    return out


def run_seven_segment_stroke_enhance(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    gray = _gray_image(image)
    hw = max(1, int(p.get("horizontal_kernel_width", 15)))
    vh = max(1, int(p.get("vertical_kernel_height", 9)))
    mode = str(p.get("mode", "auto"))
    bright_h = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (hw, 3)))
    bright_v = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (3, vh)))
    dark_h = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (hw, 3)))
    dark_v = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (3, vh)))
    bright = cv2.bitwise_or(bright_h, bright_v)
    dark = cv2.bitwise_or(dark_h, dark_v)
    if mode == "dark_strokes":
        source = dark
    elif mode == "bright_strokes":
        source = bright
    else:
        source = bright if float(np.mean(bright)) >= float(np.mean(dark)) else dark
        mode = "bright_strokes" if source is bright else "dark_strokes"
    if str(p.get("combine", "or")) == "weighted":
        source = cv2.addWeighted(bright, 0.5, dark, 0.5, 0)
    _t, mask = cv2.threshold(source, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    min_area = max(0, int(p.get("min_component_area", 2)))
    max_area = max(0, int(p.get("max_component_area", 10000)))
    if min_area or max_area:
        n, labels, stats, _cent = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        filtered = np.zeros_like(mask)
        for idx in range(1, n):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            if max_area and area > max_area:
                continue
            filtered[labels == idx] = 255
        mask = filtered
    out.mask = mask
    out.image = mask
    out.meta["seven_segment_stroke_enhance"] = {"mode": mode, "coverage": float(np.mean(mask > 0)), "horizontal_kernel_width": hw, "vertical_kernel_height": vh}
    out.stages["Seven Segment Stroke Enhance"] = mask
    out.stages["Seven Segment Stroke Source"] = source
    _put_timing(out, "seven_segment_stroke_enhance", started)
    return out


def _segment_regions(box: list[int], margin: int) -> dict[str, tuple[int, int, int, int]]:
    x1, y1, x2, y2 = [int(v) for v in box]
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    t = max(1, min(w, h) // 6)
    mx = max(0, int(margin))
    return {
        "a": (x1 + mx + t, y1 + mx, x2 - mx - t, y1 + mx + t),
        "b": (x2 - mx - t, y1 + mx + t, x2 - mx, y1 + h // 2),
        "c": (x2 - mx - t, y1 + h // 2, x2 - mx, y2 - mx - t),
        "d": (x1 + mx + t, y2 - mx - t, x2 - mx - t, y2 - mx),
        "e": (x1 + mx, y1 + h // 2, x1 + mx + t, y2 - mx - t),
        "f": (x1 + mx, y1 + mx + t, x1 + mx + t, y1 + h // 2),
        "g": (x1 + mx + t, y1 + h // 2 - t // 2, x2 - mx - t, y1 + h // 2 + t // 2 + 1),
    }


def run_segment_likelihood_map(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    p = node.params
    image = _node_image(pkt, original)
    out = pkt.copy()
    binary = _basic_packet_binary_source(pkt, image)
    boxes = ((pkt.meta.get("projection_slot_refine") or {}).get("boxes") if isinstance(pkt.meta.get("projection_slot_refine"), dict) else None) or _default_slot_boxes(binary.shape, int(p.get("expected_slots", 8)))
    margin = max(0, int(p.get("segment_margin", 1)))
    min_on = max(0.0, min(1.0, float(p.get("min_on_ratio", 0.25))))
    overlay = context.as_bgr(image).copy()
    results: list[dict[str, Any]] = []
    for slot_idx, box in enumerate(boxes, start=1):
        regions = _segment_regions([int(v) for v in box], margin)
        confidences: dict[str, float] = {}
        active: set[str] = set()
        for name, (x1, y1, x2, y2) in regions.items():
            x1 = max(0, min(binary.shape[1] - 1, x1))
            y1 = max(0, min(binary.shape[0] - 1, y1))
            x2 = max(x1 + 1, min(binary.shape[1], x2))
            y2 = max(y1 + 1, min(binary.shape[0], y2))
            ratio = float(np.mean(binary[y1:y2, x1:x2] > 0))
            confidences[name] = ratio
            if ratio >= min_on:
                active.add(name)
            color = (80, 255, 160) if ratio >= min_on else (90, 90, 220)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 1)
        ranked = sorted(SEGMENT_DIGITS.items(), key=lambda item: len(active.symmetric_difference(item[1])))
        results.append({"slot": slot_idx, "box": [int(v) for v in box], "segments": confidences, "active": sorted(active), "candidates": [digit for digit, _segments in ranked[:3]]})
        cv2.putText(overlay, ranked[0][0], (int(box[0]), max(10, int(box[1]) - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 80), 1, cv2.LINE_AA)
    out.image = overlay
    out.meta["segment_likelihood_map"] = {"slots": results, "slot_count": len(results), "min_on_ratio": min_on}
    out.stages["Segment Likelihood Map"] = overlay
    _put_timing(out, "segment_likelihood_map", started)
    return out


def run_time_strip_quality_score(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    started = time.perf_counter()
    image = _node_image(pkt, original)
    out = pkt.copy()
    gray = _gray_image(image)
    mask = _basic_packet_binary_source(pkt, image)
    fg = gray[mask > 0]
    bg = gray[mask == 0]
    sharpness = min(1.0, float(cv2.Laplacian(gray, cv2.CV_32F).var()) / 600.0)
    contrast = min(1.0, abs(float(np.mean(fg)) - float(np.mean(bg))) / 128.0) if fg.size and bg.size else 0.0
    density = float(np.mean(mask > 0))
    density_score = max(0.0, 1.0 - abs(density - 0.18) / 0.18)
    noise_components = 0
    if mask.size:
        n, _labels, stats, _cent = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
        noise_components = sum(1 for idx in range(1, n) if int(stats[idx, cv2.CC_STAT_AREA]) <= 2)
    noise_score = max(0.0, 1.0 - min(1.0, noise_components / 80.0))
    seg_meta = pkt.meta.get("segment_likelihood_map") if isinstance(pkt.meta.get("segment_likelihood_map"), dict) else {}
    slots = seg_meta.get("slots") if isinstance(seg_meta.get("slots"), list) else []
    if slots:
        completeness_vals = []
        for slot in slots:
            active = slot.get("active") if isinstance(slot, dict) else []
            completeness_vals.append(min(1.0, len(active or []) / 7.0))
        segment_score = float(np.mean(completeness_vals))
        slot_alignment_score = min(1.0, len(slots) / max(1.0, float((pkt.meta.get("projection_slot_refine") or {}).get("expected_slots", 8) if isinstance(pkt.meta.get("projection_slot_refine"), dict) else 8)))
    else:
        segment_score = 0.5
        slot_alignment_score = 0.5
    final = float(np.clip(0.20 * sharpness + 0.25 * contrast + 0.20 * density_score + 0.15 * slot_alignment_score + 0.10 * segment_score + 0.10 * noise_score, 0.0, 1.0))
    overlay = context.as_bgr(image).copy()
    lines = [
        f"quality={final:.3f}",
        f"sharp={sharpness:.2f} contrast={contrast:.2f}",
        f"density={density_score:.2f} align={slot_alignment_score:.2f}",
    ]
    for idx, line in enumerate(lines):
        cv2.putText(overlay, line, (6, 18 + idx * 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 255, 160), 1, cv2.LINE_AA)
    out.image = overlay
    out.meta["time_strip_quality_score"] = {
        "sharpness_score": float(sharpness),
        "contrast_score": float(contrast),
        "foreground_density_score": float(density_score),
        "slot_alignment_score": float(slot_alignment_score),
        "segment_completeness_score": float(segment_score),
        "noise_score": float(noise_score),
        "final_quality_score": final,
        "foreground_density": density,
        "noise_component_count": int(noise_components),
    }
    out.stages["Time Strip Quality Score"] = overlay
    _put_timing(out, "time_strip_quality_score", started)
    return out


def run_blur(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    image = _node_image(pkt, original)
    out = pkt.copy()
    k = context.odd(int(node.params.get("kernel", 3)), 1)
    out.image = cv2.GaussianBlur(image, (k, k), 0) if k > 1 else image.copy()
    out.stages["Blur"] = out.image
    return out


def run_sharpen(context: WorkflowNodeContext, node: NodeSpec, pkt: Packet, inputs: list[Packet], original: Any) -> Packet:
    image = _node_image(pkt, original)
    out = pkt.copy()
    amount = float(node.params.get("amount", 1.0))
    blur = cv2.GaussianBlur(image, (0, 0), 1.2)
    out.image = cv2.addWeighted(image, 1.0 + amount, blur, -amount, 0)
    out.stages["Sharpen"] = out.image
    return out
