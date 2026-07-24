from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def coco_dataset_baseline(dataset_root: str | Path) -> dict[str, Any]:
    root = Path(dataset_root)
    unique_annotation_files = sorted(root.glob("**/_annotations.coco.json"))
    if not unique_annotation_files:
        unique_annotation_files = sorted(root.glob("**/*.coco.json"))

    total_images = 0
    total_annotations = 0
    labels_by_class: dict[str, int] = {}
    split_stats: dict[str, dict[str, int]] = {}
    image_hashes: dict[str, list[str]] = {}

    for ann_path in unique_annotation_files:
        split = ann_path.parent.name
        data = _load_json(ann_path)
        categories = {int(cat.get("id", -1)): str(cat.get("name", cat.get("id", "unknown"))) for cat in data.get("categories", []) if isinstance(cat, dict)}
        images = data.get("images", []) if isinstance(data.get("images", []), list) else []
        annotations = data.get("annotations", []) if isinstance(data.get("annotations", []), list) else []
        split_stats.setdefault(split, {"images": 0, "annotations": 0})
        split_stats[split]["images"] += len(images)
        split_stats[split]["annotations"] += len(annotations)
        total_images += len(images)
        total_annotations += len(annotations)
        for ann in annotations:
            if not isinstance(ann, dict):
                continue
            name = categories.get(int(ann.get("category_id", -1)), str(ann.get("category_id", "unknown")))
            labels_by_class[name] = labels_by_class.get(name, 0) + 1
        for img in images:
            if not isinstance(img, dict):
                continue
            file_name = str(img.get("file_name", ""))
            image_path = ann_path.parent / file_name
            if image_path.exists() and image_path.is_file():
                try:
                    digest = hashlib.sha1(image_path.read_bytes()).hexdigest()
                    paths = image_hashes.setdefault(digest, [])
                    image_text = str(image_path)
                    if image_text not in paths:
                        paths.append(image_text)
                except OSError:
                    pass

    duplicate_groups = [paths for paths in image_hashes.values() if len(paths) > 1]
    likely_swaps = []
    normalized_names = {name.lower().replace("-", "_").replace(" ", "_"): count for name, count in labels_by_class.items()}
    if "player_timetrail_box" in normalized_names and "ghost_timetrail_box" in normalized_names:
        player = normalized_names["player_timetrail_box"]
        ghost = normalized_names["ghost_timetrail_box"]
        if player and ghost and max(player, ghost) / max(1, min(player, ghost)) > 4:
            likely_swaps.append("player/ghost label counts are highly imbalanced; inspect class-swap risk before training")

    return {
        "dataset_root": str(root),
        "annotation_files": [str(path) for path in unique_annotation_files],
        "image_count": total_images,
        "annotation_count": total_annotations,
        "labels_by_class": labels_by_class,
        "duplicate_group_count": len(duplicate_groups),
        "duplicate_groups": duplicate_groups[:25],
        "split_stats": split_stats,
        "class_swap_sanity": likely_swaps,
        "policy": "COCO labels are validation/training data only, never runtime fallback.",
    }
