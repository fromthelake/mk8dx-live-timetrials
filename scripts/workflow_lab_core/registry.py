from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


DATA_TYPE_ANY = "any"
DATA_TYPE_IMAGE = "image"
DATA_TYPE_MASK = "mask"
DATA_TYPE_EDGES = "edges"
DATA_TYPE_CONTOURS = "contours"
DATA_TYPE_QUAD = "quad"
DATA_TYPE_ANCHORS = "anchors"
DATA_TYPE_OCR_TEXT = "ocr_text"

CONTROL_NODE_TYPES = {
    "FlowJoin": "JOIN",
    "FlowOr": "OR",
    "FlowXor": "XOR",
    "FlowWhile": "WHILE",
}

_IMAGE_OUT = {
    "InputImage",
    "ResizeToCanonical",
    "AutoCardROI",
    "AutoCardROIGate",
    "SpatialROI",
    "AutoBrightnessContrast",
    "BrightnessContrast",
    "Grayscale",
    "ScaleImage",
    "CLAHE",
    "IlluminationFlatten",
    "EdgePreservingDenoise",
    "Blur",
    "Sharpen",
    "PerspectiveWarp",
    "FullFrameWarpPreview",
    "CanonicalPlayerBoxAlign",
    "FixedMK8Grid",
    "DigitCentering",
    "RFDetr3ClassDetect",
    "RFDetrDynamicLapGrid",
    "TimeTrialEndscreenGate",
    "PerspectiveScreenNormalize",
    "DigitStripNormalize",
    "ProjectionSlotRefine",
    "SegmentLikelihoodMap",
    "TimeStripQualityScore",
}

_MASK_OUT = {
    "HSVMask",
    "LabColorMask",
    "LabYellowMask",
    "ColorEdgeVoteMask",
    "AdaptiveThreshold",
    "OtsuThreshold",
    "PercentileThreshold",
    "ColorDistanceMask",
    "PanelPolarityDetect",
    "SauvolaThreshold",
    "DirectionalMorphology",
    "MorphologicalReconstruction",
    "StrokeExtract",
    "SevenSegmentStrokeEnhance",
    "ThresholdRange",
    "InvertMask",
    "MaskCleanup",
    "MaskCombine",
    "Morphology",
}

_EDGE_OUT = {
    "CannyEdges",
    "YellowGatedEdges",
    "Dilation",
}

_CONTOUR_OUT = {
    "FindContours",
    "ContourFilter",
}

_QUAD_OUT = {
    "ContourApproximation",
    "QuadGeometryFilter",
    "OrderQuadPoints",
    "GridIntersections",
    "QuadSelect",
    "YellowEdgeLineQuadSelect",
    "SemanticAnchorQuad",
    "MK8PlayerBoxCandidateSelect",
    "RoiRestore",
    "QuadEdgeSnapRefine",
    "LabColorStepEdgeRefine",
    "MaterialQuadRefine",
    "IterativeRefit",
    "PostWarpGate",
    "TemplateMatch",
    "FeatureHomography",
}

_ANCHOR_OUT = {
    "LapIndexTemplateMatch",
    "TotalTimeEdgeAnchor",
    "LapStripEdgeAnchor",
    "HoughLinesP",
    "AngleFilterLines",
    "ClusterLines",
    "RFDetrLapIndexRefine",
    "GeometryResidualScore",
}

_OCR_OUT = {
    "SevenSegmentSlotOCR",
    "OCRQualityGate",
    "ComponentDigitLocate",
    "ComponentSevenSegmentOCR",
    "OCRCandidateSelect",
    "SevenSegmentOCRProbe",
    "OfflineOCRDecode",
    "SevenSegmentOCRInspect",
    "SubmissionDraft",
    "TemporalConsensus",
}

_INPUT_OVERRIDES = {
    "InputImage": DATA_TYPE_ANY,
    "FindContours": DATA_TYPE_EDGES,
    "ContourFilter": DATA_TYPE_CONTOURS,
    "ContourApproximation": DATA_TYPE_CONTOURS,
    "QuadGeometryFilter": DATA_TYPE_QUAD,
    "OrderQuadPoints": DATA_TYPE_QUAD,
    "RoiRestore": DATA_TYPE_QUAD,
    "QuadEdgeSnapRefine": DATA_TYPE_QUAD,
    "LabColorStepEdgeRefine": DATA_TYPE_QUAD,
    "MaterialQuadRefine": DATA_TYPE_QUAD,
    "PerspectiveWarp": DATA_TYPE_QUAD,
    "PerspectiveScreenNormalize": DATA_TYPE_IMAGE,
    "TemplateMatch": DATA_TYPE_IMAGE,
    "FeatureHomography": DATA_TYPE_IMAGE,
    "FullFrameWarpPreview": DATA_TYPE_QUAD,
    "CanonicalPlayerBoxAlign": DATA_TYPE_IMAGE,
    "FixedMK8Grid": DATA_TYPE_IMAGE,
    "AutoCardROIGate": DATA_TYPE_IMAGE,
    "TimeTrialEndscreenGate": DATA_TYPE_IMAGE,
    "SevenSegmentSlotOCR": DATA_TYPE_IMAGE,
    "OCRQualityGate": DATA_TYPE_OCR_TEXT,
    "ComponentDigitLocate": DATA_TYPE_OCR_TEXT,
    "ComponentSevenSegmentOCR": DATA_TYPE_OCR_TEXT,
    "OCRCandidateSelect": DATA_TYPE_OCR_TEXT,
    "SevenSegmentOCRProbe": DATA_TYPE_IMAGE,
    "OfflineOCRDecode": DATA_TYPE_OCR_TEXT,
    "SevenSegmentOCRInspect": DATA_TYPE_OCR_TEXT,
    "TemporalConsensus": DATA_TYPE_OCR_TEXT,
    "SubmissionDraft": DATA_TYPE_OCR_TEXT,
    "FlowJoin": DATA_TYPE_ANY,
    "FlowOr": DATA_TYPE_ANY,
    "FlowXor": DATA_TYPE_ANY,
    "FlowWhile": DATA_TYPE_ANY,
}


@dataclass(frozen=True)
class NodeDefinition:
    node_type: str
    input_type: str = DATA_TYPE_IMAGE
    output_type: str = DATA_TYPE_IMAGE
    default_params: dict[str, Any] = field(default_factory=dict)
    parameter_ranges: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    parameter_options: dict[str, list[str]] = field(default_factory=dict)
    explanation: str = ""
    recommended_with: str = ""
    category: str = "Custom"
    cue: str = "[NODE]"
    color: str = "#9AA7B4"
    control_semantics: str | None = None


def node_output_type(node_type: str) -> str:
    if node_type in _MASK_OUT:
        return DATA_TYPE_MASK
    if node_type in _EDGE_OUT:
        return DATA_TYPE_EDGES
    if node_type in _CONTOUR_OUT:
        return DATA_TYPE_CONTOURS
    if node_type in _QUAD_OUT:
        return DATA_TYPE_QUAD
    if node_type in _ANCHOR_OUT:
        return DATA_TYPE_ANCHORS
    if node_type in _OCR_OUT:
        return DATA_TYPE_OCR_TEXT
    if node_type in CONTROL_NODE_TYPES:
        return DATA_TYPE_ANY
    if node_type in _IMAGE_OUT:
        return DATA_TYPE_IMAGE
    return DATA_TYPE_IMAGE


def node_input_type(node_type: str) -> str:
    return _INPUT_OVERRIDES.get(node_type, DATA_TYPE_IMAGE)


def build_node_definitions(
    node_types: list[str],
    defaults: dict[str, dict[str, Any]],
    meta: dict[str, dict[str, str]],
    explanations: dict[str, str],
    recommended_with: dict[str, str],
    parameter_ranges: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    parameter_options: dict[tuple[str, str], list[str]] | None = None,
) -> dict[str, NodeDefinition]:
    ranges = parameter_ranges or {}
    options = parameter_options or {}
    definitions: dict[str, NodeDefinition] = {}
    for node_type in sorted(set(node_types) | {"InputImage"}):
        node_meta = meta.get(node_type, {})
        definitions[node_type] = NodeDefinition(
            node_type=node_type,
            input_type=node_input_type(node_type),
            output_type=node_output_type(node_type),
            default_params=dict(defaults.get(node_type, {})),
            parameter_ranges={key: value for (nt, key), value in ranges.items() if nt == node_type},
            parameter_options={key: list(value) for (nt, key), value in options.items() if nt == node_type},
            explanation=explanations.get(node_type, ""),
            recommended_with=recommended_with.get(node_type, ""),
            category=node_meta.get("category", "Custom"),
            cue=node_meta.get("cue", "[NODE]"),
            color=node_meta.get("color", "#9AA7B4"),
            control_semantics=CONTROL_NODE_TYPES.get(node_type),
        )
    return definitions
