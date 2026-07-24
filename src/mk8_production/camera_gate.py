from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Any, Literal

Layer0State = Literal[
    "NO_SCREEN",
    "AIMING",
    "CANDIDATE_VISIBLE",
    "TOO_BLURRY",
    "TOO_GLARED",
    "TOO_DARK",
    "TOO_ANGLED",
    "TOO_FAR",
    "ANALYZE_READY",
]


@dataclass(frozen=True)
class Layer0GateConfig:
    dark_mean_threshold: float = 25.0
    low_contrast_std_threshold: float = 8.0
    blur_laplacian_threshold: float = 25.0
    glare_fraction_threshold: float = 0.18
    candidate_yellow_fraction: float = 0.05
    weak_candidate_yellow_fraction: float = 0.008
    min_candidate_area_ratio: float = 0.025
    stable_delta_threshold: float = 4.0
    stable_frames_required: int = 2


@dataclass(frozen=True)
class Layer0GateResult:
    state: Layer0State
    reason: str
    metrics: dict[str, Any] = field(default_factory=dict)


class Layer0CameraGate:
    """Cheap pre-OCR camera gate.

    This gate intentionally does not read lap times or run OCR. It only decides
    whether a frame is visibly plausible enough for expensive analysis.
    """

    def __init__(self, config: Layer0GateConfig | None = None) -> None:
        self.config = config or Layer0GateConfig()
        self._last_signature: np.ndarray | None = None
        self._stable_count = 0

    def reset(self) -> None:
        self._last_signature = None
        self._stable_count = 0

    def analyze(self, frame_bgr: np.ndarray) -> Layer0GateResult:
        image = self._as_bgr(frame_bgr)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        mean = float(np.mean(gray))
        std = float(np.std(gray))
        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        glare_fraction = float(np.mean(np.all(image >= 245, axis=2)))
        yellow_mask = self._yellow_mask(hsv)
        yellow_fraction = float(np.mean(yellow_mask > 0))
        candidate_area_ratio, candidate_aspect = self._candidate_geometry(yellow_mask)
        stable_delta = self._update_stability(gray)
        stable = self._stable_count >= int(self.config.stable_frames_required)
        metrics = {
            "mean_luma": round(mean, 3),
            "std_luma": round(std, 3),
            "laplacian_var": round(lap_var, 3),
            "glare_fraction": round(glare_fraction, 5),
            "yellow_fraction": round(yellow_fraction, 5),
            "candidate_area_ratio": round(candidate_area_ratio, 5),
            "candidate_aspect": round(candidate_aspect, 3),
            "stable_delta": None if stable_delta is None else round(float(stable_delta), 3),
            "stable_count": int(self._stable_count),
        }

        if mean < float(self.config.dark_mean_threshold):
            return Layer0GateResult("TOO_DARK", "frame_too_dark", metrics)
        if glare_fraction >= float(self.config.glare_fraction_threshold):
            return Layer0GateResult("TOO_GLARED", "glare_fraction_high", metrics)
        if std < float(self.config.low_contrast_std_threshold) and yellow_fraction < float(self.config.weak_candidate_yellow_fraction):
            return Layer0GateResult("NO_SCREEN", "low_contrast_no_candidate", metrics)

        strong_candidate = (
            yellow_fraction >= float(self.config.candidate_yellow_fraction)
            or candidate_area_ratio >= float(self.config.min_candidate_area_ratio)
        )
        weak_candidate = yellow_fraction >= float(self.config.weak_candidate_yellow_fraction)
        if weak_candidate and not strong_candidate:
            return Layer0GateResult("TOO_FAR", "candidate_signal_too_small", metrics)
        if strong_candidate and lap_var < float(self.config.blur_laplacian_threshold):
            return Layer0GateResult("TOO_BLURRY", "candidate_too_blurry", metrics)
        if strong_candidate and candidate_aspect >= 7.5:
            return Layer0GateResult("TOO_ANGLED", "candidate_aspect_extreme", metrics)
        if strong_candidate:
            return Layer0GateResult("ANALYZE_READY" if stable else "CANDIDATE_VISIBLE", "candidate_visible", metrics)
        return Layer0GateResult("AIMING", "no_clear_candidate", metrics)

    @staticmethod
    def _as_bgr(frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame

    @staticmethod
    def _yellow_mask(hsv: np.ndarray) -> np.ndarray:
        lower = np.array([12, 60, 80], dtype=np.uint8)
        upper = np.array([45, 255, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        kernel = np.ones((5, 5), dtype=np.uint8)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    @staticmethod
    def _candidate_geometry(mask: np.ndarray) -> tuple[float, float]:
        contours, _hier = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0, 0.0
        image_area = float(mask.shape[0] * mask.shape[1])
        contour = max(contours, key=cv2.contourArea)
        area_ratio = float(cv2.contourArea(contour)) / max(1.0, image_area)
        x, y, w, h = cv2.boundingRect(contour)
        _ = (x, y)
        aspect = float(max(w, h)) / float(max(1, min(w, h)))
        return area_ratio, aspect

    def _update_stability(self, gray: np.ndarray) -> float | None:
        signature = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
        if self._last_signature is None:
            self._last_signature = signature
            self._stable_count = 1
            return None
        delta = float(np.mean(cv2.absdiff(signature, self._last_signature)))
        if delta <= float(self.config.stable_delta_threshold):
            self._stable_count += 1
        else:
            self._stable_count = 1
        self._last_signature = signature
        return delta
