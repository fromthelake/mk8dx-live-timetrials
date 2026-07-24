from __future__ import annotations

import cv2
import numpy as np


def bgr_to_qimage_data(img: np.ndarray) -> tuple[bytes, int, int, int, str]:
    if img.ndim == 2:
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    rgb = np.ascontiguousarray(rgb)
    h, w = rgb.shape[:2]
    return rgb.tobytes(), w, h, int(rgb.strides[0]), "RGB888"
