"""Average rotated samples on float RGB and premultiplied layers."""

from math import ceil, hypot, radians

import cv2
import numpy as np


def spin_blur(image: np.ndarray, angle_deg: float, center_x: float, center_y: float) -> np.ndarray:
    """Blur symmetrically over a full arc in degrees about a normalized canvas point."""
    if not angle_deg:
        return image
    h, w = image.shape[:2]
    x, y = center_x * w - 0.5, center_y * h - 0.5
    radius = hypot(max(x, w - 1 - x), max(y, h - 1 - y))
    # Aim for one pixel per step at the furthest corner. Bound work on long arcs.
    half = min(64, max(1, ceil(radius * radians(angle_deg) / 2)))
    total = image.copy()
    for i in range(1, half + 1):
        angle = angle_deg * i / (2 * half)
        for rotation in (-angle, angle):
            matrix = cv2.getRotationMatrix2D((x, y), rotation, 1.0)
            total += cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    return total / (2 * half + 1)
