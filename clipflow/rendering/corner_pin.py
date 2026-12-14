"""Place a premultiplied layer onto a perspective plane."""

from math import hypot

import cv2
import numpy as np

from clipflow.contracts.corner_pin import CornerPinSample


def corner_pin(image: np.ndarray, op: CornerPinSample) -> np.ndarray:
    """Resample one homography and clip coverage to the four destination edges."""
    h, w = image.shape[:2]
    source = ((-0.5, -0.5), (w - 0.5, -0.5), (w - 0.5, h - 0.5), (-0.5, h - 0.5))
    if op.corners == source:
        return image
    matrix = cv2.getPerspectiveTransform(np.float32(source), np.float32(op.corners))
    result = cv2.warpPerspective(
        image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    )
    # Pixel-wide edge coverage prevents back-projection beyond the vanishing line.
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    alpha = np.ones((h, w), np.float32)
    for i, (bx, by) in enumerate(op.corners):
        ax, ay = op.corners[i - 1]
        dx, dy = bx - ax, by - ay
        distance = ((y - ay) * dx - (x - ax) * dy) / hypot(dx, dy)
        np.minimum(alpha, distance + 0.5, out=alpha)
    result *= np.maximum(alpha, 0)[..., None]
    return result
