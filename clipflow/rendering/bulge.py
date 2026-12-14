"""Resample a premultiplied image using a signed radial deformation."""

import cv2
import numpy as np

from clipflow.contracts.effect_stack import BulgeSample


def bulge(image: np.ndarray, op: BulgeSample) -> np.ndarray:
    """Draw samples toward the pivot for positive strength and away for negative."""
    if not op.strength or not op.radius_px:
        return image
    h, w = image.shape[:2]
    cols = np.arange(w, dtype=np.float32)[None, :]
    rows = np.arange(h, dtype=np.float32)[:, None]
    x, y = cols - op.x_px, rows - op.y_px
    r2 = x * x + y * y
    limit = op.radius_px**2
    inside = r2 < limit
    if not inside.any():
        return image
    # The squared envelope has zero slope at the rim. The strength cap keeps radii ordered.
    gain = np.zeros_like(r2)
    gain[inside] = op.strength * (1 - r2[inside] / limit) ** 2
    border = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}
    return cv2.remap(image, cols - x * gain, rows - y * gain, cv2.INTER_LINEAR, borderMode=border[op.edge])
