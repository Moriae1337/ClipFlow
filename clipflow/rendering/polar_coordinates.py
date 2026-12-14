"""Resample premultiplied layers in polar coordinates."""

from math import tau

import cv2
import numpy as np

from clipflow.contracts.polar_coordinates import PolarSample


def polar_coordinates(image: np.ndarray, op: PolarSample) -> np.ndarray:
    """Interpolate sampling coordinates, joining the two ends of the angular axis."""
    if not op.amount:
        return image
    h, w = image.shape[:2]
    x = np.arange(w, dtype=np.float64)[None, :]
    y = np.arange(h, dtype=np.float64)[:, None]
    if op.mode == "wrap":
        dx, dy = x - op.x_px, y - op.y_px
        r = np.hypot(dx, dy)
        angle = (np.arctan2(dx, -dy) / tau - op.rotation) % 1
        # The pole has no unique longitude. Anchor it to the first column.
        mx = np.where(r == 0, 0, angle * w - 0.5)
        my = np.maximum(0, r * (h / op.radius_px) - 0.5)
        # Horizontal interpolation must wrap even when the radial edge is transparent.
        image = cv2.copyMakeBorder(image, 0, 0, 1, 1, cv2.BORDER_WRAP)
        mx = x + op.amount * (mx - x) + 1
        my = y + op.amount * (my - y)
    else:
        theta = tau * ((x + 0.5) / w + op.rotation)
        r = (y + 0.5) * (op.radius_px / h)
        mx = x + op.amount * (op.x_px + r * np.sin(theta) - x)
        my = y + op.amount * (op.y_px - r * np.cos(theta) - y)
    border = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}
    return cv2.remap(
        image, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderMode=border[op.edge]
    )
