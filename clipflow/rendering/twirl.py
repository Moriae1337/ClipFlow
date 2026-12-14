"""Warp a premultiplied layer by a radius-dependent rotation."""

from math import radians

import cv2
import numpy as np

from clipflow.contracts.effect_stack import TwirlSample


def twirl(image: np.ndarray, op: TwirlSample) -> np.ndarray:
    """Sample the inverse rotation to move content clockwise for positive angles."""
    if not op.angle_deg or not op.radius_px:
        return image
    h, w = image.shape[:2]
    x = np.arange(w, dtype=np.float32)[None, :] - op.x_px
    y = np.arange(h, dtype=np.float32)[:, None] - op.y_px
    distance = np.hypot(x, y)
    inside = distance < op.radius_px
    if not inside.any():
        return image
    theta = np.zeros_like(distance)
    theta[inside] = radians(op.angle_deg) * (1 - distance[inside] / op.radius_px) ** op.falloff
    c, s = np.cos(theta), np.sin(theta)
    source_x = op.x_px + c * x + s * y
    source_y = op.y_px - s * x + c * y
    border = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}
    return cv2.remap(image, source_x, source_y, cv2.INTER_LINEAR, borderMode=border[op.edge])
