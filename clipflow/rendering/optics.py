"""Map between rectilinear and equidistant radial coordinates."""

from math import hypot, radians, tan

import cv2
import numpy as np

from clipflow.contracts.effect_stack import OpticsSample


def optics_compensation(image: np.ndarray, op: OpticsSample) -> np.ndarray:
    """Resample premultiplied pixels with radius normalized to the farthest corner."""
    h, w = image.shape[:2]
    radius = hypot(max(op.x_px, w - 1 - op.x_px), max(op.y_px, h - 1 - op.y_px))
    theta = radians(op.fov_deg) * 0.5
    if not radius or theta < 1e-8:
        return image
    scale = theta + op.compensation * (tan(theta) - theta)
    x = np.arange(w, dtype=np.float64)[None, :] - op.x_px
    y = np.arange(h, dtype=np.float64)[:, None] - op.y_px
    r = np.hypot(x, y) / radius
    if op.mode == "fisheye":
        mapped = np.tan(theta * r) / scale
    else:
        mapped = np.arctan(scale * r) / theta
    gain = np.divide(mapped, r, out=np.ones_like(r), where=r > 0)
    mx = (op.x_px + x * gain).astype(np.float32)
    my = (op.y_px + y * gain).astype(np.float32)
    border = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}
    return cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=border[op.edge])
