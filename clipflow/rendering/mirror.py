"""Reflect one half-plane onto the other on premultiplied layers."""

from math import cos, radians, sin

import cv2
import numpy as np

from clipflow.contracts.effect_stack import MirrorSample


def mirror(image: np.ndarray, op: MirrorSample) -> np.ndarray:
    """Copy the negative side of a directed normal onto its positive side."""
    if not op.amount:
        return image
    h, w = image.shape[:2]
    angle = radians(op.angle_deg % 360)
    nx, ny = round(cos(angle), 15), round(sin(angle), 15)
    x = np.arange(w, dtype=np.float64)[None, :]
    y = np.arange(h, dtype=np.float64)[:, None]
    distance = (x - op.x_px) * nx + (y - op.y_px) * ny
    # Ignore roundoff on the mirror line so those pixels stay bit-exact.
    shift = np.where(distance > 1e-9, 2 * distance, 0)
    mx = (x - shift * nx).astype(np.float32)
    my = (y - shift * ny).astype(np.float32)
    border = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}
    reflected = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=border[op.edge])
    if op.amount == 1:
        return reflected
    return image + op.amount * (reflected - image)
