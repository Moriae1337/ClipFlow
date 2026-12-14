"""Generate concentric traveling waves on premultiplied layers."""

from math import tau

import cv2
import numpy as np

from clipflow.contracts.effect_stack import RippleSample


def ripple(image: np.ndarray, op: RippleSample) -> np.ndarray:
    """Sample along radial rays with a smooth taper at the pivot and outer rim."""
    if not op.amplitude_px or not op.radius_px:
        return image
    h, w = image.shape[:2]
    cols = np.arange(w, dtype=np.float32)[None, :]
    rows = np.arange(h, dtype=np.float32)[:, None]
    x, y = cols - op.x_px, rows - op.y_px
    distance = np.hypot(x, y)
    inside = (distance > 0) & (distance < op.radius_px)
    if not inside.any():
        return image
    r = distance[inside]
    fade = min(op.radius_px * 0.5, op.wavelength_px * 0.5)
    t = np.minimum(1, np.minimum(r, op.radius_px - r) / fade)
    envelope = t * t * (3 - 2 * t)
    wave = np.sin(tau * (r / op.wavelength_px - op.phase))
    gain = np.zeros_like(distance)
    gain[inside] = op.amplitude_px * envelope * wave / r
    border = {"mirror": cv2.BORDER_REFLECT, "repeat": cv2.BORDER_WRAP, "transparent": cv2.BORDER_CONSTANT}
    return cv2.remap(image, cols - x * gain, rows - y * gain, cv2.INTER_LINEAR, borderMode=border[op.edge])
