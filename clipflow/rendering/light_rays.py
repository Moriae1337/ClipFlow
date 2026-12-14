"""Integrate visible highlights toward an optical origin on SDR layers."""

from math import exp

import cv2
import numpy as np

from clipflow.contracts.light_rays import RaySample
from clipflow.rendering.blend import BlendSpace, _encode, _rgb


def light_rays(layer: np.ndarray, op: RaySample, space: BlendSpace) -> np.ndarray:
    """Spread a scalar emission field and screen its tint under the original coverage."""
    if not op.intensity or not op.length:
        return layer
    h, w = layer.shape[:2]
    alpha = layer[..., 3]
    rgb = _rgb(layer, space)
    luma = rgb @ np.float32([0.2126, 0.7152, 0.0722])
    emission = np.clip((luma - op.threshold) / (1 - op.threshold), 0, 1) * alpha
    if not emission.any():
        return layer
    total = np.zeros_like(alpha)
    samples = 48
    for i in range(samples):
        t = (i + 0.5) / samples
        shift = t * op.length
        matrix = np.array([[1 - shift, 0, shift * op.x_px], [0, 1 - shift, shift * op.y_px]])
        field = cv2.warpAffine(
            emission,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        total += field * exp(-op.decay * t)
    strength = np.minimum(total * (op.intensity / samples), 1)
    tint = np.frombuffer(bytes.fromhex(op.tint[1:]), dtype=np.uint8).astype(np.float32) / 255
    lit = rgb + (1 - rgb) * strength[..., None] * tint
    out = layer.copy()
    out[..., :3] = _encode(lit, space) * alpha[..., None]
    return out
