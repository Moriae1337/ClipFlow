"""Screen a projected light band on a premultiplied layer."""

from math import cos, radians, sin

import numpy as np

from clipflow.contracts.light_sweep import SweepSample
from clipflow.rendering.blend import BlendSpace, _encode, _rgb


def light_sweep(layer: np.ndarray, op: SweepSample, space: BlendSpace) -> np.ndarray:
    """Preserve alpha and copy pixels outside the finite band without color conversion."""
    if not op.intensity or not op.width_px or op.tint == "#000000":
        return layer
    h, w = layer.shape[:2]
    angle = radians(op.angle_deg % 360)
    nx, ny = round(cos(angle), 15), round(sin(angle), 15)
    span = abs(nx) * w + abs(ny) * h
    x = (np.arange(w) + 0.5 - w / 2) * nx
    y = (np.arange(h) + 0.5 - h / 2) * ny
    distance = np.abs(x + y[:, None] - (op.position - 0.5) * span)
    half = op.width_px / 2
    inside = (distance < half) & (layer[..., 3] > 0)
    if not inside.any():
        return layer
    strength = op.intensity
    if op.softness:
        t = np.clip((half - distance[inside]) / (half * op.softness), 0, 1).astype(np.float32)
        strength = (t * t * (3 - 2 * t) * op.intensity)[:, None]
    pixels = layer[inside]
    rgb = _rgb(pixels, space)
    tint = np.frombuffer(bytes.fromhex(op.tint[1:]), dtype=np.uint8).astype(np.float32) / 255
    lit = rgb + (1 - rgb) * strength * tint
    result = layer.copy()
    result[inside, :3] = _encode(lit, space) * pixels[:, 3:]
    return result
