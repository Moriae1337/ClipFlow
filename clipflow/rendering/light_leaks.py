"""Screen a seeded exposure gradient onto visible SDR pixels."""

from math import cos, radians, sin

import numpy as np

from clipflow.contracts.light_leaks import LeakSample
from clipflow.rendering.blend import BlendSpace, _encode, _rgb
from clipflow.rendering.fractal_noise import noise_field


def _color(value: str) -> np.ndarray:
    return np.frombuffer(bytes.fromhex(value[1:]), dtype=np.uint8).astype(np.float32) / 255


def light_leaks(layer: np.ndarray, op: LeakSample, space: BlendSpace) -> np.ndarray:
    """Measure distance from the entering edge and modulate local reach with noise."""
    if not op.intensity or not op.reach or op.tint == op.edge_tint == "#000000":
        return layer
    h, w = layer.shape[:2]
    angle = radians(op.angle_deg % 360)
    nx, ny = round(cos(angle), 15), round(sin(angle), 15)
    span = abs(nx) * w + abs(ny) * h
    x = (np.arange(w, dtype=np.float32) + 0.5 - w / 2) * nx
    y = (np.arange(h, dtype=np.float32) + 0.5 - h / 2) * ny
    distance = 0.5 + (x + y[:, None]) / span
    reach = op.reach
    if op.texture:
        field = noise_field(op.noise, w, h)
        reach = reach * (1 + op.texture * 1.8 * (field - 0.5))
    active = (distance < reach) & (layer[..., 3] > 0)
    if not active.any():
        return layer
    depth = 1 - distance[active] / (reach[active] if op.texture else reach)
    weight = op.intensity
    if op.softness:
        t = np.minimum(depth / op.softness, 1)
        weight = (op.intensity * t * t * (3 - 2 * t))[:, None]
    base = _color(op.tint)
    color = base + (_color(op.edge_tint) - base) * depth[:, None] ** 3
    pixels = layer[active]
    rgb = _rgb(pixels, space)
    lit = rgb + (1 - rgb) * (-np.expm1(-color * weight))
    out = layer.copy()
    out[active, :3] = _encode(lit, space) * pixels[:, 3:]
    return out
