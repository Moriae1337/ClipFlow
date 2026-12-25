"""Evaluate procedural reveal order without changing the underlying clip clocks."""

from math import cos, radians, sin, tau

import numpy as np

from clipflow.core.contracts.effects.wipes import (
    BlockDissolve,
    GradientWipe,
    IrisWipe,
    LinearWipe,
    RadialWipe,
    TurbulentReveal,
    VenetianGrid,
    Wipe,
)
from clipflow.picture.rendering.raster.blend import BlendSpace, straight_rgb
from clipflow.picture.rendering.raster.draw_fractal_noise import hash_plane, noise_field


def _field(op: Wipe, t: float, w: int, h: int) -> np.ndarray:
    if isinstance(op, TurbulentReveal):
        return noise_field(op.noise.sample(t, width=w, height=h), w, h)
    if isinstance(op, BlockDissolve):
        # One stable value per tile, independent of the output resolution.
        grid = hash_plane(np.arange(op.columns, dtype=np.uint32), np.arange(op.rows, dtype=np.uint32), op.seed)
        return grid[np.arange(h)[:, None] * op.rows // h, np.arange(w)[None, :] * op.columns // w]
    x = np.arange(w, dtype=np.float32)[None, :] + 0.5
    y = np.arange(h, dtype=np.float32)[:, None] + 0.5
    if isinstance(op, GradientWipe):
        a, b, c, d = op.corners
        u, v = x / w, y / h
        return (a + (b - a) * u) * (1 - v) + (c + (d - c) * u) * v
    if isinstance(op, (IrisWipe, RadialWipe)):
        cx, cy = op.at("center_x", t) * w, op.at("center_y", t) * h
        dx, dy = x - cx, y - cy
        if isinstance(op, RadialWipe):
            return (np.arctan2(dx, -dy) / tau - op.at("angle_deg", t) / 360) % 1
        aspect = op.at("aspect", t)
        distance = np.hypot if op.shape == "ellipse" else np.maximum
        far = distance(max(cx, w - cx) / aspect, max(cy, h - cy))
        return distance(np.abs(dx) / aspect, np.abs(dy)) / far
    angle = radians(op.at("angle_deg", t) % 360)
    nx, ny = round(cos(angle), 15), round(sin(angle), 15)
    if isinstance(op, LinearWipe):
        return 0.5 + ((x - w / 2) * nx + (y - h / 2) * ny) / (w * abs(nx) + h * abs(ny))
    if isinstance(op, VenetianGrid):
        period = op.at("spacing", t) * min(w, h)
        phase = op.at("phase", t)
        u = (x * nx + y * ny) / period + phase
        v = (y * nx - x * ny) / period + phase
        return (2 * np.maximum(abs(u % 1 - 0.5), abs(v % 1 - 0.5))) ** 2
    return ((x * nx + y * ny) / (min(w, h) * op.at("spacing", t)) + op.at("phase", t)) % 1


def reveal(
    layer: np.ndarray, op: Wipe, local: int, frames: int, *, space: BlendSpace = "rgb"
) -> np.ndarray:
    """Gate incoming premultiplied pixels. A single-frame wipe selects incoming."""
    if not 0 <= local < frames:
        raise ValueError("Frame outside wipe.")
    t = local / (frames - 1) if frames > 1 else 1.0
    completion = op.progress(t)
    feather = op.at("feather", t)
    if completion == 0:
        return np.zeros_like(layer)
    if completion == 1:
        return layer
    h, w = layer.shape[:2]
    if isinstance(op, GradientWipe) and op.source == "incoming":
        order = straight_rgb(layer, space) @ np.float32([0.2126, 0.7152, 0.0722])
    else:
        order = _field(op, t, w, h)
    if op.reverse:
        order = 1 - order
    if feather:
        u = np.clip((completion * (1 + feather) - order) / feather, 0, 1)
        weight = (u * u * (3 - 2 * u)).astype(np.float32)
    else:
        weight = order < completion
    return layer * weight[..., None]
