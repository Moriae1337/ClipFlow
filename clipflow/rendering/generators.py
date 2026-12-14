"""Rasterize spatial generators in encoded SDR under existing layer coverage."""

from math import cos, radians, sin

import numpy as np

from clipflow.contracts.generators import GeneratorSample
from clipflow.rendering.blend import BlendSpace, _encode


def _stripe(x: np.ndarray, period: float, width: float) -> np.ndarray:
    """Integrate a periodic binary stripe across a one-pixel footprint."""
    width = min(period, width)

    def integral(t):
        cycles, phase = np.divmod(t, period)
        return cycles * width + np.minimum(phase, width)

    return np.clip(integral(x + 0.5) - integral(x - 0.5), 0, 1).astype(np.float32)


def _cells(x, y, w, h, p):
    angle = radians(p["angle_deg"] % 360)
    c, s = round(cos(angle), 15), round(sin(angle), 15)
    dx, dy = x - p["center_x"] * w, y - p["center_y"] * h
    u, v = c * dx + s * dy, c * dy - s * dx
    side = min(w, h)
    a, b = p["cell_width"] * side, p["cell_height"] * side
    if "line_width" in p:
        line = p["line_width"] * side
        i = _stripe(u + line / 2, a, line)
        j = _stripe(v + line / 2, b, line)
        return i + j - i * j
    i = _stripe(u, 2 * a, a)
    j = _stripe(v, 2 * b, b)
    return i + j - 2 * i * j


def _four(x, y, w, h, p, colors):
    distances = [np.hypot(x - p[f"x{i}"] * w, y - p[f"y{i}"] * h).astype(np.float32) for i in range(1, 5)]
    # Ratios avoid overflow near pins and give tied pins equal weight.
    nearest = np.minimum.reduce(distances)
    total = np.zeros((h, w), np.float32)
    rgb = np.zeros((h, w, 3), np.float32)
    for d, color in zip(distances, colors):
        weight = np.divide(nearest, d, out=np.ones_like(d), where=d > 0) ** p["power"]
        total += weight
        rgb += weight[..., None] * color
    return rgb / total[..., None]


def generate(layer: np.ndarray, op: GeneratorSample, space: BlendSpace) -> np.ndarray:
    """Fill at pixel centers, retaining input alpha and exact pixels between grid lines."""
    h, w = layer.shape[:2]
    p = op.params
    x = np.arange(w)[None, :] + 0.5
    y = np.arange(h)[:, None] + 0.5
    colors = [np.frombuffer(bytes.fromhex(c[1:]), dtype=np.uint8).astype(np.float32) / 255 for c in op.colors]
    alpha = layer[..., 3:]
    if op.kind == "grid":
        if not p["line_width"]:
            return layer
        weight = _cells(x, y, w, h, p)[..., None]
        rgb = layer[..., :3]
        painted = rgb + (_encode(colors[0], space) * alpha - rgb) * weight
    elif op.kind == "four_color_gradient":
        painted = _encode(_four(x, y, w, h, p, colors), space) * alpha
    else:
        if op.kind == "gradient_ramp":
            dx, dy = x - p["start_x"] * w, y - p["start_y"] * h
            vx, vy = (p["end_x"] - p["start_x"]) * w, (p["end_y"] - p["start_y"]) * h
            length = np.hypot(vx, vy)
            if length < 1e-9:
                t = np.zeros((h, w), np.float32)
            else:
                t = np.hypot(dx, dy) / length if op.radial else (dx * vx + dy * vy) / (length * length)
                t = np.clip(t, 0, 1).astype(np.float32)
        elif op.kind == "checkerboard":
            t = _cells(x, y, w, h, p)
        else:
            raise ValueError("Unknown spatial generator.")
        painted = _encode(colors[0] + t[..., None] * (colors[1] - colors[0]), space) * alpha
    return np.concatenate((painted, alpha), axis=2)
