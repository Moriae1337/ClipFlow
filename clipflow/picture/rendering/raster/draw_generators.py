"""Rasterize spatial generators in encoded SDR under existing layer coverage."""

from math import cos, radians, sin

import numpy as np

from clipflow.core.contracts.effects.generators import GeneratorSample
from clipflow.picture.rendering.raster.blend import BlendSpace, encode_rgb, hex_color
from clipflow.picture.rendering.raster.fields import cached_field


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
    if op.kind == "grid" and not op.params["line_width"]:
        return layer
    field = _pattern(w, h, op.kind, tuple(op.params.items()), op.colors, op.radial, space)
    alpha = layer[..., 3:]
    if op.kind == "grid":
        rgb = layer[..., :3]
        painted = rgb + (encode_rgb(hex_color(op.colors[0]), space) * alpha - rgb) * field[..., None]
    else:
        painted = field * alpha
    return np.concatenate((painted, alpha), axis=2)


@cached_field
def _pattern(w, h, kind, params, palette, radial, space):
    p = dict(params)
    x = np.arange(w)[None, :] + 0.5
    y = np.arange(h)[:, None] + 0.5
    if kind == "grid":
        return _cells(x, y, w, h, p)
    colors = [hex_color(c) for c in palette]
    if kind == "four_color_gradient":
        return encode_rgb(_four(x, y, w, h, p, colors), space)
    if kind == "gradient_ramp":
        dx, dy = x - p["start_x"] * w, y - p["start_y"] * h
        vx, vy = (p["end_x"] - p["start_x"]) * w, (p["end_y"] - p["start_y"]) * h
        length = np.hypot(vx, vy)
        if length < 1e-9:
            t = np.zeros((h, w), np.float32)
        else:
            t = np.hypot(dx, dy) / length if radial else (dx * vx + dy * vy) / (length * length)
            t = np.clip(t, 0, 1).astype(np.float32)
    elif kind == "checkerboard":
        t = _cells(x, y, w, h, p)
    else:
        raise ValueError("Unknown spatial generator.")
    return encode_rgb(colors[0] + t[..., None] * (colors[1] - colors[0]), space)
