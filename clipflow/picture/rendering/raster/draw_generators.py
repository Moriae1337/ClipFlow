"""Draw gradients, patterns and seeded noise under the existing layer coverage."""

from math import cos, floor, radians, sin

import cv2
import numpy as np

from clipflow.core.contracts.effects.generators import GeneratorSample, NoiseSample
from clipflow.picture.rendering.raster.blend import BlendSpace, encode_rgb, hex_color
from clipflow.picture.rendering.raster.fields import cached_field
from clipflow.picture.rendering.raster.rows import by_rows, compiled_rows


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
    # Axis-aligned stripes need only one row and one column before combining them.
    if not s:
        u, v = c * dx, c * dy
    elif not c:
        u, v = s * dy, -s * dx
    else:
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
        color = encode_rgb(hex_color(op.colors[0]), space)
        if kernels := compiled_rows(layer):
            out = np.empty_like(layer)
            by_rows(lambda s: kernels.grid(layer[s], out[s], field[s], color), h)
            return out
        rgb = layer[..., :3]
        painted = rgb + (color * alpha - rgb) * field[..., None]
    else:
        painted = field if np.all(alpha == 1) else field * alpha
    return cv2.merge((painted, alpha))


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


def _smooth(t):
    return t * t * (3 - 2 * t)


def _axis(length: int, offset: float, cell: float):
    points = (np.arange(length, dtype=np.float64) + 0.5 - length / 2 - offset) / cell
    left = np.floor(points).astype(np.int64)
    grid = np.arange(left[0], left[-1] + 2, dtype=np.int64).astype(np.uint32)
    return grid, left - left[0], _smooth(points - left).astype(np.float32)


def hash_plane(x: np.ndarray, y: np.ndarray, salt: int) -> np.ndarray:
    """Hash integer coordinates with wrapping 32-bit arithmetic."""
    v = (x[None, :] * np.uint32(0x9E3779B1)) ^ (y[:, None] * np.uint32(0x85EBCA77))
    v ^= np.uint32(salt & 0xFFFFFFFF)
    v ^= v >> 16
    v *= np.uint32(0x7FEB352D)
    v ^= v >> 15
    v *= np.uint32(0x846CA68B)
    v ^= v >> 16
    return (v >> 8).astype(np.float32) / 16777215.0


@cached_field
def noise_field(op: NoiseSample, width: int, height: int, *, channel: int = 0) -> np.ndarray:
    """Interpolate independent octaves in space and evolution, dropping subpixel octaves."""
    total = np.zeros((height, width), np.float32)
    norm = 0.0
    weight = 1.0
    cell = max(1.0, op.scale_px)
    for octave in range(op.octaves):
        if weight == 0 or cell < 1:
            break
        x, ix, tx = _axis(width, op.x_px, cell)
        y, iy, ty = _axis(height, op.y_px, cell)
        z = op.evolution * (1.5**octave)
        iz = floor(z)
        salt = op.seed + 0x27D4EB2D * octave + 0x165667B1 * channel + 0xC2B2AE35 * iz
        grid = hash_plane(x, y, salt)
        if z != iz:
            grid += (hash_plane(x, y, salt + 0xC2B2AE35) - grid) * _smooth(z - iz)
        rows = grid[:, ix] * (1 - tx) + grid[:, ix + 1] * tx
        gain = weight if not octave else weight * _smooth(min(1.0, cell - 1))
        plane = rows[iy] * (1 - ty[:, None]) + rows[iy + 1] * ty[:, None]
        if op.turbulent:
            plane = np.abs(2 * plane - 1)
        total += gain * plane
        norm += gain
        cell *= 0.5
        weight *= op.persistence
    total /= norm
    total -= 0.5
    total *= op.contrast
    total += 0.5 + op.brightness
    return np.clip(total, 0, 1, out=total)


def texture(layer: np.ndarray, op: NoiseSample, *, yuv: bool) -> np.ndarray:
    """Fill the existing coverage with grayscale in RGB or limited-range YUV."""
    height, width = layer.shape[:2]
    field = noise_field(op, width, height)
    alpha = cv2.extractChannel(layer, 3)
    if yuv:
        luma = (16 + 219 * field) * alpha
        neutral = 128 * alpha
        return cv2.merge((luma, neutral, neutral, alpha))
    gray = field * alpha
    return cv2.merge((gray, gray, gray, alpha))
