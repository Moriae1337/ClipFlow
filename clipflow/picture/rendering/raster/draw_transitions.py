"""Reveal and transform two prepared pictures at a given transition progress."""

from math import cos, pi, radians, sin, tau

import cv2
import numpy as np

from clipflow.core.contracts.effects.transition_effects import (
    BlockDissolve,
    CardFlip,
    GradientWipe,
    IrisWipe,
    LinearWipe,
    MosaicTransition,
    PageTurn,
    RadialWipe,
    Slide,
    Surface,
    TurbulentReveal,
    VenetianGrid,
    Wipe,
)
from clipflow.core.contracts.effects.warps import CornerPinSample
from clipflow.picture.rendering.raster.blend import LUMA, BlendSpace, straight_rgb
from clipflow.picture.rendering.raster.blurs import soften
from clipflow.picture.rendering.raster.draw_generators import hash_plane, noise_field
from clipflow.picture.rendering.raster.draw_warps import corner_pin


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
        order = straight_rgb(layer, space) @ LUMA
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


def _shade(image, factor, yuv):
    """Scale encoded light around black without changing coverage."""
    result = image.copy()
    black = image[..., 3:] * np.float32([16, 128, 128]) if yuv else 0
    result[..., :3] = black + (image[..., :3] - black) * factor
    return result


def _face(image, left, right, perspective):
    """Project the left and right (x, depth) edges in centered face units."""
    h, w = image.shape[:2]

    def edge(point):
        x, z = point
        scale = 1 / (1 + perspective * z)
        return w * (0.5 + x * scale) - 0.5, h * (1 - scale) / 2 - 0.5

    x0, y0 = edge(left)
    x1, y1 = edge(right)
    if x1 - x0 < 1e-4:
        return np.zeros_like(image)
    corners = ((x0, y0), (x1, y1), (x1, h - 1 - y1), (x0, h - 1 - y0))
    return corner_pin(image, CornerPinSample(corners))


def _turn(a, b, op, t, p, yuv, separate):
    h, w = a.shape[:2]
    perspective = op.at("perspective", t)
    shade = op.at("shade", t)
    backdrop = a if separate else a * (1 - p) + b * p
    bg = _shade(soften(backdrop, 0.045 * min(h, w)), 0.36, yuv)
    if isinstance(op, CardFlip):
        angle = pi * (p if p < 0.5 else p - 1)
        width = 0.5 * cos(angle)
        depth = 0.5 * sin(angle)
        plane = _face(a if p < 0.5 else b, (-width, depth), (width, -depth), perspective)
        front = _shade(plane, 1 - shade * (1 - cos(angle)), yuv)
        if separate:
            if p < 0.5:
                return front + bg * (1 - front[..., 3:]), np.zeros_like(b)
            return bg, front
    else:
        c, s = cos(p * pi / 2), sin(p * pi / 2)
        # Both planes share exactly one edge, including its subpixel coverage.
        seam = (0.5 * (c - s), 0.5 * (1 - c - s))
        first = _face(a, (-0.5 * (c + s), 0.5 * (1 + s - c)), seam, perspective)
        second = _face(b, seam, (0.5 * (c + s), 0.5 * (1 + c - s)), perspective)
        first = _shade(first, 1 - shade * (1 - c), yuv)
        second = _shade(second, 1 - shade * (1 - s), yuv)
        if separate:
            # Shared edges have additive coverage. Undo the extra attenuation of source-over.
            edge = w * (0.5 + seam[0] / (1 + perspective * seam[1]))
            remaining = np.clip(edge - np.arange(w, dtype=np.float32), 0, 1)
            scale = np.maximum(remaining[None, :, None], first[..., 3:])
            base = np.divide(first, scale, out=np.zeros_like(first), where=scale > 0)
            return base + bg * (1 - base[..., 3:]), second
        front = first + second
        np.minimum(front[..., 3], 1, out=front[..., 3])
    return front + bg * (1 - front[..., 3:])


def _page(a, b, op, t, p, yuv, separate):
    h, w = a.shape[:2]
    x = (np.arange(w, dtype=np.float32)[None, :] + 0.5) / w
    y = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / h
    radius = op.at("curl", t)
    tilt = op.at("tilt", t)
    shade = op.at("shade", t)
    bend = 1 + abs(tilt) * 0.5 - p * (1 + abs(tilt) + radius) + tilt * (y - 0.5)
    u = (x - bend) / radius
    angle = np.arcsin(np.clip(u, 0, 1))
    back = bend + radius * (pi - angle + np.maximum(-u, 0))
    reverse = back <= 1
    source = np.where(reverse, back, np.where(u < 0, x, bend + radius * angle))
    page = cv2.remap(
        a,
        (source * w - 0.5).astype(np.float32),
        np.broadcast_to(y * h - 0.5, (h, w)).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    # Reveal the back of the sheet after the far end has traversed the bend.
    fold = np.clip(u, 0, 1)
    highlight = (0.33 + 0.67 * (1 - fold**3)) * reverse
    if yuv:
        paper = page[..., 3:] * np.float32([235, 128, 128])
    else:
        paper = page[..., 3:]
    page[..., :3] += (paper - page[..., :3]) * (highlight * shade)[..., None]
    page = _shade(page, (1 - 0.55 * shade * fold**3)[..., None], yuv)
    coverage = np.clip((1 - u) * radius * w + 0.5, 0, 1) * (source <= 1)
    shadow = 1 - 0.55 * shade * np.exp(-3 * np.maximum(u - 1, 0))
    under = _shade(b, shadow[..., None], yuv)
    if separate:
        # Preserve the sheet's native alpha independently of its geometric edge.
        base = np.where(coverage[..., None] > 0, page, a)
        return base, under * (1 - page[..., 3:] * coverage[..., None])
    page *= coverage[..., None]
    return page + under * (1 - page[..., 3:])


def _slide(a: np.ndarray, b: np.ndarray, op: Slide, p: float) -> np.ndarray:
    """Partition at shared pixel edges so alpha and odd widths stay intact."""
    h, w = a.shape[:2]
    if op.mode in ("split_open", "split_close"):
        if op.mode == "split_close":
            a, b, p = b, a, 1 - p
        m = w // 2
        left, right = round(m * p), round((w - m) * p)
        return np.concatenate((a[:, left:m], b[:, m - left : m + right], a[:, m : w - right]), axis=1)
    n = round(w * p)
    if op.mode == "cover":
        return np.concatenate((a[:, : w - n], b[:, :n]), axis=1)
    if op.mode == "reveal":
        return np.concatenate((a[:, n:], b[:, w - n :]), axis=1)
    if op.mode == "push":
        return np.concatenate((a[:, n:], b[:, :n]), axis=1)
    count = min(h, op.strips or 6)
    out = np.empty_like(a)
    for i in range(count):
        rows = slice((i * h + count - 1) // count, ((i + 1) * h + count - 1) // count)
        if i % 2:
            out[rows, :n], out[rows, n:] = b[rows, w - n :], a[rows, : w - n]
        else:
            out[rows, : w - n], out[rows, w - n :] = a[rows, n:], b[rows, :n]
    return out


def render_surface(
    a: np.ndarray, b: np.ndarray, op: Surface, local: int, frames: int, *, yuv: bool
) -> np.ndarray:
    """Evaluate prepared outgoing and incoming layers on a visible-endpoint clock."""
    return _geometry(a, b, op, local, frames, yuv, separate=False)


def surface_layers(
    a: np.ndarray, b: np.ndarray, op: Surface, local: int, frames: int, *, yuv: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Project A and B separately for screen-space masks and source-over blending."""
    return _geometry(a, b, op, local, frames, yuv, separate=True)


def _geometry(a, b, op, local, frames, yuv, separate):
    t = local / (frames - 1) if frames > 1 else 1.0
    p = op.progress(t)
    if p == 0 or p == 1:
        if separate:
            return a, np.zeros_like(b) if p == 0 else b
        return a.copy() if p == 0 else b.copy()
    if isinstance(op, MosaicTransition):
        h, w = a.shape[:2]
        size = max(1, op.at("size", t) * min(w, h) * sin(pi * p) ** 2)

        def tiles(image):
            grid = max(1, round(w / size)), max(1, round(h / size))
            small = cv2.resize(image, grid, interpolation=cv2.INTER_AREA)
            return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

        if separate:
            return tiles(a), tiles(b) * p
        return tiles(a * (1 - p) + b * p)
    if op.axis == "y":
        a, b = a.swapaxes(0, 1), b.swapaxes(0, 1)
    if op.reverse:
        a, b = a[:, ::-1], b[:, ::-1]
    if isinstance(op, Slide):
        result = _slide(a, b, op, p)
        if separate:
            # Reuse the exact strip boundaries even for odd canvases and reversed splits.
            empty = np.zeros(a.shape[:2], dtype=bool)
            mask = _slide(empty, ~empty, op, p)[..., None]
            result = np.where(mask, a, result), np.where(mask, result, 0)
    else:
        render = _page if isinstance(op, PageTurn) else _turn
        result = render(a, b, op, t, p, yuv, separate)

    def restore(image):
        if op.reverse:
            image = image[:, ::-1]
        return image.swapaxes(0, 1) if op.axis == "y" else image

    if separate:
        return restore(result[0]), restore(result[1])
    return restore(result)
