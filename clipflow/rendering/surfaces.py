"""Render two premultiplied pictures with shared planar or curved geometry."""

from math import cos, pi, sin

import cv2
import numpy as np

from clipflow.contracts.corner_pin import CornerPinSample
from clipflow.contracts.surfaces import CardFlip, MosaicTransition, PageTurn, Slide, Surface
from clipflow.rendering.corner_pin import corner_pin
from clipflow.rendering.sharpen import soften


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


def _turn(a, b, op, t, p, yuv):
    h, w = a.shape[:2]
    perspective = op.at("perspective", t)
    shade = op.at("shade", t)
    bg = _shade(soften(a * (1 - p) + b * p, 0.045 * min(h, w)), 0.36, yuv)
    if isinstance(op, CardFlip):
        angle = pi * (p if p < 0.5 else p - 1)
        width = 0.5 * cos(angle)
        depth = 0.5 * sin(angle)
        plane = _face(a if p < 0.5 else b, (-width, depth), (width, -depth), perspective)
        front = _shade(plane, 1 - shade * (1 - cos(angle)), yuv)
    else:
        c, s = cos(p * pi / 2), sin(p * pi / 2)
        # Both planes share exactly one edge, including its subpixel coverage.
        seam = (0.5 * (c - s), 0.5 * (1 - c - s))
        first = _face(a, (-0.5 * (c + s), 0.5 * (1 + s - c)), seam, perspective)
        second = _face(b, seam, (0.5 * (c + s), 0.5 * (1 + c - s)), perspective)
        front = _shade(first, 1 - shade * (1 - c), yuv) + _shade(second, 1 - shade * (1 - s), yuv)
        np.minimum(front[..., 3], 1, out=front[..., 3])
    return front + bg * (1 - front[..., 3:])


def _page(a, b, op, t, p, yuv):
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
    page *= coverage[..., None]
    shadow = 1 - 0.55 * shade * np.exp(-3 * np.maximum(u - 1, 0))
    return page + _shade(b, shadow[..., None], yuv) * (1 - page[..., 3:])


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
    t = local / (frames - 1) if frames > 1 else 1.0
    p = op.progress(t)
    if p == 0 or p == 1:
        return a.copy() if p == 0 else b.copy()
    if isinstance(op, MosaicTransition):
        h, w = a.shape[:2]
        size = max(1, op.at("size", t) * min(w, h) * sin(pi * p) ** 2)
        small = cv2.resize(
            a * (1 - p) + b * p,
            (max(1, round(w / size)), max(1, round(h / size))),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    if op.axis == "y":
        a, b = a.swapaxes(0, 1), b.swapaxes(0, 1)
    if op.reverse:
        a, b = a[:, ::-1], b[:, ::-1]
    if isinstance(op, Slide):
        result = _slide(a, b, op, p)
    else:
        render = _page if isinstance(op, PageTurn) else _turn
        result = render(a, b, op, t, p, yuv)
    if op.reverse:
        result = result[:, ::-1]
    return result.swapaxes(0, 1) if op.axis == "y" else result
