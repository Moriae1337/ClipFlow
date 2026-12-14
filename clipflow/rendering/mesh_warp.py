"""Invert individual bilinear cells and resample a premultiplied layer once."""

from math import ceil, floor

import cv2
import numpy as np

from clipflow.contracts.mesh_warp import MeshSample
from clipflow.rendering.smooth_mesh import smooth_mesh


def _inverse(x, y, b, c, d):
    """Solve p = b*u + c*v + d*u*v for the positive-Jacobian root."""
    a = b[0] * d[1] - b[1] * d[0]
    k = b[0] * c[1] - b[1] * c[0] - x * d[1] + y * d[0]
    f = x * c[1] - y * c[0]
    disc = k * k + 4 * a * f
    root = np.sqrt(np.maximum(0, disc))
    # Rationalize the root when subtracting two nearly equal values.
    u = np.divide(2 * f, k + root, out=np.zeros_like(root), where=k + root != 0)
    if a:
        u = np.where(k < 0, (root - k) / (2 * a), u)
    cx, cy = c[0] + d[0] * u, c[1] + d[1] * u
    norm = cx * cx + cy * cy
    v = np.divide((x - b[0] * u) * cx + (y - b[1] * u) * cy, norm, out=np.zeros_like(u), where=norm > 0)
    valid = (
        (k + 2 * a * u > 0)
        & (disc > 0)
        & (norm > 0)
        & (u >= -1e-9)
        & (u <= 1 + 1e-9)
        & (v >= -1e-9)
        & (v <= 1 + 1e-9)
    )
    return u, v, valid


def mesh_warp(image: np.ndarray, op: MeshSample) -> np.ndarray:
    """Sample normalized destinations at pixel centers with a fixed outer boundary."""
    if op.identity:
        return image
    if op.interpolation == "smooth":
        return smooth_mesh(image, op)
    h, w = image.shape[:2]
    nodes = np.asarray(op.nodes, np.float64)
    ny, nx = nodes.shape[0] - 1, nodes.shape[1] - 1
    mx = np.full((h, w), np.nan, np.float32)
    my = np.empty_like(mx)
    for j in range(ny):
        for i in range(nx):
            quad = nodes[j : j + 2, i : i + 2]
            a = quad[0, 0]
            b, c = quad[0, 1] - a, quad[1, 0] - a
            d = quad[1, 1] - a - b - c
            x0, y0 = quad.min(axis=(0, 1)) * (w, h)
            x1, y1 = quad.max(axis=(0, 1)) * (w, h)
            left, right = floor(x0), ceil(x1)
            x = (np.arange(left, right)[None, :] + 0.5) / w - a[0]
            for row in range(floor(y0), ceil(y1), 128):
                stop = min(row + 128, ceil(y1))
                y = (np.arange(row, stop)[:, None] + 0.5) / h - a[1]
                u, v, valid = _inverse(x, y, b, c, d)
                mx[row:stop, left:right][valid] = (i + u[valid]) * (w / nx) - 0.5
                my[row:stop, left:right][valid] = (j + v[valid]) * (h / ny) - 0.5
    if np.isnan(mx).any():
        raise ValueError("Mesh inversion left uncovered pixels.")
    return cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
