"""Resample a premultiplied layer through editable meshes and curved patches."""

from math import ceil, floor

import cv2
import numpy as np

from clipflow.core.contracts.effects.warps import BezierWarpSample, MeshSample, Pair
from clipflow.picture.rendering.raster.fields import cached_field


def _blend(a: Pair, b: Pair, t: np.ndarray, s: np.ndarray, k: int):
    p, q = a[0][k], a[1][k]
    r, z = b[0][k], b[1][k]
    if not (p or q or r or z):
        return 0.0
    return 3 * t * (1 - t) * ((1 - t) * (p + (r - p) * s) + t * (q + (z - q) * s))


def bezier_warp(image: np.ndarray, op: BezierWarpSample) -> np.ndarray:
    """Invert the bounded displacement field in strips and fade uncovered pixels."""
    if not any(x or y for pair in (op.top, op.bottom, op.left, op.right) for x, y in pair):
        return image
    maps = _bezier_warp_maps(*image.shape[:2], op)
    return cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


@cached_field
def _bezier_warp_maps(h: int, w: int, op: BezierWarpSample):
    maps = np.empty((2, h, w), np.float32)
    x = (np.arange(w, dtype=np.float64)[None, :] + 0.5) / w
    for row in range(0, h, 128):
        stop = min(row + 128, h)
        y = (np.arange(row, stop, dtype=np.float64)[:, None] + 0.5) / h
        u, v = x, y
        for _ in range(96):
            a, b = np.clip(u, 0, 1), np.clip(v, 0, 1)
            nu = x - _blend(op.top, op.bottom, a, b, 0) - _blend(op.left, op.right, b, a, 0)
            nv = y - _blend(op.top, op.bottom, a, b, 1) - _blend(op.left, op.right, b, a, 1)
            delta = max(np.max(np.abs(nu - u)), np.max(np.abs(nv - v)))
            u, v = nu, nv
            if delta * max(h, w) < 0.0001:
                break
        else:
            raise ValueError("BГ©zier warp inverse did not converge.")
        mx, my = np.broadcast_arrays(u * w - 0.5, v * h - 0.5)
        maps[0, row:stop], maps[1, row:stop] = mx, my
    return maps


def _axis(t, count):
    z = np.clip(t, 0, count)
    i = np.minimum(z.astype(np.intp), count - 1)
    f = z - i
    return i, f * f * (3 - 2 * f), 6 * f * (1 - f)


def _component(grid, horizontal, vertical):
    i, a, da = horizontal
    j, b, db = vertical
    p = grid[j, i]
    h = grid[j, i + 1] - p
    k = grid[j + 1, i] - p
    cross = grid[j + 1, i + 1] - p - h - k
    return p + h * a + k * b + cross * a * b, (h + cross * b) * da, (k + cross * a) * db


def _inverse_strip(offsets, x, y, sx, sy):
    """Solve the forward map in grid units using its analytic Jacobian."""
    ny, nx = offsets.shape[1] - 1, offsets.shape[2] - 1
    u, v = np.broadcast_arrays(x, y)
    for _ in range(24):
        horizontal = _axis(u, nx)
        vertical = _axis(v, ny)

        dx, xx, xy = _component(offsets[0], horizontal, vertical)
        dy, yx, yy = _component(offsets[1], horizontal, vertical)
        rx, ry = u + dx - x, v + dy - y
        if max(np.max(np.abs(rx)) * sx, np.max(np.abs(ry)) * sy) < 1e-5:
            return u * sx - 0.5, v * sy - 0.5
        xx += 1
        yy += 1
        det = xx * yy - xy * yx
        du, dv = (yy * rx - xy * ry) / det, (xx * ry - yx * rx) / det
        # Limit jumps across cells when the local Jacobian is nearly singular.
        scale = np.maximum(1, 2 * np.maximum(np.abs(du), np.abs(dv)))
        u = np.clip(u - du / scale, 0, nx)
        v = np.clip(v - dv / scale, 0, ny)
    raise ValueError("Smooth mesh inversion did not converge. Reduce the node offsets.")


def smooth_mesh(image: np.ndarray, op: MeshSample) -> np.ndarray:
    """Interpolate offsets with zero normal derivative at each cell boundary."""
    maps = _smooth_mesh_maps(*image.shape[:2], op)
    return cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@cached_field
def _smooth_mesh_maps(h: int, w: int, op: MeshSample):
    nodes = np.asarray(op.nodes, np.float64)
    ny, nx = nodes.shape[0] - 1, nodes.shape[1] - 1
    sx, sy = w / nx, h / ny
    offsets = np.stack(
        (nodes[..., 0] * nx - np.arange(nx + 1), nodes[..., 1] * ny - np.arange(ny + 1)[:, None])
    )
    maps = np.empty((2, h, w), np.float32)
    x = (np.arange(w)[None, :] + 0.5) / sx
    for row in range(0, h, 96):
        stop = min(row + 96, h)
        y = (np.arange(row, stop)[:, None] + 0.5) / sy
        mx, my = _inverse_strip(offsets, x, y, sx, sy)
        maps[0, row:stop], maps[1, row:stop] = mx, my
    return maps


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
    maps = _mesh_warp_maps(*image.shape[:2], op)
    return cv2.remap(image, *maps, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


@cached_field
def _mesh_warp_maps(h: int, w: int, op: MeshSample):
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
    return mx, my
