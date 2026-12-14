"""Invert a cubic interpolation of mesh displacements on a fixed canvas."""

import cv2
import numpy as np

from clipflow.contracts.mesh_warp import MeshSample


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
    h, w = image.shape[:2]
    nodes = np.asarray(op.nodes, np.float64)
    ny, nx = nodes.shape[0] - 1, nodes.shape[1] - 1
    sx, sy = w / nx, h / ny
    offsets = np.stack(
        (nodes[..., 0] * nx - np.arange(nx + 1), nodes[..., 1] * ny - np.arange(ny + 1)[:, None])
    )
    result = np.empty_like(image)
    x = (np.arange(w)[None, :] + 0.5) / sx
    for row in range(0, h, 96):
        stop = min(row + 96, h)
        y = (np.arange(row, stop)[:, None] + 0.5) / sy
        mx, my = _inverse_strip(offsets, x, y, sx, sy)
        result[row:stop] = cv2.remap(
            image,
            mx.astype(np.float32),
            my.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    return result
