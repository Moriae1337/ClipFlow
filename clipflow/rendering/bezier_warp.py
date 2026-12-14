"""Resample a cubic Coons patch on a premultiplied layer."""

import cv2
import numpy as np

from clipflow.contracts.bezier_warp import BezierWarpSample, Pair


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
    h, w = image.shape[:2]
    result = np.empty_like(image)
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
            raise ValueError("Bézier warp inverse did not converge.")
        mx, my = np.broadcast_arrays(u * w - 0.5, v * h - 0.5)
        result[row:stop] = cv2.remap(
            image,
            mx.astype(np.float32),
            my.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
    return result
