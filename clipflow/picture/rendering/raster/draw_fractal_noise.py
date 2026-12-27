"""Evaluate seeded lattice noise without global RNG or frame history."""

from math import floor

import numpy as np

from clipflow.core.contracts.effects.fractal_noise import NoiseSample
from clipflow.picture.rendering.raster.fields import cached_field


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
    result = layer.copy()
    if yuv:
        result[..., 0] = 16 + 219 * field
        result[..., 1:3] = 128
    else:
        result[..., :3] = field[..., None]
    result[..., :3] *= layer[..., 3:]
    return result
