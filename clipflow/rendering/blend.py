"""Blend straight encoded RGB only where two premultiplied layers overlap."""

from typing import Literal

import numpy as np

from clipflow.contracts.compositing import BlendMode

BlendSpace = Literal["rgb", "bt601", "bt709"]


def _blend(base: np.ndarray, top: np.ndarray, mode: BlendMode) -> np.ndarray:
    if mode == "screen":
        return base + top - base * top
    if mode == "add":
        return np.minimum(base + top, 1)
    if mode == "multiply":
        return base * top
    if mode == "overlay":
        return np.where(base <= 0.5, 2 * base * top, 1 - 2 * (1 - base) * (1 - top))
    if mode == "soft_light":
        d = np.where(base <= 0.25, ((16 * base - 12) * base + 4) * base, np.sqrt(base))
        return np.where(
            top <= 0.5,
            base - (1 - 2 * top) * base * (1 - base),
            base + (2 * top - 1) * (d - base),
        )
    if mode == "difference":
        return np.abs(base - top)
    if mode == "lighten":
        return np.maximum(base, top)
    if mode == "darken":
        return np.minimum(base, top)
    raise ValueError(f"Unsupported blend mode: {mode}")


def _matrix(space: BlendSpace) -> tuple[float, float]:
    if space == "bt601":
        return 0.299, 0.114
    if space == "bt709":
        return 0.2126, 0.0722
    raise ValueError(f"Unsupported blend space: {space}")


def _rgb(layer: np.ndarray, space: BlendSpace) -> np.ndarray:
    alpha = layer[..., 3:]
    color = np.divide(layer[..., :3], alpha, out=np.zeros_like(layer[..., :3]), where=alpha > 0)
    if space != "rgb":
        kr, kb = _matrix(space)
        y = (color[..., 0] - 16) / 219
        r = y + (color[..., 2] - 128) * (2 * (1 - kr) / 224)
        b = y + (color[..., 1] - 128) * (2 * (1 - kb) / 224)
        g = (y - kr * r - kb * b) / (1 - kr - kb)
        color = np.stack((r, g, b), axis=-1)
    return np.clip(color, 0, 1, out=color)


def _encode(rgb: np.ndarray, space: BlendSpace) -> np.ndarray:
    if space == "rgb":
        return rgb
    kr, kb = _matrix(space)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = kr * r + (1 - kr - kb) * g + kb * b
    return np.stack(
        (16 + 219 * y, 128 + 112 * (b - y) / (1 - kb), 128 + 112 * (r - y) / (1 - kr)),
        axis=-1,
    )


def blend_source(
    backdrop: np.ndarray, source: np.ndarray, mode: BlendMode, strength: float, space: BlendSpace
) -> np.ndarray:
    """Replace only the overlap contribution before standard source-over compositing."""
    result = source.copy()
    for start in range(0, source.shape[0], 128):
        rows = slice(start, start + 128)
        base, top = backdrop[rows], source[rows]
        if not base[..., 3].any() or not top[..., 3].any():
            continue
        mixed = _blend(_rgb(base, space), _rgb(top, space), mode)
        target = _encode(mixed, space) * top[..., 3:]
        result[rows, :, :3] += (target - top[..., :3]) * (strength * base[..., 3:])
    return result
