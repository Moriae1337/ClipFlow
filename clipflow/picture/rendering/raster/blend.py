"""Blend and merge premultiplied layers with shared coverage arithmetic."""

from typing import Literal

import numpy as np

from clipflow.core.contracts.effects.compositing import BlendMode
from clipflow.picture.rendering.raster.rows import ROWS, by_rows

BlendSpace = Literal["rgb", "bt601", "bt709"]
LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)  # BT.709 weights of red, green and blue.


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


def hex_color(value: str) -> np.ndarray:
    """Convert `#RRGGBB` to float32 RGB from 0 to 1."""
    return np.frombuffer(bytes.fromhex(value[1:]), dtype=np.uint8).astype(np.float32) / 255


def _matrix(space: BlendSpace) -> tuple[float, float]:
    if space == "bt601":
        return 0.299, 0.114
    if space == "bt709":
        return 0.2126, 0.0722
    raise ValueError(f"Unsupported blend space: {space}")


def color_coefficients(space: BlendSpace):
    """Round coefficients after computing each constant, as in the NumPy conversions."""
    if space == "rgb":
        return (np.float32(0),) * 5
    kr, kb = _matrix(space)
    return tuple(map(np.float32, (kr, 1 - kr - kb, kb, 2 * (1 - kr) / 224, 2 * (1 - kb) / 224)))


def straight_rgb(layer: np.ndarray, space: BlendSpace) -> np.ndarray:
    """Return straight RGB clipped to the unit range."""
    result = np.empty((*layer.shape[:-1], 3), layer.dtype)

    def convert(rows):
        result[rows] = _rgb_rows(layer[rows], space)

    by_rows(convert, len(layer), _band(layer))
    return result


def _band(pixels: np.ndarray) -> int:
    """Rows per band for a picture, or an equal number of pixels for a flat selection."""
    return ROWS if pixels.ndim > 2 else ROWS * 1920


def _rgb_rows(layer: np.ndarray, space: BlendSpace) -> np.ndarray:
    alpha = layer[..., 3:]
    if np.all(alpha == 1):
        color = layer[..., :3].copy()
    else:
        color = np.divide(layer[..., :3], alpha, out=np.zeros_like(layer[..., :3]), where=alpha > 0)
    if space != "rgb":
        kr, kb = _matrix(space)
        y = (color[..., 0] - 16) / 219
        r = y + (color[..., 2] - 128) * (2 * (1 - kr) / 224)
        b = y + (color[..., 1] - 128) * (2 * (1 - kb) / 224)
        g = (y - kr * r - kb * b) / (1 - kr - kb)
        color = np.stack((r, g, b), axis=-1)
    return np.clip(color, 0, 1, out=color)


def encode_rgb(rgb: np.ndarray, space: BlendSpace) -> np.ndarray:
    if space == "rgb":
        return rgb
    result = np.empty_like(rgb)

    def convert(rows):
        result[rows] = _encode_rows(rgb[rows], space)

    by_rows(convert, len(rgb), _band(rgb))
    return result


def _encode_rows(rgb: np.ndarray, space: BlendSpace) -> np.ndarray:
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
        # Transparent columns cannot affect a premultiplied overlay.
        columns = slice(None)
        if not top[:, 0, 3].any() or not top[:, -1, 3].any():
            active = np.flatnonzero(top[..., 3].any(axis=0))
            columns = slice(active[0], active[-1] + 1)
            base, top = base[:, columns], top[:, columns]
        mixed = _blend(straight_rgb(base, space), straight_rgb(top, space), mode)
        target = encode_rgb(mixed, space) * top[..., 3:]
        result[rows, columns, :3] += (target - top[..., :3]) * (strength * base[..., 3:])
    return result


def apply_matte(image: np.ndarray, coverage: np.ndarray, strength: float) -> np.ndarray:
    """Scale premultiplied color and alpha by a validated H×W coverage field."""
    factor = (1 - strength) + strength * coverage.astype(np.float32, copy=False)
    return image * factor[..., None]


def merge_layer(
    output: np.ndarray,
    layer: np.ndarray,
    *,
    blend_mode: BlendMode = "normal",
    strength: float = 1.0,
    space: BlendSpace = "rgb",
) -> None:
    """Merge a validated premultiplied layer into a separate writable accumulator.

    Args:
        output: Modified in place. Must not share storage with the source.
        strength: Blend mix in [0, 1], independent of source opacity.
    """
    if blend_mode != "normal" and strength:
        layer = blend_source(output, layer, blend_mode, strength, space)
    # Filtered transition layers can exceed unit alpha by a rounding error.
    output *= 1 - np.minimum(layer[..., 3:], 1)
    output += layer
    np.minimum(output[..., 3], 1, out=output[..., 3])
