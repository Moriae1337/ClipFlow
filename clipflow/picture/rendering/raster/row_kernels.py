"""Fuse color conversion and per-pixel work in CPU bands without fast-math rounding."""

from typing import Literal, TypedDict

import numpy as np
from numba import njit

F = np.float32


class _KernelOptions(TypedDict):
    nogil: bool
    cache: bool
    error_model: Literal["numpy"]


_OPTIONS = _KernelOptions(nogil=True, cache=True, error_model="numpy")


@njit(**_OPTIONS)
def _clip(x):
    return min(max(x, F(0)), F(1))


@njit(**_OPTIONS)
def _decode(pixel, matrix):
    kr, kg, kb, red, blue = matrix
    if not kr:
        return _clip(pixel[0]), _clip(pixel[1]), _clip(pixel[2])
    y = (pixel[0] - F(16)) / F(219)
    r = y + (pixel[2] - F(128)) * red
    b = y + (pixel[1] - F(128)) * blue
    return _clip(r), _clip((y - kr * r - kb * b) / kg), _clip(b)


@njit(**_OPTIONS)
def _write(dest, r, g, b, matrix):
    kr, kg, kb, _, _ = matrix
    if kr:
        y = kr * r + kg * g + kb * b
        dest[0] = F(16) + F(219) * y
        dest[1] = F(128) + F(112) * (b - y) / (F(1) - kb)
        dest[2] = F(128) + F(112) * (r - y) / (F(1) - kr)
    else:
        dest[0], dest[1], dest[2] = r, g, b
    dest[3] = F(1)


@njit(**_OPTIONS)
def decode(layer, rgb, matrix):
    for y in range(len(layer)):
        for x in range(layer.shape[1]):
            r, g, b = _decode(layer[y, x], matrix)
            rgb[y, x, 0], rgb[y, x, 1], rgb[y, x, 2] = r, g, b


@njit(**_OPTIONS)
def grid(layer, out, field, color):
    for y in range(len(layer)):
        for x in range(layer.shape[1]):
            alpha = layer[y, x, 3]
            for c in range(3):
                base = layer[y, x, c]
                out[y, x, c] = base + (color[c] * alpha - base) * field[y, x]
            out[y, x, 3] = alpha


@njit(**_OPTIONS)
def leaks(layer, out, active, light, offset, matrix):
    for y in range(len(layer)):
        for x in range(layer.shape[1]):
            if active[y, x]:
                r, g, b = _decode(layer[y, x], matrix)
                r += (F(1) - r) * light[offset, 0]
                g += (F(1) - g) * light[offset, 1]
                b += (F(1) - b) * light[offset, 2]
                _write(out[y, x], r, g, b, matrix)
                offset += 1


@njit(**_OPTIONS)
def sort_runs(rgb, luma, out, threshold, mix, keep, invert, matrix):
    """Sort only contiguous eligible runs. Keep untouched pixels in their original encoding."""
    width = rgb.shape[1]
    order = np.empty(width, np.int64)
    for y in range(len(rgb)):
        row = luma[y]
        keys = -row if invert else row
        start = 0
        while start < width:
            if row[start] < threshold:
                start += 1
                continue
            end = start + 1
            while end < width and row[end] >= threshold:
                end += 1
            if end - start > 32:
                order[start:end] = start + np.argsort(keys[start:end], kind="mergesort")
            else:
                # Short runs are common. Stable insertion avoids allocating a sort per run.
                for i in range(start, end):
                    j = i
                    while j > start and keys[order[j - 1]] > keys[i]:
                        order[j] = order[j - 1]
                        j -= 1
                    order[j] = i
            for x in range(start, end):
                target = order[x]
                if target != x:
                    a, b = rgb[y, x], rgb[y, target]
                    _write(
                        out[y, x],
                        a[0] * keep + b[0] * mix,
                        a[1] * keep + b[1] * mix,
                        a[2] * keep + b[2] * mix,
                        matrix,
                    )
            start = end


CARTOON, GLOW, EDGES, EMBOSS = range(4)


@njit(**_OPTIONS)
def paint(rgb, strength, out, mode, tint, levels, amount, matrix):
    """Write the final palette, glow or relief directly into the opaque output."""
    for y in range(len(rgb)):
        for x in range(rgb.shape[1]):
            r, g, b = rgb[y, x]
            s = strength[y, x]
            if mode == CARTOON:
                r, g, b = (
                    np.rint(r * levels) / levels,
                    np.rint(g * levels) / levels,
                    np.rint(b * levels) / levels,
                )
                r += (tint[0] - r) * s * amount
                g += (tint[1] - g) * s * amount
                b += (tint[2] - b) * s * amount
            elif mode == GLOW:
                r += (F(1) - r) * s * tint[0]
                g += (F(1) - g) * s * tint[1]
                b += (F(1) - b) * s * tint[2]
            elif mode == EDGES:
                r = g = b = s
            else:
                r = _clip(F(0.5) + (r - F(0.5)) * amount + s)
                g = _clip(F(0.5) + (g - F(0.5)) * amount + s)
                b = _clip(F(0.5) + (b - F(0.5)) * amount + s)
            _write(out[y, x], r, g, b, matrix)


@njit(**_OPTIONS)
def unpack(luma, u, v, out):
    """Replicate each chroma sample over its 2x2 block while converting to float."""
    for y in range(len(luma)):
        for x in range(luma.shape[1]):
            out[y, x, 0] = luma[y, x]
            out[y, x, 1] = u[y // 2, x // 2]
            out[y, x, 2] = v[y // 2, x // 2]
            out[y, x, 3] = F(1)
