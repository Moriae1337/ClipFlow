"""Stylize encoded SDR layers while preserving input coverage."""

from math import ceil, cos, radians, sin, tau

import cv2
import numpy as np

from clipflow.core.contracts.effects.stylization import StyleSample
from clipflow.picture.rendering.raster.blend import (
    LUMA,
    BlendSpace,
    color_coefficients,
    encode_rgb,
    hex_color,
    straight_rgb,
)
from clipflow.picture.rendering.raster.blurs import soften
from clipflow.picture.rendering.raster.fields import cached_field
from clipflow.picture.rendering.raster.rows import by_rows, compiled_rows


@cached_field
def _opaque_coverage(h, w, sigma):
    """Keep OpenCV's exact normalization for palette values on a rounding boundary."""
    field = cv2.GaussianBlur(np.ones((h, w), np.float32), (0, 0), sigma)
    return np.asarray(field[0, 0]) if field.min() == field.max() else field


def _decode(layer, kernels, matrix):
    rgb = np.empty((*layer.shape[:2], 3), np.float32)
    by_rows(lambda s: kernels.decode(layer[s], rgb[s], matrix), len(layer))
    return rgb


def _gaussian(image, sigma, coverage=None):
    """Include the full float Gaussian radius at each band boundary."""
    h = len(image)
    radius = ceil(4 * sigma) + 1
    out = np.empty_like(image)

    if coverage is not None and coverage.ndim == 0 and coverage == 1:
        coverage = None

    def blur(s):
        start = max(0, s.start - radius)
        blurred = cv2.GaussianBlur(image[start:s.stop + radius], (0, 0), sigma)
        center = blurred[s.start - start:s.stop - start]
        if coverage is None:
            out[s] = center
        else:
            np.divide(center, coverage if coverage.ndim == 0 else coverage[s, :, None], out=out[s])

    by_rows(blur, h, max(64, 2 * radius))
    return out


def _relief(rgb, alpha, sigma, opaque):
    """Normalize visible neighbors before taking a signed Sobel derivative."""
    if sigma > 0:
        # Even opaque coverage needs normalization before cartoon palette rounding.
        if opaque:
            rgb = _gaussian(rgb, sigma, _opaque_coverage(*alpha.shape[:2], sigma))
        else:
            weighted = cv2.GaussianBlur(rgb * alpha, (0, 0), sigma)
            coverage = cv2.GaussianBlur(alpha[..., 0], (0, 0), sigma)[..., None]
            rgb = np.divide(weighted, coverage, out=np.zeros_like(rgb), where=coverage > 0)
    luma = rgb @ LUMA

    def derivative(dx, dy):
        return cv2.Sobel(luma, cv2.CV_32F, dx, dy, scale=0.25, borderType=cv2.BORDER_REPLICATE)

    return rgb, derivative(1, 0), derivative(0, 1)


def _pixel_sort(layer: np.ndarray, op: StyleSample, space: BlendSpace) -> np.ndarray:
    """Sort independent runs in bounded batches, preserving ties and barriers."""
    mix = op.params["mix"]
    if not mix:
        return layer
    src = layer if op.axis == "x" else layer.swapaxes(0, 1)
    out = src.copy()
    if (kernels := compiled_rows(src)) and np.all(src[..., 3] == 1):
        matrix = color_coefficients(space)
        rgb = _decode(np.ascontiguousarray(src), kernels, matrix)
        # Use the same dot product as the reference so equal-luma ties stay stable.
        luma = rgb @ LUMA
        threshold = np.float32(op.params["threshold"])

        def runs(s):
            kernels.sort_runs(rgb[s], luma[s], out[s], threshold, np.float32(mix), np.float32(1 - mix), op.invert, matrix)

        by_rows(runs, len(src))
        return out if op.axis == "x" else out.swapaxes(0, 1)

    def sort(band):
        block = src[band]
        rgb = straight_rgb(block, space)
        luma = rgb @ LUMA
        active = (block[..., 3] > 0) & (luma >= op.params["threshold"])
        # Inactive pixels need their own group, distinct from both adjacent runs.
        groups = 2 * np.cumsum(~active, axis=1) + active
        order = np.lexsort((-luma if op.invert else luma, groups), axis=1)
        rows, cols = np.nonzero(order != np.arange(block.shape[1]))
        dest = out[band, :, :3]
        sorted_rgb = rgb[rows, order[rows, cols]]
        mixed = rgb[rows, cols] * (1 - mix) + sorted_rgb * mix
        dest[rows, cols] = encode_rgb(mixed, space) * block[rows, cols, 3:]

    by_rows(sort, len(src), 64)
    return out if op.axis == "x" else out.swapaxes(0, 1)


def stylize(layer: np.ndarray, op: StyleSample, space: BlendSpace) -> np.ndarray:
    """Evaluate one deterministic spatial operation without temporal state."""
    p = op.params
    if op.kind == "pixel_sort":
        return _pixel_sort(layer, op, space)
    if op.kind in ("scanlines", "edge_glow") and not p["intensity"]:
        return layer
    if op.kind == "chromatic_blur" and not any(p.values()):
        return layer
    h, w = layer.shape[:2]
    alpha = layer[..., 3:]
    kernels = compiled_rows(layer) if op.kind not in ("chromatic_blur", "scanlines") else None
    opaque = np.all(alpha == 1)
    if kernels is not None and opaque:
        matrix = color_coefficients(space)
        rgb = _decode(layer, kernels, matrix)
    else:
        rgb = straight_rgb(layer, space)
        rgb[alpha[..., 0] == 0] = 0

    def finish(base, strength, mode, amount=0, levels=0):
        out = np.empty_like(layer)
        tint = hex_color(op.tint)
        args = mode, tint, np.float32(levels), np.float32(amount), matrix
        by_rows(lambda s: kernels.paint(base[s], strength[s], out[s], *args), h)
        return out

    angle = radians(p.get("angle_deg", 0) % 360)
    if op.kind == "chromatic_blur":
        result = rgb.copy()
        for index, name in enumerate(("red", "green", "blue")):
            sigma = p[name] * min(h, w)
            if sigma >= 0.1:
                pair = np.stack((rgb[..., index] * alpha[..., 0], alpha[..., 0]), axis=-1)
                blurred = soften(pair, sigma)
                np.divide(blurred[..., 0], blurred[..., 1], out=result[..., index], where=blurred[..., 1] > 0)
    elif op.kind == "scanlines":
        x = (np.arange(w)[None, :] + 0.5 - w / 2) * -sin(angle)
        y = (np.arange(h)[:, None] + 0.5 - h / 2) * cos(angle)
        cycle = (x + y) / p["period"] - p["phase"] % 1
        shade = (0.5 + 0.5 * np.cos(tau * cycle)).astype(np.float32)
        result = rgb * (1 - p["intensity"] * shade[..., None])
    else:
        soft, gx, gy = _relief(rgb, alpha, p["smooth"] * min(h, w), opaque)
        if op.kind == "emboss":
            relief = (gx * cos(angle) + gy * sin(angle)) * p["depth"]
            if kernels is not None and opaque:
                return finish(rgb, relief, kernels.EMBOSS, p["color_mix"])
            result = np.clip(0.5 + (rgb - 0.5) * p["color_mix"] + relief[..., None], 0, 1)
        else:
            edge = np.empty_like(gx)

            def edges(s):
                strength = (np.hypot(gx[s], gy[s]) - p["threshold"]) * p["gain"]
                np.clip(strength, 0, 1, out=edge[s])

            by_rows(edges, h, 64)
            if op.kind == "find_edges":
                shade = 1 - edge if op.invert else edge
                if kernels is not None and opaque:
                    return finish(rgb, shade, kernels.EDGES)
                result = np.broadcast_to(shade[..., None], rgb.shape)
            elif op.kind == "edge_glow":
                emission = edge if opaque else edge * alpha[..., 0]
                if not emission.any():
                    return layer
                radius = p["radius"] * min(h, w)
                halo = _gaussian(emission, radius) if 0.1 <= radius <= 12 else soften(emission, radius)
                light = np.empty_like(emission)

                def glow(s):
                    light[s] = -np.expm1(-(0.5 * emission[s] + halo[s]) * p["intensity"])

                by_rows(glow, h, 64)
                if kernels is not None and opaque:
                    return finish(rgb, light, kernels.GLOW)
                result = rgb + (1 - rgb) * light[..., None] * hex_color(op.tint)
            elif op.kind == "cartoon":
                levels = round(p["levels"]) - 1
                if kernels is not None and opaque:
                    return finish(soft, edge, kernels.CARTOON, p["ink"], levels)
                ink = hex_color(op.tint)
                result = np.empty_like(soft)

                def paint(band):
                    flat = np.rint(soft[band] * levels) / levels
                    result[band] = flat + (ink - flat) * edge[band, :, None] * p["ink"]

                by_rows(paint, h)
            else:
                raise ValueError("Unknown style operation.")
    painted = encode_rgb(result, space)
    if not opaque:
        painted = painted * alpha
    return cv2.merge((painted, alpha))
