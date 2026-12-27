"""Stylize encoded SDR layers while preserving input coverage."""

from math import cos, radians, sin, tau

import cv2
import numpy as np

from clipflow.core.contracts.effects.stylization import StyleSample
from clipflow.picture.rendering.raster.blend import LUMA, BlendSpace, encode_rgb, hex_color, straight_rgb
from clipflow.picture.rendering.raster.blurs import soften
from clipflow.picture.rendering.raster.rows import by_rows


def _relief(rgb, alpha, sigma):
    """Normalize visible neighbors before taking a signed Sobel derivative."""
    if sigma > 0:
        # Even opaque coverage needs normalization before cartoon palette rounding.
        opaque = np.all(alpha == 1)
        weighted = cv2.GaussianBlur(rgb if opaque else rgb * alpha, (0, 0), sigma)
        coverage = cv2.GaussianBlur(alpha[..., 0], (0, 0), sigma)[..., None]
        if opaque:
            rgb = np.divide(weighted, coverage, out=weighted)
        else:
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
    rgb = straight_rgb(layer, space)
    rgb[alpha[..., 0] == 0] = 0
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
        soft, gx, gy = _relief(rgb, alpha, p["smooth"] * min(h, w))
        if op.kind == "emboss":
            relief = (gx * cos(angle) + gy * sin(angle)) * p["depth"]
            result = np.clip(0.5 + (rgb - 0.5) * p["color_mix"] + relief[..., None], 0, 1)
        else:
            edge = np.clip((np.hypot(gx, gy) - p["threshold"]) * p["gain"], 0, 1)[..., None]
            if op.kind == "find_edges":
                result = np.broadcast_to(1 - edge if op.invert else edge, rgb.shape)
            elif op.kind == "edge_glow":
                emission = edge[..., 0] * alpha[..., 0]
                if not emission.any():
                    return layer
                halo = soften(emission, p["radius"] * min(h, w))
                tint = hex_color(op.tint)
                light = -np.expm1(-(0.5 * emission + halo) * p["intensity"])
                result = rgb + (1 - rgb) * light[..., None] * tint
            elif op.kind == "cartoon":
                levels = round(p["levels"]) - 1
                ink = hex_color(op.tint)
                result = np.empty_like(soft)

                def paint(band):
                    flat = np.rint(soft[band] * levels) / levels
                    result[band] = flat + (ink - flat) * edge[band] * p["ink"]

                by_rows(paint, h)
            else:
                raise ValueError("Unknown style operation.")
    painted = encode_rgb(result, space)
    if not np.all(alpha == 1):
        painted = painted * alpha
    return cv2.merge((painted, alpha))
