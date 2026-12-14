"""Stylize encoded SDR layers while preserving input coverage."""

from math import cos, radians, sin, tau

import cv2
import numpy as np

from clipflow.contracts.stylization import StyleSample
from clipflow.rendering.blend import BlendSpace, _encode, _rgb
from clipflow.rendering.sharpen import soften


def _relief(rgb, alpha, sigma):
    """Normalize visible neighbors before taking a signed Sobel derivative."""
    if sigma > 0:
        weighted = cv2.GaussianBlur(rgb * alpha, (0, 0), sigma)
        coverage = cv2.GaussianBlur(alpha[..., 0], (0, 0), sigma)[..., None]
        rgb = np.divide(weighted, coverage, out=np.zeros_like(rgb), where=coverage > 0)
    luma = rgb @ np.float32([0.2126, 0.7152, 0.0722])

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
    for start in range(0, len(src), 64):
        block = src[start : start + 64]
        rgb = _rgb(block, space)
        luma = rgb @ np.float32([0.2126, 0.7152, 0.0722])
        active = (block[..., 3] > 0) & (luma >= op.params["threshold"])
        # Inactive pixels need their own group, distinct from both adjacent runs.
        groups = 2 * np.cumsum(~active, axis=1) + active
        order = np.lexsort((-luma if op.invert else luma, groups), axis=1)
        rows, cols = np.nonzero(order != np.arange(block.shape[1]))
        dest = out[start : start + 64, :, :3]
        sorted_rgb = rgb[rows, order[rows, cols]]
        mixed = rgb[rows, cols] * (1 - mix) + sorted_rgb * mix
        dest[rows, cols] = _encode(mixed, space) * block[rows, cols, 3:]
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
    rgb = _rgb(layer, space)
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
                tint = np.frombuffer(bytes.fromhex(op.tint[1:]), np.uint8).astype(np.float32) / 255
                light = -np.expm1(-(0.5 * emission + halo) * p["intensity"])
                result = rgb + (1 - rgb) * light[..., None] * tint
            elif op.kind == "cartoon":
                levels = round(p["levels"]) - 1
                flat = np.rint(soft * levels) / levels
                ink = np.frombuffer(bytes.fromhex(op.tint[1:]), dtype=np.uint8).astype(np.float32) / 255
                result = flat + (ink - flat) * edge * p["ink"]
            else:
                raise ValueError("Unknown style operation.")
    return np.concatenate((_encode(result, space) * alpha, alpha), axis=2)
