"""Light looks on SDR pixels: glows, leaks, rays, sweeps, flares and wraps."""

from math import cos, exp, radians, sin
from typing import Any, Callable, Optional

import cv2
import numpy as np

from clipflow.core.contracts.effects.lights import (
    FlareSample,
    LeakSample,
    LightSample,
    RaySample,
    SweepSample,
)
from clipflow.picture.rendering.grade import Bloom
from clipflow.picture.rendering.raster.blend import (
    LUMA,
    BlendSpace,
    color_coefficients,
    encode_rgb,
    hex_color,
    straight_rgb,
)
from clipflow.picture.rendering.raster.blurs import offset, soften
from clipflow.picture.rendering.raster.draw_generators import noise_field
from clipflow.picture.rendering.raster.fields import cached_field
from clipflow.picture.rendering.raster.rows import by_rows, compiled_rows


def process_light(image: np.ndarray, kind: str, p: dict[str, float], tint: Optional[str]) -> np.ndarray:
    """Return an unmixed effect on straight encoded SDR RGB."""
    result = np.empty(image.shape, np.float32)
    painter = _painter(image, kind, p, tint)

    def paint(rows):
        result[rows] = painter(rows)

    by_rows(paint, len(image))
    return result


def _painter(image: np.ndarray, kind: str, p: dict[str, float], tint: Optional[str]) -> Callable[[slice], np.ndarray]:
    """Prepare whole-frame fields such as a halo, then return the effect for one band of rows at a time."""
    h, w = image.shape[:2]
    side = min(h, w)
    if kind == "flash":
        color = np.frombuffer(bytes.fromhex((tint or "#FFFFFF")[1:]), dtype=np.uint8)
        return lambda rows: np.broadcast_to(color.astype(np.float32) / 255, image[rows].shape)
    if kind == "glow":
        color = hex_color(tint or "#FFFFFF")
        # The halo has one color, so blur its strength alone and tint it afterwards.
        strength = np.empty((h, w), np.float32)

        def select(rows):
            strength[rows] = _hue_weight(image[rows], p)

        by_rows(select, h)
        glow = soften(strength, p["radius"] * side)
        return lambda rows: image[rows] + (1 - image[rows]) * (glow[rows][..., None] * color) * p["intensity"]
    if kind in ("bloom", "halation"):
        tint = tint or ("#FF541F" if kind == "halation" else "#FFFFFF")
        args: dict[str, Any] = {**p, "tint": tint, "radius": 1}
        highlights = Bloom(**args).highlights
        emission = np.empty(image.shape, np.float32)

        def emit(rows):
            band = image[rows]
            emission[rows] = highlights(band.reshape(-1, 3)).reshape(band.shape)

        by_rows(emit, h)
        halo = soften(emission, p["radius"] * side)
        if kind == "halation":
            # Suppress the hot core to leave a warm fringe along bright boundaries.
            halo = np.maximum(halo - emission, 0)
        return lambda rows: image[rows] + (1 - image[rows]) * halo[rows] * p["intensity"]
    if kind == "vignette":
        x = (np.arange(w, dtype=np.float32) + 0.5) / w - p["center_x"]
        y = (np.arange(h, dtype=np.float32)[:, None] + 0.5) / h - p["center_y"]

        def shade(rows):
            t = np.clip((2 * np.hypot(x, y[rows]) - p["radius"]) / p["feather"], 0, 1)
            return image[rows] * (1 - p["intensity"] * t * t * (3 - 2 * t))[..., None]

        return shade
    if kind == "rgb_split":
        x, y = p["offset_x"] * w, p["offset_y"] * h
        red, blue = offset(image[..., 0], x, y), offset(image[..., 2], -x, -y)
        return lambda rows: np.stack((red[rows], image[rows][..., 1], blue[rows]), axis=2)
    raise ValueError(f"Unknown light effect: {kind}")


def _hue_weight(rgb: np.ndarray, p: dict[str, float]) -> np.ndarray:
    """Select a hue range as `grade.ColorMask` does, in float32 and without a slow modulo."""
    red, green, blue = cv2.split(rgb)
    chroma = np.maximum(np.maximum(red, green), blue) - np.minimum(np.minimum(red, green), blue)
    distance = np.abs(cv2.extractChannel(cv2.cvtColor(rgb, cv2.COLOR_RGB2HLS), 0) - p["hue"] % 360)
    distance = np.minimum(distance, 360 - distance)
    near = np.clip((p["hue_radius"] + p["feather"] - distance) / p["feather"], 0, 1)
    vivid = np.clip((chroma - p["min_chroma"]) / min(0.08, 1 - p["min_chroma"]), 0, 1)
    return near * near * (3 - 2 * near) * (vivid * vivid * (3 - 2 * vivid))


def light_layer(layer: np.ndarray, op: LightSample, space: BlendSpace) -> np.ndarray:
    """Retain input coverage and exclude hidden RGB from neighboring samples."""
    if not op.mix or not op.params.get("intensity", 1):
        return layer
    if op.kind == "rgb_split" and not (op.params["offset_x"] or op.params["offset_y"]):
        return layer
    alpha = layer[..., 3:]
    if not alpha.any():
        return layer
    rgb = straight_rgb(layer, space)
    if not alpha.all():
        rgb[alpha[..., 0] == 0] = 0
    painter = _painter(rgb, op.kind, op.params, op.tint)
    result = np.empty_like(layer)

    def paint(rows):
        source = rgb[rows]
        mixed = source + (np.clip(painter(rows), 0, 1) - source) * op.mix
        result[rows, :, :3] = encode_rgb(mixed, space) * alpha[rows]
        result[rows, :, 3] = layer[rows, :, 3]

    by_rows(paint, len(layer))
    return result


def light_leaks(layer: np.ndarray, op: LeakSample, space: BlendSpace) -> np.ndarray:
    """Measure distance from the entering edge and modulate local reach with noise."""
    if not op.intensity or not op.reach or op.tint == op.edge_tint == "#000000":
        return layer
    h, w = layer.shape[:2]
    active, light, starts = _leak_field(op, w, h)
    if not len(light):
        return layer
    if (kernels := compiled_rows(layer)) and np.all(layer[..., 3] == 1):
        out = layer.copy()
        matrix = color_coefficients(space)
        by_rows(lambda s: kernels.leaks(layer[s], out[s], active[s], light, int(starts[s.start]), matrix), h)
        return out
    pixels = layer[active]
    visible = pixels[:, 3] > 0
    if not visible.any():
        return layer
    rgb = straight_rgb(pixels, space)
    lit = rgb + (1 - rgb) * light
    painted = encode_rgb(lit, space) * pixels[:, 3:]
    painted[~visible] = pixels[~visible, :3]
    out = layer.copy()
    out[active, :3] = painted
    return out


@cached_field
def _leak_field(op: LeakSample, w: int, h: int):
    angle = radians(op.angle_deg % 360)
    nx, ny = round(cos(angle), 15), round(sin(angle), 15)
    span = abs(nx) * w + abs(ny) * h
    x = (np.arange(w, dtype=np.float32) + 0.5 - w / 2) * nx
    y = (np.arange(h, dtype=np.float32) + 0.5 - h / 2) * ny
    distance = 0.5 + (x + y[:, None]) / span
    reach: Any = op.reach
    if op.texture:
        field = noise_field(op.noise, w, h)
        reach = reach * (1 + op.texture * 1.8 * (field - 0.5))
    active = distance < reach
    depth = 1 - distance[active] / (reach[active] if op.texture else reach)
    weight = op.intensity
    if op.softness:
        t = np.minimum(depth / op.softness, 1)
        weight = (op.intensity * t * t * (3 - 2 * t))[:, None]
    base = hex_color(op.tint)
    color = base + (hex_color(op.edge_tint) - base) * depth[:, None] ** 3
    # The light field stores active pixels only, in scan order.
    counts = np.count_nonzero(active, axis=1)
    return active, -np.expm1(-color * weight), np.cumsum(counts) - counts


def light_rays(layer: np.ndarray, op: RaySample, space: BlendSpace) -> np.ndarray:
    """Spread a scalar emission field and screen its tint under the original coverage."""
    if not op.intensity or not op.length:
        return layer
    h, w = layer.shape[:2]
    alpha = layer[..., 3]
    rgb = straight_rgb(layer, space)
    luma = rgb @ LUMA
    emission = np.clip((luma - op.threshold) / (1 - op.threshold), 0, 1) * alpha
    if not emission.any():
        return layer
    total = np.zeros_like(alpha)
    samples = 48
    for i in range(samples):
        t = (i + 0.5) / samples
        shift = t * op.length
        matrix = np.array([[1 - shift, 0, shift * op.x_px], [0, 1 - shift, shift * op.y_px]])
        field = cv2.warpAffine(
            emission,
            matrix,
            (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        total += field * exp(-op.decay * t)
    strength = np.minimum(total * (op.intensity / samples), 1)
    tint = hex_color(op.tint)
    out = np.empty_like(layer)

    def paint(rows):
        source = rgb[rows]
        out[rows, :, :3] = encode_rgb(source + (1 - source) * strength[rows][..., None] * tint, space) * alpha[rows][..., None]
        out[rows, :, 3] = alpha[rows]

    by_rows(paint, h)
    return out


def sweep_gain(op: SweepSample, distance: np.ndarray) -> np.ndarray:
    """Smooth the falloff inside a feathered light band."""
    half = op.width_px / 2
    t = np.clip((half - distance) / (half * op.softness), 0, 1).astype(np.float32)
    return t * t * (3 - 2 * t)


def light_sweep(layer: np.ndarray, op: SweepSample, space: BlendSpace) -> np.ndarray:
    """Preserve alpha and copy pixels outside the finite band without color conversion."""
    if not op.intensity or not op.width_px or op.tint == "#000000":
        return layer
    h, w = layer.shape[:2]
    distance = sweep_distance(op, w, h)
    half = op.width_px / 2
    inside = (distance < half) & (layer[..., 3] > 0)
    if not inside.any():
        return layer
    strength: float | np.ndarray = op.intensity
    if op.softness:
        strength = (sweep_gain(op, distance[inside]) * op.intensity)[:, None]
    pixels = layer[inside]
    rgb = straight_rgb(pixels, space)
    tint = hex_color(op.tint)
    lit = rgb + (1 - rgb) * strength * tint
    result = layer.copy()
    result[inside, :3] = encode_rgb(lit, space) * pixels[:, 3:]
    return result


@cached_field
def sweep_distance(op: SweepSample, w: int, h: int) -> np.ndarray:
    angle = radians(op.angle_deg % 360)
    nx, ny = round(cos(angle), 15), round(sin(angle), 15)
    span = abs(nx) * w + abs(ny) * h
    x = (np.arange(w) + 0.5 - w / 2) * nx
    y = (np.arange(h) + 0.5 - h / 2) * ny
    return np.abs(x + y[:, None] - (op.position - 0.5) * span)


def light_wrap(
    background: np.ndarray, foreground: np.ndarray, radius: float, intensity: float, space: BlendSpace
) -> np.ndarray:
    """Spread only uncovered background light, preserving foreground coverage."""
    sigma = radius * min(foreground.shape[:2])
    if sigma < 0.1 or not intensity:
        return foreground
    alpha = foreground[..., 3:]
    visible = background[..., 3:] * (1 - np.minimum(1, alpha))
    if not visible.any() or not alpha.any():
        return foreground
    light = soften(straight_rgb(background, space) * visible, sigma)
    active = (alpha[..., 0] > 0) & (light.max(axis=2) > 0)
    if not active.any():
        return foreground
    color = straight_rgb(foreground[active], space)
    lit = color + (1 - color) * np.minimum(1, light[active] * intensity)
    result = foreground.copy()
    result[active, :3] = encode_rgb(lit, space) * alpha[active]
    return result


def _profile(distance: np.ndarray) -> np.ndarray:
    """Fade smoothly from one at zero to zero at unit distance."""
    t = np.maximum(1 - np.abs(distance), 0)
    return t * t * (3 - 2 * t)


def lens_flare(layer: np.ndarray, op: FlareSample, space: BlendSpace) -> np.ndarray:
    """Screen a core, annular halo, reflected ghost and horizontal streak."""
    if not op.intensity or not op.radius_px or op.tint == "#000000":
        return layer
    h, w = layer.shape[:2]
    gain = _flare_gain(op, w, h)
    active = (gain > 0) & (layer[..., 3] > 0)
    if not active.any():
        return layer
    pixels = layer[active]
    rgb = straight_rgb(pixels, space)
    tint = hex_color(op.tint)
    light = -np.expm1(-gain[active, None] * op.intensity * tint)
    out = layer.copy()
    out[active, :3] = encode_rgb(rgb + (1 - rgb) * light, space) * pixels[:, 3:]
    return out


@cached_field
def _flare_gain(op: FlareSample, w: int, h: int) -> np.ndarray:
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    dx, dy = x - op.x_px, y - op.y_px
    radius = max(op.radius_px, 1e-6)
    gain = np.zeros((h, w), dtype=np.float32)
    if op.core or op.halo:
        r = np.hypot(dx, dy) / radius
        if op.core:
            gain += op.core * (_profile(r * 6) + 0.5 * _profile(r))
        if op.halo:
            gain += op.halo * _profile((r - 1) * 7)
    if op.ghost:
        cx, cy = (w - 1) / 2, (h - 1) / 2
        gx = cx + (cx - op.x_px) * op.ghost_distance
        gy = cy + (cy - op.y_px) * op.ghost_distance
        d = np.hypot(x - gx, y - gy) / radius
        gain += op.ghost * (0.5 * _profile(d * 1.6) + _profile((d - 0.47) * 14))
    if op.streak and op.length_px:
        gain += op.streak * _profile(dx / max(op.length_px, 1e-6)) * _profile(dy / max(0.5, radius * 0.065))
    return gain
