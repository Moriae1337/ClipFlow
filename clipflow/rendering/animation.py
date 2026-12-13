"""Evaluate editable SDR effects on presentation frames before video encoding."""

from __future__ import annotations

import cv2
import numpy as np

from clipflow.animation.model import DEFAULT_GRADIENT, Animation, Effect
from clipflow.contracts.transform import Transform2D
from clipflow.rendering.bloom import Bloom
from clipflow.rendering.glow import Glow
from clipflow.rendering.grade import PrimaryGrade, map_rgb
from clipflow.rendering.selective import SelectiveColor, apply_selective


def _offset(channel: np.ndarray, x: float, y: float) -> np.ndarray:
    h, w = channel.shape[:2]
    return cv2.warpAffine(channel, np.float32([[1, 0, x], [0, 1, y]]), (w, h), borderMode=cv2.BORDER_REFLECT_101)


def _soften(image: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < .1:
        return image
    # Keep broad halos affordable on high resolution footage.
    h, w = image.shape[:2]
    if sigma > 12:
        size = (max(1, round(w * 12 / sigma)), max(1, round(h * 12 / sigma)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        soft = cv2.GaussianBlur(small, (0, 0), sigma * size[0] / w, sigmaY=sigma * size[1] / h)
        return cv2.resize(soft, (w, h))
    return cv2.GaussianBlur(image, (0, 0), sigma)


def _process(image: np.ndarray, effect: Effect, p: dict, frame: int) -> np.ndarray:
    h, w = image.shape[:2]
    side = min(h, w)
    kind = effect.kind
    if kind == "opacity":
        return image * p["value"]
    if kind == "grade":
        return PrimaryGrade(**p).apply(image.reshape(-1, 3)).reshape(image.shape).astype(np.float32)
    if kind == "look":
        gradient = effect.gradient or (None if effect.curves else DEFAULT_GRADIENT)
        mapped = map_rgb(image.reshape(-1, 3), gradient, p["gradient_mix"], effect.curves)
        return mapped.reshape(image.shape).astype(np.float32)
    if kind == "selective":
        pixels = image.reshape(-1, 3)
        rule = SelectiveColor(**{**p, "hue": p["hue"] % 360})
        return apply_selective(pixels, pixels, [rule]).reshape(image.shape)
    if kind == "transform":
        op = Transform2D(**p).sample(0, width=w, height=h)
        matrix = cv2.getRotationMatrix2D((op.anchor_x_px - .5, op.anchor_y_px - .5), -op.rotation_deg, op.scale)
        matrix[:, 2] += (op.offset_x_px, op.offset_y_px)
        return cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    if kind == "invert":
        return 1 - image
    if kind == "flash":
        color = np.frombuffer(bytes.fromhex((effect.tint or "#FFFFFF")[1:]), dtype=np.uint8)
        return np.broadcast_to(color.astype(np.float32) / 255, image.shape)
    if kind == "hue":
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0] + p["degrees"]) % 360
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if kind in ("bloom", "glow", "halation"):
        tint = effect.tint or ("#FF541F" if kind == "halation" else "#FFFFFF")
        args = {**p, "tint": tint, "radius": 1}
        colors = image.reshape(-1, 3)
        if kind != "glow":
            emission = Bloom(**args).highlights(colors)
        else:
            args["hue"] %= 360
            emission = Glow(**args).emission(colors)
        halo = _soften(emission.reshape(image.shape).astype(np.float32), p["radius"] * side)
        if kind == "halation":
            # Suppress the hot core to leave a warm fringe along bright boundaries.
            halo = np.maximum(halo - emission.reshape(image.shape).astype(np.float32), 0)
        return image + (1 - image) * halo * p["intensity"]
    if kind == "blur":
        return _soften(image, p["sigma"] * side)
    if kind == "posterize":
        steps = round(p["levels"]) - 1
        return np.rint(image * steps) / steps
    if kind in ("directional_blur", "zoom_blur"):
        if not p.get("length", p.get("amount")):
            return image
        total = np.zeros_like(image)
        samples = 13
        for t in np.linspace(-.5, .5, samples):
            if kind == "directional_blur":
                theta = np.deg2rad(p["angle_deg"])
                d = t * p["length"] * side
                total += _offset(image, np.cos(theta) * d, np.sin(theta) * d)
            else:
                center = (p["center_x"] * w - .5, p["center_y"] * h - .5)
                matrix = cv2.getRotationMatrix2D(center, 0, 1 + p["amount"] * (t + .5))
                total += cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REFLECT_101)
        return total / samples
    if kind == "vignette":
        x = (np.arange(w, dtype=np.float32) + .5) / w - p["center_x"]
        y = (np.arange(h, dtype=np.float32)[:, None] + .5) / h - p["center_y"]
        t = np.clip((2 * np.hypot(x, y) - p["radius"]) / p["feather"], 0, 1)
        return image * (1 - p["intensity"] * t * t * (3 - 2 * t))[..., None]
    if kind == "rgb_split":
        x, y = p["offset_x"] * w, p["offset_y"] * h
        return np.stack((_offset(image[..., 0], x, y), image[..., 1], _offset(image[..., 2], -x, -y)), axis=2)
    if kind == "grain":
        random = np.random.default_rng([43 if effect.seed is None else effect.seed, frame])
        size = (max(1, round(w / p["size"])), max(1, round(h / p["size"])))
        noise = random.standard_normal(size[::-1], dtype=np.float32)
        return image + cv2.resize(noise, (w, h))[..., None] * p["amount"]
    if kind == "sharpen":
        return image + (image - _soften(image, p["radius"] * side)) * p["amount"]
    if kind == "pixelate":
        size = (max(1, round(w / p["size"])), max(1, round(h / p["size"])))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    raise ValueError(f"No SDR renderer for {kind}.")


def _mask(effect: Effect, progress: float, width: int, height: int) -> np.ndarray:
    """Rasterize the shared geometric mask in canvas space at pixel centers."""
    m = effect.mask.sample(progress, width=width, height=height)
    x = np.arange(width, dtype=float) + .5 - m.x_px
    y = np.arange(height, dtype=float)[:, None] + .5 - m.y_px
    angle = np.deg2rad(m.angle_deg % 360)
    c, s = np.round([np.cos(angle), np.sin(angle)], 15)
    a = c * x + s * y
    b = -s * x + c * y
    if m.shape == "linear":
        d = -a
    elif not m.width_px or not m.height_px:
        return np.full((height, width, 1), float(m.invert), dtype=np.float32)
    elif m.shape == "ellipse":
        d = (.5 - np.hypot(a / m.width_px, b / m.height_px)) * min(m.width_px, m.height_px)
    else:
        d = np.minimum(m.width_px / 2 - abs(a), m.height_px / 2 - abs(b))
    if m.feather_px:
        t = np.clip(.5 + d / m.feather_px, 0, 1)
        weight = t * t * (3 - 2 * t)
    else:
        weight = d >= 0
    return (1 - weight if m.invert else weight).astype(np.float32)[..., None]


def apply_timed_effect(
    image: np.ndarray, effect: Effect, row: dict, frame: int, *,
    tracked_masks: dict[str, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Mix one active operation at its own progress on straight RGB."""
    coverage = None
    if effect.mask_ref is not None:
        ref = effect.mask_ref
        if tracked_masks is None or ref.track_id not in tracked_masks:
            raise ValueError(f"Missing mask track: {ref.track_id}")
        mask_frame = tracked_masks[ref.track_id]
        # Outside the interval even an inverted track contributes nothing.
        if mask_frame is None:
            return image
        if mask_frame.dtype != np.uint8 or mask_frame.shape != image.shape[:2]:
            raise ValueError("Expected a matching uint8 mask frame.")
        coverage = mask_frame.astype(np.float32) / 255.0
        if ref.invert:
            coverage = 1.0 - coverage
    processed = np.clip(_process(image, effect, row["params"], frame), 0, 1)
    weight = row["mix"]
    if effect.mask:
        weight = weight * _mask(effect, row["progress"], image.shape[1], image.shape[0])
    if coverage is not None:
        weight = weight * coverage[..., None]
    return image + (processed - image) * weight


def apply_animation(
    image: np.ndarray, plan: Animation, frame: int, *,
    tracked_masks: dict[str, np.ndarray | None] | None = None,
) -> np.ndarray:
    """Process normalized float RGB in order, previewing opacity over black."""
    if image.dtype != np.float32 or image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a nonempty float32 RGB frame.")
    if type(frame) is not int or not 0 <= frame < plan.frames:
        raise ValueError("Frame outside animation.")
    for effect in plan.effects:
        row = effect.sample(frame, plan.frames)
        if not row or not row["mix"]:
            continue
        image = apply_timed_effect(image, effect, row, frame, tracked_masks=tracked_masks)
    return image
