"""Evaluate editable SDR effects on presentation frames before video encoding."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from clipflow.core.contracts.animation import DEFAULT_GRADIENT, Animation, Effect
from clipflow.core.contracts.effects.blur import (
    BlurSample,
    DirectionalBlurSample,
    SharpenSample,
    ZoomBlurSample,
)
from clipflow.core.contracts.effects.lights import LIGHT_CONTROLS, LightSample
from clipflow.core.contracts.effects.transform import Transform2D
from clipflow.picture.rendering.grade import PrimaryGrade, SelectiveColor, apply_selective, map_rgb
from clipflow.picture.rendering.raster.stack_cpu import apply_sample, mask_coverage


def _process(image: np.ndarray, effect: Effect, p: dict, frame: int) -> np.ndarray:
    h, w = image.shape[:2]
    kind: Any = effect.kind
    sample: Any
    if kind in LIGHT_CONTROLS:
        sample = LightSample(kind, p, 1.0, effect.tint)
    elif kind == "transform":
        sample = Transform2D(**p).sample(0, width=w, height=h)
    elif kind == "blur":
        sigma = p["sigma"] * min(h, w)
        sample = BlurSample(sigma, sigma, 0)
    elif kind == "opacity":
        sample = float(p["value"])
    elif kind == "directional_blur":
        sample = DirectionalBlurSample(**p)
    elif kind == "zoom_blur":
        sample = ZoomBlurSample(**p)
    elif kind == "sharpen":
        sample = SharpenSample(**p)
    else:
        return _rgb_only(image, effect, p, frame)
    return apply_sample(image, sample, frame=frame, scope=id(effect))


def _rgb_only(image: np.ndarray, effect: Effect, p: dict, frame: int) -> np.ndarray:
    h, w = image.shape[:2]
    kind = effect.kind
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
    if kind == "invert":
        return 1 - image
    if kind == "hue":
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hsv[..., 0] = (hsv[..., 0] + p["degrees"]) % 360
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if kind == "posterize":
        steps = round(p["levels"]) - 1
        return np.rint(image * steps) / steps
    if kind == "grain":
        random = np.random.default_rng([43 if effect.seed is None else effect.seed, frame])
        size = (max(1, round(w / p["size"])), max(1, round(h / p["size"])))
        noise = random.standard_normal(size[::-1], dtype=np.float32)
        return image + cv2.resize(noise, (w, h))[..., None] * p["amount"]
    if kind == "pixelate":
        size = (max(1, round(w / p["size"])), max(1, round(h / p["size"])))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    raise ValueError(f"No SDR renderer for {kind}.")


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
        h, w = image.shape[:2]
        mask = effect.mask.sample(row["progress"], width=w, height=h)
        weight = weight * mask_coverage(mask, w, h, preview=True)[..., None]
    if coverage is not None:
        weight = weight * coverage[..., None]
    return image + (processed - image) * weight


def animates(plan: Animation, frame: int) -> bool:
    """Tell whether any effect changes this frame."""
    return any(row and row["mix"] for row in (effect.sample(frame, plan.frames) for effect in plan.effects))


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
