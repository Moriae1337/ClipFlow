"""Composite prepared visual layers on the composition's output frame clock."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np

from clipflow.contracts.composition import Composition
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.layer import LayerMask, VisualLayer


class StackRenderer(Protocol):
    """Process premultiplied pixels on the layer-local clock."""

    def __call__(
        self, image: np.ndarray, stack: EffectStack, frame: int, /, *, frame_count: int
    ) -> np.ndarray: ...


def _check_image(image: np.ndarray, shape: tuple[int, int, int]) -> None:
    if not isinstance(image, np.ndarray) or image.dtype != np.float32 or image.shape != shape:
        raise ValueError("Expected a canvas-sized float32 RGBA layer.")
    alpha = image[..., 3]
    if not np.isfinite(image).all() or alpha.min() < 0 or alpha.max() > 1:
        raise ValueError("Expected finite layer pixels with alpha in [0, 1].")


def _coverage(mask: np.ndarray, shape: tuple[int, int], invert: bool) -> np.ndarray:
    if not isinstance(mask, np.ndarray) or mask.shape != shape:
        raise ValueError("Expected a canvas-sized mask.")
    if mask.dtype == np.uint8:
        mask = mask.astype(np.float32) / 255
    elif mask.dtype != np.float32 or not (mask.min() >= 0 and mask.max() <= 1):
        raise ValueError("Expected uint8 or normalized float32 mask coverage.")
    return 1 - mask if invert else mask


def render_composition_frame(
    composition: Composition,
    frame: int,
    read_source: Callable[[VisualLayer, int], np.ndarray],
    read_mask: Callable[[LayerMask, int], np.ndarray | None] | None = None,
    *,
    render_stack: StackRenderer | None = None,
) -> np.ndarray:
    """Return a new premultiplied float32 RGBA frame in bottom-to-top order.

    :param read_source: Supply fitted premultiplied RGBA at the layer-local frame,
        accounting for the source in-point and composition rate.
    :param read_mask: Supply uninverted canvas coverage at the absolute frame.
        Return None only outside a known track and raise for missing assets.
    :param render_stack: Required for nonempty effect stacks, before masking.
    """
    layers = composition.active_layers(frame)
    shape = (composition.height, composition.width, 4)
    output = np.zeros(shape, dtype=np.float32)
    for layer in layers:
        local = frame - layer.start_frame
        opacity = layer.opacity.sample(local / layer.duration_frames)
        coverage = None
        if layer.mask is not None:
            if read_mask is None:
                raise ValueError(f"Missing mask reader for {layer.mask.mask_id}.")
            raw = read_mask(layer.mask, frame)
            if raw is None:
                continue
            coverage = _coverage(raw, shape[:2], layer.mask.invert)
        if not opacity:
            continue
        image = read_source(layer, local)
        _check_image(image, shape)
        if layer.effects.effects:
            if render_stack is None:
                raise ValueError(f"Missing effect stack renderer for {layer.id}.")
            image = render_stack(image, layer.effects, local, frame_count=layer.duration_frames)
            _check_image(image, shape)
        # Scale premultiplied color and alpha together, leaving borrowed frames untouched.
        if coverage is not None:
            image = image * (opacity * coverage)[..., None]
        elif opacity != 1:
            image = image * opacity
        output *= 1 - image[..., 3:]
        output += image
    return output
