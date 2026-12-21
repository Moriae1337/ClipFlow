"""Composite prepared visual layers on the composition's output frame clock."""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional, Protocol

import numpy as np

from clipflow.contracts.compositing import LayerMatte, sample_strength
from clipflow.contracts.composition import Composition
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.layer import LayerGrade, VisualLayer
from clipflow.contracts.layer_mask import LayerMask
from clipflow.rendering.despill import apply_despill
from clipflow.rendering.grade import PrimaryGrade, map_rgb
from clipflow.rendering.layer_merge import apply_matte, merge_layer


def _grade(image: np.ndarray, grade: LayerGrade) -> None:
    """Correct straight SDR RGB in a private adjustment buffer and preserve coverage."""
    alpha = image[..., 3:]
    rgb = image[..., :3]
    straight = np.divide(rgb, alpha, out=np.zeros_like(rgb), where=alpha > 0)
    primary = PrimaryGrade(grade.exposure, grade.contrast, grade.saturation)
    corrected = map_rgb(straight.reshape(-1, 3), None, 0, curves=grade.curves, primary=primary)
    rgb[:] = corrected.reshape(rgb.shape) * alpha


def opaque_grade(composition: Composition, frame: int) -> Optional[LayerGrade]:
    """Identify a pointwise grade that does not require alpha or other layers."""
    layers = composition.active_layers(frame)
    if len(layers) != 2:
        return None
    base, adjustment = layers
    if base.id != "base" or base.adjustment or not adjustment.adjustment or adjustment.grade is None:
        return None
    for layer in layers:
        if (layer.children or layer.effects.effects or layer.mask or layer.include_mask or layer.exclude_mask
                or layer.despill or layer.track_matte or layer.matte_only or layer.blend_mode != "normal"
                or layer.opacity.sample((frame - layer.start_frame) / layer.duration_frames) != 1):
            return None
    return adjustment.grade


def grade_opaque_base(rgb: np.ndarray, composition: Composition, frame: int) -> Optional[np.ndarray]:
    """Grade a plain opaque base directly, falling back for layers that need RGBA."""
    grade = opaque_grade(composition, frame)
    if grade is None or rgb.dtype != np.float32 or rgb.shape != (composition.height, composition.width, 3):
        return None
    return _apply_grade(rgb, grade)


def _apply_grade(rgb: np.ndarray, grade: LayerGrade) -> np.ndarray:
    primary = PrimaryGrade(grade.exposure, grade.contrast, grade.saturation)
    result = np.empty_like(rgb)
    # Tile the pointwise transform to keep temporary arrays small. Match the
    # float32 adjustment buffer and subtraction order of the general compositor.
    for top in range(0, len(rgb), 16):
        tile = rgb[top:top + 16]
        corrected = map_rgb(tile.reshape(-1, 3), None, 0, curves=grade.curves, primary=primary)
        result[top:top + 16] = tile + (corrected.reshape(tile.shape).astype(np.float32, copy=False) - tile)
    if not np.isfinite(result).all() or not np.isfinite(rgb).all():
        raise ValueError("Expected finite layer pixels with alpha in [0, 1].")
    return result


def rgb24_lookup(plan: Composition, start: int, count: int):
    """Build one exact 48 MiB RGB table for a long run of the same opaque grade.

    :returns: A byte processor or None. Ineligible frames return None for normal compositing.
    """
    # Amortize the 2**24-color setup over at least eight times as many input pixels.
    pixels = plan.width * plan.height
    threshold = 8 * (1 << 24)
    if count * pixels < threshold:
        return None
    grade = opaque_grade(plan, start)
    if grade is None or not grade.exposure:
        return None
    eligible = bytearray(opaque_grade(plan, start + i) == grade for i in range(count))
    if sum(eligible) * pixels < threshold:
        return None
    table = np.empty((1 << 24, 3), dtype=np.uint8)
    # Evaluate every possible input once with the same float math and rounding as export.
    colors = np.empty((256, 256, 3), dtype=np.float32)
    axis = np.arange(256, dtype=np.float32) / 255
    colors[..., 1] = axis[:, None]
    colors[..., 2] = axis
    for red in range(256):
        colors[..., 0] = axis[red]
        result = _apply_grade(colors, grade)
        table[red << 16:(red + 1) << 16] = np.rint(result * 255).clip(0, 255).reshape(-1, 3)

    def process(data: bytes, offset: int) -> Optional[bytes]:
        if not eligible[offset]:
            return None
        rgb = np.frombuffer(data, np.uint8).reshape(pixels, 3)
        index = rgb[:, 0].astype(np.intp)
        index <<= 8
        index |= rgb[:, 1]
        index <<= 8
        index |= rgb[:, 2]
        return table.take(index, axis=0, mode="clip").tobytes()

    return process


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


def _matte_coverage(image: np.ndarray, matte: LayerMatte) -> np.ndarray:
    """Read premultiplied luma or alpha with the requested polarity."""
    signal = image[..., 3]
    if matte.mode.startswith("luma"):
        # RGB already includes alpha. Multiplying by alpha again darkens soft edges.
        signal = np.clip(image[..., 0] * 0.2126 + image[..., 1] * 0.7152 + image[..., 2] * 0.0722, 0, 1)
    if matte.mode.endswith("_inverted"):
        signal = 1 - signal
    return signal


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
    :param render_stack: Apply effects after layer masks and before canvas masks.
    """
    layers = composition.active_layers(frame)
    shape = (composition.height, composition.width, 4)
    output = None
    active = {layer.id: layer for layer in layers}
    referenced = {layer.track_matte.layer_id for layer in layers if layer.track_matte}
    cache: dict[str, np.ndarray | None] = {}

    def mask_at(ref: LayerMask, layer: VisualLayer) -> np.ndarray | None:
        if read_mask is None:
            raise ValueError(f"Missing mask reader for {ref.mask_id}.")
        if ref.time_space == "source":
            source_reader = getattr(read_mask, "at_source", None)
            if source_reader is None:
                raise ValueError("Source-time masks require a source frame reader.")
            return source_reader(ref, frame, layer)
        return read_mask(ref, frame)

    def apply_layer_despill(
        layer: VisualLayer,
        local: int,
        image: np.ndarray,
        coverage: np.ndarray | None,
        matte_signal: np.ndarray | None = None,
        strength: float = 0.0,
    ) -> np.ndarray:
        spill = layer.despill
        if spill is not None:
            amount = sample_strength(spill.strength, local / layer.duration_frames)
            if amount:
                protection = None
                ref = spill.protection_mask
                if ref is not None:
                    raw = mask_at(ref, layer)
                    if raw is not None:
                        protection = _coverage(raw, shape[:2], ref.invert)
                # A layer fade must not turn the opaque interior into an edge.
                alpha = image[..., 3]
                if spill.scope == "edge":
                    if coverage is not None:
                        alpha = alpha * coverage
                    if matte_signal is not None:
                        alpha = apply_matte(alpha[..., None], matte_signal, strength)[..., 0]
                    elif strength:
                        alpha = alpha * (1 - strength)
                image = apply_despill(
                    image, spill, strength=amount, object_alpha=alpha, protection=protection
                )
        return image

    def prepare(layer: VisualLayer) -> np.ndarray | None:
        local = frame - layer.start_frame
        opacity = layer.opacity.sample(local / layer.duration_frames)
        coverage = None
        if layer.mask is not None:
            raw = mask_at(layer.mask, layer)
            if raw is None:
                return None
            coverage = _coverage(raw, shape[:2], layer.mask.invert)
        for correction, subtract in ((layer.include_mask, False), (layer.exclude_mask, True)):
            if correction is None:
                continue
            raw = mask_at(correction, layer)
            if raw is None:
                continue
            signal = _coverage(raw, shape[:2], correction.invert)
            if subtract:
                coverage = np.clip((1.0 if coverage is None else coverage) - signal, 0, 1)
            elif coverage is not None:
                coverage = np.maximum(coverage, signal)
        if not opacity:
            return np.zeros(shape, dtype=np.float32) if layer.id in referenced else None
        if layer.children:
            child = composition.model_copy(update={"layers": layer.children})
            image = render_composition_frame(child, frame, read_source, read_mask, render_stack=render_stack)
        elif layer.adjustment:
            if output is None or (not layer.effects.effects and layer.grade is None):
                return None
            image = output.copy()
            if layer.grade is not None:
                _grade(image, layer.grade)
        else:
            image = read_source(layer, local)
        _check_image(image, shape)
        if layer.mask_space == "layer":
            image = apply_layer_despill(layer, local, image, coverage)
            if coverage is not None:
                image = image * coverage[..., None]
                coverage = None
        if layer.effects.effects:
            if render_stack is None:
                raise ValueError(f"Missing effect stack renderer for {layer.id}.")
            image = render_stack(image, layer.effects, local, frame_count=layer.duration_frames)
            _check_image(image, shape)
        matte_signal = None
        strength = 0.0
        if layer.track_matte is not None:
            matte = layer.track_matte
            strength = sample_strength(matte.strength, local / layer.duration_frames)
            if strength:
                source = cache.get(matte.layer_id)
                # An inactive track has no coverage, including for inverted mattes.
                if source is None:
                    if strength == 1:
                        return None
                else:
                    matte_signal = _matte_coverage(source, matte)

        if layer.mask_space == "canvas":
            image = apply_layer_despill(layer, local, image, coverage, matte_signal, strength)

        if layer.adjustment:
            weight = opacity if coverage is None else opacity * coverage[..., None]
            if matte_signal is not None:
                weight = weight * (1 - strength + strength * matte_signal[..., None])
            elif strength:
                weight = weight * (1 - strength)
            return output + (image - output) * weight

        # Preserve the original multiplication order, including at fractional opacity.
        if coverage is not None:
            image = image * (opacity * coverage)[..., None]
        elif opacity != 1:
            image = image * opacity
        if matte_signal is not None:
            image = apply_matte(image, matte_signal, strength)
        elif strength:
            image = image * (1 - strength)
        return image

    for layer in layers:
        if layer.matte_only:
            continue
        # Evaluate only requested dependencies, independently of the display order.
        pending = []
        current = layer
        while current.track_matte and current.track_matte.layer_id not in cache:
            progress = (frame - current.start_frame) / current.duration_frames
            if not sample_strength(current.track_matte.strength, progress):
                break
            dependency = active.get(current.track_matte.layer_id)
            if dependency is None:
                break
            # A caller can bypass Composition validation via model_copy(update=...).
            if len(pending) >= len(active):
                raise ValueError("Cycle in layer mattes.")
            pending.append(dependency)
            current = dependency
        for dependency in reversed(pending):
            cache[dependency.id] = prepare(dependency)
        if layer.adjustment:
            adjusted = prepare(layer)
            if adjusted is not None:
                output = adjusted
            continue
        if layer.id in cache:
            image = cache[layer.id]
        else:
            image = prepare(layer)
            if layer.id in referenced:
                cache[layer.id] = image
        if image is None:
            continue
        strength = 1.0
        if layer.blend_mode != "normal":
            progress = (frame - layer.start_frame) / layer.duration_frames
            strength = sample_strength(layer.blend_strength, progress)
        if output is None:
            # No backdrop contributes to the first visible layer, even in a blend mode.
            output = image.copy()
        else:
            merge_layer(output, image, blend_mode=layer.blend_mode, strength=strength)
    return np.zeros(shape, dtype=np.float32) if output is None else output
