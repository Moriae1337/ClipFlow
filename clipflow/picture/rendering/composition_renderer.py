"""Composite prepared visual layers on the composition's output frame clock."""

from __future__ import annotations

from collections.abc import Callable
from typing import Optional, Protocol

import numpy as np

from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.effects.compositing import LayerMask, LayerMatte, sample_strength
from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.layer import LayerGrade, VisualLayer
from clipflow.picture.rendering.grade import PrimaryGrade, map_rgb
from clipflow.picture.rendering.raster.blend import apply_matte, merge_layer
from clipflow.picture.rendering.raster.matte import apply_despill


def _grade(image: np.ndarray, grade: LayerGrade) -> None:
    """Correct straight SDR RGB in a private adjustment buffer and preserve coverage."""
    primary = PrimaryGrade(grade.exposure, grade.contrast, grade.saturation)
    # The transform is pointwise. Small tiles stay in the CPU cache.
    for top in range(0, len(image), 16):
        alpha = image[top:top + 16, :, 3:]
        rgb = image[top:top + 16, :, :3]
        straight = np.divide(rgb, alpha, out=np.zeros_like(rgb), where=alpha > 0)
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

    Returns:
        A byte processor or None. Ineligible frames return None for normal compositing.
    """
    # Amortize the 2**24-color setup over at least eight times as many input pixels.
    pixels = plan.width * plan.height
    threshold = 8 * (1 << 24)
    if count * pixels < threshold:
        return None
    grades = [opaque_grade(plan, start + i) for i in range(count)]
    grade = next((item for item in grades if item is not None), None)
    # Contrast alone is as fast to compute as to look up. A grade with curves and saturation
    # but no exposure skipped the table, and the final export took 366 s.
    if grade is None or not (grade.exposure or grade.curves or grade.saturation != 1):
        return None
    eligible = bytearray(item == grade for item in grades)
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


def mask_coverage(mask: np.ndarray, shape: tuple[int, int], invert: bool) -> np.ndarray:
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


def mask_at(read_mask, ref: LayerMask, frame: int, layer: VisualLayer) -> np.ndarray | None:
    if read_mask is None:
        raise ValueError(f"Missing mask reader for {ref.mask_id}.")
    if ref.time_space == "source":
        source_reader = getattr(read_mask, "at_source", None)
        if source_reader is None:
            raise ValueError("Source-time masks require a source frame reader.")
        return source_reader(ref, frame, layer)
    return read_mask(ref, frame)


def layer_coverage(
    layer: VisualLayer, frame: int, shape: tuple[int, int], read_mask
) -> tuple[bool, np.ndarray | None]:
    """Combine the layer's masks into canvas coverage.

    Returns:
        Whether the main mask exists at this frame, and float32 coverage or `None` without masks.
    """
    coverage = None
    if layer.mask is not None:
        raw = mask_at(read_mask, layer.mask, frame, layer)
        if raw is None:
            return False, None
        coverage = mask_coverage(raw, shape, layer.mask.invert)
    for correction, subtract in ((layer.include_mask, False), (layer.exclude_mask, True)):
        if correction is None:
            continue
        raw = mask_at(read_mask, correction, frame, layer)
        if raw is None:
            continue
        signal = mask_coverage(raw, shape, correction.invert)
        if subtract:
            coverage = np.clip((1.0 if coverage is None else coverage) - signal, 0, 1)
        elif coverage is not None:
            coverage = np.maximum(coverage, signal)
    return True, coverage


def render_composition_frame(
    composition: Composition,
    frame: int,
    read_source: Callable[[VisualLayer, int], np.ndarray],
    read_mask: Callable[[LayerMask, int], np.ndarray | None] | None = None,
    *,
    render_stack: StackRenderer | None = None,
) -> np.ndarray:
    """Return a new premultiplied float32 RGBA frame in bottom-to-top order.

    Args:
        read_source: Supply fitted premultiplied RGBA at the layer-local frame, accounting for the source
            in-point and composition rate.
        read_mask: Supply uninverted canvas coverage at the absolute frame. Return None only outside a known
            track and raise for missing assets.
        render_stack: Apply effects after layer masks and before canvas masks.
    """
    return _FrameComposer(composition, frame, read_source, read_mask, render_stack).run()


class _FrameComposer:
    """Draw one frame: stack the active layers, preparing the mattes that they depend on first.

    Attributes:
        output: The picture so far, or `None` before the first visible layer.
        cache: Prepared layers that serve as mattes; `None` marks one that shows nothing here.
    """

    def __init__(self, composition: Composition, frame: int, read_source, read_mask, render_stack):
        self.composition, self.frame = composition, frame
        self.read_source, self.read_mask, self.render_stack = read_source, read_mask, render_stack
        self.layers = composition.active_layers(frame)
        self.shape = (composition.height, composition.width, 4)
        self.active = {layer.id: layer for layer in self.layers}
        self.referenced = {layer.track_matte.layer_id for layer in self.layers if layer.track_matte}
        self.output: Optional[np.ndarray] = None
        self.cache: dict[str, Optional[np.ndarray]] = {}

    def run(self) -> np.ndarray:
        for layer in self.layers:
            if layer.matte_only:
                continue
            self._prepare_mattes(layer)
            if layer.adjustment:
                adjusted = self._prepare(layer)
                if adjusted is not None:
                    self.output = adjusted
                continue
            if layer.id in self.cache:
                image = self.cache[layer.id]
            else:
                image = self._prepare(layer)
                if layer.id in self.referenced:
                    self.cache[layer.id] = image
            if image is not None:
                self._merge(layer, image)
        return np.zeros(self.shape, dtype=np.float32) if self.output is None else self.output

    def _progress(self, layer: VisualLayer) -> float:
        return (self.frame - layer.start_frame) / layer.duration_frames

    def _prepare_mattes(self, layer: VisualLayer):
        """Evaluate only requested dependencies, independently of the display order."""
        pending: list[VisualLayer] = []
        current = layer
        while current.track_matte and current.track_matte.layer_id not in self.cache:
            if not sample_strength(current.track_matte.strength, self._progress(current)):
                break
            dependency = self.active.get(current.track_matte.layer_id)
            if dependency is None:
                break
            # A caller can bypass Composition validation via model_copy(update=...).
            if len(pending) >= len(self.active):
                raise ValueError("Cycle in layer mattes.")
            pending.append(dependency)
            current = dependency
        for dependency in reversed(pending):
            self.cache[dependency.id] = self._prepare(dependency)

    def _merge(self, layer: VisualLayer, image: np.ndarray):
        strength = 1.0
        if layer.blend_mode != "normal":
            strength = sample_strength(layer.blend_strength, self._progress(layer))
        if self.output is None:
            # No backdrop contributes to the first visible layer, even in a blend mode.
            self.output = image.copy()
        else:
            merge_layer(self.output, image, blend_mode=layer.blend_mode, strength=strength)

    def _prepare(self, layer: VisualLayer) -> Optional[np.ndarray]:
        """Return the layer with its masks, effects, matte and opacity, or `None` when it shows nothing."""
        opacity = layer.opacity.sample(self._progress(layer))
        visible, coverage = layer_coverage(layer, self.frame, self.shape[:2], self.read_mask)
        if not visible:
            return None
        if not opacity:
            return np.zeros(self.shape, dtype=np.float32) if layer.id in self.referenced else None
        image = self._pixels(layer)
        if image is None:
            return None
        _check_image(image, self.shape)
        if layer.mask_space == "layer":
            image = self._despill(layer, image, coverage)
            if coverage is not None:
                image = image * coverage[..., None]
                coverage = None
        image = self._effects(layer, image)
        strength, matte = self._matte(layer)
        if strength == 1 and matte is None:
            return None
        if layer.mask_space == "canvas":
            image = self._despill(layer, image, coverage, matte, strength)
        if layer.adjustment:
            return self._adjusted(image, opacity, coverage, matte, strength)
        # Preserve the original multiplication order, including at fractional opacity.
        if coverage is not None:
            image = image * (opacity * coverage)[..., None]
        elif opacity != 1:
            image = image * opacity
        if matte is not None:
            image = apply_matte(image, matte, strength)
        elif strength:
            image = image * (1 - strength)
        return image

    def _pixels(self, layer: VisualLayer) -> Optional[np.ndarray]:
        """Read the layer's own picture: a nested group, the graded picture below it, or its source."""
        if layer.children:
            child = self.composition.model_copy(update={"layers": layer.children})
            return render_composition_frame(
                child, self.frame, self.read_source, self.read_mask, render_stack=self.render_stack
            )
        if layer.adjustment:
            if self.output is None or (not layer.effects.effects and layer.grade is None):
                return None
            image = self.output.copy()
            if layer.grade is not None:
                _grade(image, layer.grade)
            return image
        return self.read_source(layer, self.frame - layer.start_frame)

    def _effects(self, layer: VisualLayer, image: np.ndarray) -> np.ndarray:
        if not layer.effects.effects:
            return image
        if self.render_stack is None:
            raise ValueError(f"Missing effect stack renderer for {layer.id}.")
        local = self.frame - layer.start_frame
        image = self.render_stack(image, layer.effects, local, frame_count=layer.duration_frames)
        _check_image(image, self.shape)
        return image

    def _matte(self, layer: VisualLayer) -> tuple[float, Optional[np.ndarray]]:
        """Return the matte's strength and its signal; an inactive track has none, even when inverted."""
        if layer.track_matte is None:
            return 0.0, None
        strength = sample_strength(layer.track_matte.strength, self._progress(layer))
        source = self.cache.get(layer.track_matte.layer_id) if strength else None
        return strength, None if source is None else _matte_coverage(source, layer.track_matte)

    def _despill(self, layer: VisualLayer, image: np.ndarray, coverage: Optional[np.ndarray],
                 matte: Optional[np.ndarray] = None, strength: float = 0.0) -> np.ndarray:
        spill = layer.despill
        amount = sample_strength(spill.strength, self._progress(layer)) if spill is not None else 0
        if spill is None or not amount:
            return image
        protection = None
        ref = spill.protection_mask
        if ref is not None:
            raw = mask_at(self.read_mask, ref, self.frame, layer)
            if raw is not None:
                protection = mask_coverage(raw, self.shape[:2], ref.invert)
        # A layer fade must not turn the opaque interior into an edge.
        alpha = image[..., 3]
        if spill.scope == "edge":
            if coverage is not None:
                alpha = alpha * coverage
            if matte is not None:
                alpha = apply_matte(alpha[..., None], matte, strength)[..., 0]
            elif strength:
                alpha = alpha * (1 - strength)
        return apply_despill(image, spill, strength=amount, object_alpha=alpha, protection=protection)

    def _adjusted(self, image: np.ndarray, opacity: float, coverage: Optional[np.ndarray],
                  matte: Optional[np.ndarray], strength: float) -> np.ndarray:
        """Mix the adjusted picture into the one below it by coverage, opacity and matte."""
        weight = opacity if coverage is None else opacity * coverage[..., None]
        if matte is not None:
            weight = weight * (1 - strength + strength * matte[..., None])
        elif strength:
            weight = weight * (1 - strength)
        return self.output + (image - self.output) * weight
