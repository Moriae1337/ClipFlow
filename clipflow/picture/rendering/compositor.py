"""Compose premultiplied visual layers on one output frame."""

from typing import Callable, Iterable, Optional

import numpy as np

from clipflow.core.contracts.effects.compositing import BlendMode, sample_strength
from clipflow.core.contracts.effects.transition import Transition, TransitionWindow
from clipflow.core.contracts.effects.visual_recipe import VisualRecipe
from clipflow.picture.rendering.pixel.engine import render_picture
from clipflow.picture.rendering.raster.blend import BlendSpace, apply_matte, merge_layer
from clipflow.picture.rendering.raster.displace import MapReader
from clipflow.picture.rendering.raster.draw_lights import light_wrap
from clipflow.picture.rendering.raster.draw_surfaces import render_surface, surface_layers
from clipflow.picture.rendering.raster.draw_wipes import reveal
from clipflow.picture.rendering.raster.stack_cpu import apply_sample, render_stack


def _stack(layer, stack, frame, *, frame_count, segment_start=0, segment_end=None, maps=None, yuv=False,
           matrix="bt601") -> np.ndarray:
    """Use the fast engine for native layers and OpenCV for everything else."""
    if yuv and matrix == "bt601" and stack.effects:
        def fallback(image, op):
            return apply_sample(image, op, frame=frame, scope=id(stack), maps=maps, yuv=True, progress=frame / frame_count)

        end = frame_count if segment_end is None else segment_end
        height, width = layer.shape[:2]
        wait = render_picture(layer, width, height, stack, frame, frame_count, fallback=fallback, as_layer=True,
                              segment=(segment_start, end))
        if wait is not None:
            return wait()
    return render_stack(layer, stack, frame, frame_count=frame_count, segment_start=segment_start,
                        segment_end=segment_end, maps=maps, yuv=yuv, matrix=matrix)


def composite_frame(
    layers: Iterable[np.ndarray],
    *,
    blend_mode: BlendMode = "normal",
    strength: float = 1.0,
    space: BlendSpace = "rgb",
) -> np.ndarray:
    """Apply source-over from bottom to top, without modifying input layers.

    Each H×W×4 float32 picture uses the same channel space and premultiplied
    color, with alpha in [0, 1]. The result owns its storage and retains alpha.
    Non-normal modes use normalized RGB or limited-range YUV with the named matrix.
    """
    if not 0 <= strength <= 1:
        raise ValueError("Blend strength must stay in [0, 1].")
    output = None
    for layer in layers:
        if (
            not isinstance(layer, np.ndarray)
            or layer.ndim != 3
            or layer.shape[2] != 4
            or layer.dtype != np.float32
            or not layer.size
        ):
            raise ValueError("Expected a nonempty float32 four-channel layer.")
        if output is not None and layer.shape != output.shape:
            raise ValueError("Layer canvas sizes must match.")
        if not np.isfinite(layer).all():
            raise ValueError("Layer channels must be finite.")
        alpha = layer[:, :, 3:]
        # Convolution and shutter averaging can round opaque alpha slightly above one.
        if alpha.min() < 0 or alpha.max() > 1 + 1e-5:
            raise ValueError("Layer alpha outside [0, 1].")
        if output is None:
            output = layer.copy()
            np.minimum(output[..., 3], 1, out=output[..., 3])
        else:
            merge_layer(output, layer, blend_mode=blend_mode, strength=strength, space=space)
    if output is None:
        raise ValueError("Expected at least one layer.")
    return output


def render_transition_frame(
    step: Transition,
    window: TransitionWindow,
    frame: int,
    read_layer: Callable[[int, int], np.ndarray],
    *,
    yuv: bool = False,
    matte: Optional[np.ndarray] = None,
    maps: Optional[MapReader] = None,
) -> np.ndarray:
    """Render a validated transition at an absolute output frame.

    Args:
        read_layer: Return the prepared clip layer for a zero-based clip index and an output frame position,
            including any clip-local effects.
        yuv: Interpret blended inputs as limited-range YUV instead of normalized RGB.
        matte: Decoded H×W coverage in [0, 1] after channel selection and inversion.
    """
    if window.mode != step.mode or window.end - window.start != step.duration_frames:
        raise ValueError("Window mode or duration differs from the transition.")
    positions = window.sources(frame)

    def read_input(side):
        position = positions[side]
        if position is None:
            raise ValueError("Requested an inactive transition input.")
        return read_layer(step.after_clip + side, position)

    return render_recipe_frame(
        step,
        frame - window.start,
        step.duration_frames,
        read_input,
        cut_frame=window.cut - window.start,
        yuv=yuv,
        matte=matte,
        maps=maps,
    )


def _check_position(recipe, frame, frame_count, cut_frame, matte):
    """Reject frames, cuts and mattes that do not fit the recipe."""
    if type(frame) is not int or type(frame_count) is not int or not 0 <= frame < frame_count:
        raise ValueError("Frame outside the visual recipe.")
    if cut_frame is not None and (type(cut_frame) is not int or not 0 <= cut_frame <= frame_count):
        raise ValueError("Cut outside the visual recipe.")
    if recipe.mode == "cut" and cut_frame is None and not recipe.standalone:
        raise ValueError("Side-specific effects need a local cut frame.")
    if (recipe.track_matte is None) != (matte is None):
        raise ValueError("Track matte plan and coverage must be supplied together.")


def _masked(image, matte, strength):
    """Apply decoded coverage after checking its size and range."""
    if (
        matte.shape != image.shape[:2]
        or not np.isfinite(matte).all()
        or matte.min() < 0
        or matte.max() > 1
    ):
        raise ValueError("Expected finite canvas-sized matte coverage in [0, 1].")
    return apply_matte(image, matte, strength)


def _segments(recipe, frame, frame_count, cut_frame):
    """List the `(side, start, end)` spans visible on this frame."""
    if recipe.mode != "cut":
        return [(0, 0, frame_count), (1, 0, frame_count)]
    if cut_frame is None:
        return [(0, 0, frame_count)]
    return [(1, cut_frame, frame_count)] if frame >= cut_frame else [(0, 0, cut_frame)]


def render_recipe_frame(
    recipe: VisualRecipe,
    frame: int,
    frame_count: int,
    read_input: Callable[[int], np.ndarray],
    *,
    cut_frame: Optional[int] = None,
    yuv: bool = False,
    matte: Optional[np.ndarray] = None,
    maps: Optional[MapReader] = None,
) -> np.ndarray:
    """Compose one local VFX frame using lazily supplied visual inputs.

    Args:
        frame: Zero-based index in the entire effect window.
        read_input: Read the prepared A (0) or B (1) layer for this frame.
        cut_frame: First local B frame, including either window boundary. Omit for a standalone stack or for a
            two-input composite.
    """
    _check_position(recipe, frame, frame_count, cut_frame, matte)
    progress = frame / frame_count
    space = recipe.blend_matrix if yuv else "rgb"
    strength = sample_strength(recipe.track_matte.strength, progress) if recipe.track_matte else 0.0

    def prepared() -> Iterable[np.ndarray]:
        for side, start, end in _segments(recipe, frame, frame_count, cut_frame):
            yield _stack(
                read_input(side),
                recipe.incoming if side else recipe.outgoing,
                frame,
                frame_count=frame_count,
                segment_start=start,
                segment_end=end,
                maps=maps,
                yuv=yuv,
                matrix=recipe.blend_matrix,
            )

    def layers(inputs) -> Iterable[np.ndarray]:
        background: Optional[np.ndarray] = None
        for side, image in enumerate(inputs):
            if side == 1 and matte is not None:
                image = _masked(image, matte, strength)
            if side == 1 and recipe.wipe is not None:
                image = reveal(image, recipe.wipe, frame, frame_count, space=space)
            if recipe.light_wrap is not None:
                if side == 0:
                    background = image
                elif background is not None:
                    radius, gain = recipe.light_wrap.sample(progress)
                    image = light_wrap(background, image, radius, gain, space)
            yield image

    inputs = prepared()
    split = recipe.surface is not None and bool(
        recipe.wipe or recipe.track_matte or recipe.light_wrap or recipe.blend_mode != "normal"
    )
    if recipe.surface is not None and not split:
        outgoing, incoming = inputs
        image = render_surface(outgoing, incoming, recipe.surface, frame, frame_count, yuv=yuv)
    else:
        if recipe.surface is not None:
            outgoing, incoming = inputs
            inputs = surface_layers(outgoing, incoming, recipe.surface, frame, frame_count, yuv=yuv)
        image = composite_frame(
            layers(inputs),
            blend_mode=recipe.blend_mode,
            strength=recipe.blend_at(progress),
            space=space,
        )
    if not recipe.post or not recipe.post.effects:
        return image
    return _stack(
        image,
        recipe.post,
        frame,
        frame_count=frame_count,
        maps=maps,
        yuv=yuv,
        matrix=recipe.blend_matrix,
    )
