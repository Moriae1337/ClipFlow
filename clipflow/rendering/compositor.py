"""Compose premultiplied visual layers on one output frame."""

from typing import Callable, Iterable, Optional

import numpy as np

from clipflow.contracts.compositing import BlendMode
from clipflow.contracts.transition import Transition, TransitionWindow
from clipflow.contracts.visual_recipe import VisualRecipe
from clipflow.rendering.blend import BlendSpace
from clipflow.rendering.displace import MapReader
from clipflow.rendering.layer_merge import apply_matte, merge_layer
from clipflow.rendering.light_wrap import light_wrap
from clipflow.rendering.stack_cpu import render_stack
from clipflow.rendering.surfaces import render_surface, surface_layers
from clipflow.rendering.wipes import reveal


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

    :param read_layer: Return the prepared clip layer for a zero-based clip
        index and an output frame position, including any clip-local effects.
    :param yuv: Interpret blended inputs as limited-range YUV instead of normalized RGB.
    :param matte: Decoded H×W coverage in [0, 1] after channel selection and inversion.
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

    :param frame: Zero-based index in the entire effect window.
    :param read_input: Read the prepared A (0) or B (1) layer for this frame.
    :param cut_frame: First local B frame, including either window boundary.
        Omit for a standalone stack or for a two-input composite.
    """
    if type(frame) is not int or type(frame_count) is not int or not 0 <= frame < frame_count:
        raise ValueError("Frame outside the visual recipe.")
    if cut_frame is not None and (type(cut_frame) is not int or not 0 <= cut_frame <= frame_count):
        raise ValueError("Cut outside the visual recipe.")
    if recipe.mode == "cut" and cut_frame is None and not recipe.standalone:
        raise ValueError("Side-specific effects need a local cut frame.")
    visible = int(cut_frame is not None and frame >= cut_frame)
    progress = frame / frame_count
    if (recipe.track_matte is None) != (matte is None):
        raise ValueError("Track matte plan and coverage must be supplied together.")
    strength = recipe.track_matte.strength_at(progress) if recipe.track_matte else 0.0

    def prepared() -> Iterable[np.ndarray]:
        for side, stack in enumerate((recipe.outgoing, recipe.incoming)):
            start, end = 0, frame_count
            if recipe.mode == "cut":
                if side != visible:
                    continue
                if cut_frame is not None:
                    if side == 0:
                        end = cut_frame
                    else:
                        start = cut_frame
            yield render_stack(
                read_input(side),
                stack,
                frame,
                frame_count=frame_count,
                segment_start=start,
                segment_end=end,
                maps=maps,
                yuv=yuv,
                matrix=recipe.blend_matrix,
            )

    def layers(inputs) -> Iterable[np.ndarray]:
        background = None
        for side, image in enumerate(inputs):
            if side == 1 and matte is not None:
                if (
                    matte.shape != image.shape[:2]
                    or not np.isfinite(matte).all()
                    or matte.min() < 0
                    or matte.max() > 1
                ):
                    raise ValueError("Expected finite canvas-sized matte coverage in [0, 1].")
                image = apply_matte(image, matte, strength)
            if side == 1 and recipe.wipe is not None:
                image = reveal(
                    image,
                    recipe.wipe,
                    frame,
                    frame_count,
                    space=recipe.blend_matrix if yuv else "rgb",
                )
            if recipe.light_wrap is not None:
                if side == 0:
                    background = image
                else:
                    radius, gain = recipe.light_wrap.sample(progress)
                    image = light_wrap(background, image, radius, gain, recipe.blend_matrix if yuv else "rgb")
            yield image

    inputs = prepared()
    split = recipe.surface is not None and bool(
        recipe.wipe or recipe.track_matte or recipe.light_wrap or recipe.blend_mode != "normal"
    )
    if recipe.surface is not None and not split:
        outgoing, incoming = inputs
        image = render_surface(outgoing, incoming, recipe.surface, frame, frame_count, yuv=yuv)
    else:
        if split:
            inputs = surface_layers(*inputs, recipe.surface, frame, frame_count, yuv=yuv)
        image = composite_frame(
            layers(inputs),
            blend_mode=recipe.blend_mode,
            strength=recipe.blend_at(progress),
            space=recipe.blend_matrix if yuv else "rgb",
        )
    if not recipe.post or not recipe.post.effects:
        return image
    return render_stack(
        image,
        recipe.post,
        frame,
        frame_count=frame_count,
        maps=maps,
        yuv=yuv,
        matrix=recipe.blend_matrix,
    )
