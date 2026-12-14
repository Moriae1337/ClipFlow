"""Compose premultiplied visual layers on one output frame."""

from typing import Callable, Iterable, Optional

import numpy as np

from clipflow.contracts.transition import BlendMode, Transition, TransitionWindow
from clipflow.rendering.blend import BlendSpace
from clipflow.rendering.displace import MapReader
from clipflow.rendering.layer_merge import apply_matte, merge_layer
from clipflow.rendering.light_wrap import light_wrap
from clipflow.rendering.stack_cpu import render_stack
from clipflow.rendering.surfaces import render_surface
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
    if (step.track_matte is None) != (matte is None):
        raise ValueError("Track matte plan and coverage must be supplied together.")
    strength = step.track_matte.strength_at(window.progress(frame)) if step.track_matte else 0.0

    def layers() -> Iterable[np.ndarray]:
        background = None
        for side, stack in enumerate((step.outgoing, step.incoming)):
            position = positions[side]
            if position is None:
                continue
            start, end = window.start, window.end
            if window.mode == "cut":
                if side == 0:
                    end = window.cut
                else:
                    start = window.cut
            image = render_stack(
                read_layer(step.after_clip + side, position),
                stack,
                frame - window.start,
                frame_count=step.duration_frames,
                segment_start=start - window.start,
                segment_end=end - window.start,
                maps=maps,
                yuv=yuv,
                matrix=step.blend_matrix,
            )

            if side == 1 and matte is not None:
                if matte.shape != image.shape[:2] or not np.isfinite(matte).all() or matte.min() < 0 or matte.max() > 1:
                    raise ValueError("Expected finite canvas-sized matte coverage in [0, 1].")
                image = apply_matte(image, matte, strength)
            if side == 1 and step.wipe is not None:
                image = reveal(
                    image, step.wipe, frame - window.start, step.duration_frames,
                    space=step.blend_matrix if yuv else "rgb",
                )
            if step.light_wrap is not None:
                if side == 0:
                    background = image
                else:
                    radius, gain = step.light_wrap.sample(window.progress(frame))
                    image = light_wrap(background, image, radius, gain, step.blend_matrix if yuv else "rgb")
            yield image

    if step.surface is not None:
        outgoing, incoming = layers()
        image = render_surface(
            outgoing, incoming, step.surface, frame - window.start, step.duration_frames, yuv=yuv
        )
    else:
        image = composite_frame(
            layers(),
            blend_mode=step.blend_mode,
            strength=step.blend_at(window.progress(frame)),
            space=step.blend_matrix if yuv else "rgb",
        )
    if not step.post or not step.post.effects:
        return image
    return render_stack(
        image, step.post, frame - window.start, frame_count=step.duration_frames,
        maps=maps, yuv=yuv, matrix=step.blend_matrix,
    )
