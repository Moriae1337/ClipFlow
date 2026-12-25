"""Check explicitly supplied, trusted single-frame Python effects."""

from typing import TypeVar

import numpy as np

from clipflow.core.contracts.effects.custom_vfx import RenderFrame, VFXContext, VFXParams

_P = TypeVar("_P", bound=VFXParams)


def validate_vfx_frame(image, ctx: VFXContext, label: str) -> None:
    """Check normalized premultiplied RGBA against the effect canvas."""
    if not isinstance(image, np.ndarray) or image.dtype != np.float32:
        raise ValueError(f"{label} must be a float32 array.")
    if image.shape != (ctx.height, ctx.width, 4):
        raise ValueError(f"{label} must match the context height, width and four channels.")
    if not np.isfinite(image).all():
        raise ValueError(f"{label} contains non-finite values.")
    alpha = image[..., 3:]
    if alpha.min() < 0 or alpha.max() > 1:
        raise ValueError(f"{label} alpha must be in [0, 1].")
    color = image[..., :3]
    if color.min() < -1e-6 or np.any(color > alpha + 1e-6):
        raise ValueError(f"{label} must use normalized premultiplied RGB.")


def render_custom_frame(
    render: RenderFrame[_P], frame: np.ndarray, context: VFXContext, params: _P
) -> np.ndarray:
    """Apply one trusted callable to an isolated normalized RGBA input."""
    validate_vfx_frame(frame, context, "Input")
    controls = type(params).model_validate_json(params.model_dump_json())
    ctx = context.model_copy()
    source = frame.copy()
    source.flags.writeable = False
    result = render(source, ctx, controls)
    if not np.array_equal(source, frame) or controls != params or ctx != context:
        raise ValueError("Effect mutated its inputs.")
    validate_vfx_frame(result, context, "Output")
    return result.copy()


def check_custom_vfx(
    render: RenderFrame[_P], frame: np.ndarray, context: VFXContext, params: _P
) -> np.ndarray:
    """Probe a trusted effect at the requested frame and both ends of its window.

    Returns:
        A detached first result after checking replay and JSON settings.

    Raises:
        ValueError: If a sampled render breaks the single-frame contract.
    """
    if not isinstance(context, VFXContext) or not isinstance(params, VFXParams):
        raise TypeError("Expected VFXContext and VFXParams.")
    validate_vfx_frame(frame, context, "Input")
    payload = params.model_dump_json()
    if type(params).model_validate_json(payload) != params:
        raise ValueError("Effect settings did not survive a JSON round trip.")

    def sample(index):
        ctx = VFXContext(**{**context.model_dump(), "frame": index})
        return render_custom_frame(render, frame, ctx, params)

    index = context.frame
    first = sample(index)
    for other in dict.fromkeys((context.frame_count - 1, 0)):
        if other != index:
            sample(other)
    if not np.array_equal(first, sample(index)):
        raise ValueError("Effect changed when revisiting the same frame.")
    return first
