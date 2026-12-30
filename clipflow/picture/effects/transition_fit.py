"""Shorten editable transitions without changing the renderer clock."""

from typing import TypeVar

from pydantic import BaseModel

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.transform import CameraShakeEffect, MotionTileEffect, TransformEffect
from clipflow.core.contracts.effects.visual_recipe import TimedRecipe
from clipflow.core.contracts.plan import PlanTransition
from clipflow.core.contracts.scalar_curve import ScalarCurve, ScalarKey

_Recipe = TypeVar("_Recipe", TimedRecipe, PlanTransition)


def _curve(curve: ScalarCurve, frames: int, start: float, end: float) -> ScalarCurve:
    """Place the terminal value on the last visible sample, retaining segment handles."""
    middle = frames // 2 / frames
    pin = start < middle < end and any(k.at == 0.5 for k in curve.keys)

    def move(t: float) -> float:
        if t == 0 or t == 1:
            return start if t == 0 else end
        if not pin:
            return start + t * (end - start)
        if t < 0.5:
            return start + 2 * t * (middle - start)
        return middle + (2 * t - 1) * (end - middle)

    keys = [k.model_copy(update={"at": move(k.at)}) for k in curve.keys]
    if start:
        keys.insert(0, ScalarKey(at=0, value=keys[0].value, hold=True))
    keys.append(ScalarKey(at=1, value=keys[-1].value))
    return ScalarCurve(keys=tuple(keys))


def _stack(stack: EffectStack, frames: int) -> EffectStack:
    """Protect transform endpoints across the shutter samples of the outer frames."""
    blur = stack.motion_blur
    first = max(blur.sample_frames(0, frame_count=frames)) / frames
    last = min(blur.sample_frames(frames - 1, frame_count=frames)) / frames

    transforms = (TransformEffect, MotionTileEffect, CameraShakeEffect)

    def adapt(value, motion):
        if isinstance(value, transforms):
            motion = True
        if isinstance(value, ScalarCurve):
            start, end = (first, last) if motion else (0.0, (frames - 1) / frames)
            return _curve(value, frames, start, end)
        if isinstance(value, BaseModel):
            return value.model_copy(update={k: adapt(v, motion) for k, v in value})
        if isinstance(value, dict):
            return {k: adapt(v, motion) for k, v in value.items()}
        if isinstance(value, tuple):
            return tuple(adapt(v, motion) for v in value)
        return value

    effects = tuple(adapt(op, False) for op in stack.effects)
    return stack.model_copy(update={"effects": effects})


def shorten_recipe(step: _Recipe, frames: int) -> _Recipe:
    """Fit a detached recipe. Validate placement and source handles on the final EditPlan."""
    if type(frames) is not int or not 1 <= frames <= step.duration_frames:
        raise ValueError("Choose a positive duration no longer than the authored transition.")
    if frames == step.duration_frames:
        return step.model_copy(deep=True)
    if frames <= 2:
        if isinstance(step, TimedRecipe):
            # mypy does not narrow a constrained type variable by isinstance.
            return TimedRecipe(duration_frames=frames, alignment=step.alignment)  # type: ignore[return-value]
        fitted = PlanTransition(
            after_clip=step.after_clip, duration_frames=frames, alignment=step.alignment,
            beat_time=step.beat_time, left_tail=step.left_tail, right_head=step.right_head,
            shortage=step.shortage,
        )
    else:
        fitted = step.model_copy(update={
            "duration_frames": frames,
            "incoming": _stack(step.incoming, frames),
            "outgoing": _stack(step.outgoing, frames),
            "post": _stack(step.post, frames) if step.post else None,
        })
    return fitted
