"""Shorten editable transitions without changing the renderer clock."""

from typing import TypeVar

from pydantic import BaseModel

from clipflow.contracts.effect_stack import (
    ApplyNode,
    CameraShakeEffect,
    EffectGraph,
    EffectStack,
    MotionTileEffect,
    TransformEffect,
)
from clipflow.contracts.light_sweep import LightSweepEffect
from clipflow.contracts.plan import EditPlan, PlanTransition
from clipflow.contracts.scalar_curve import ScalarCurve, ScalarKey
from clipflow.contracts.visual_recipe import TimedRecipe, VisualRecipe
from clipflow.contracts.wipes import LinearWipe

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
        if isinstance(value, EffectGraph) and value.links:
            moving = {n.id for n in value.nodes if isinstance(n, ApplyNode) and isinstance(n.effect, transforms)}
            guarded = {link.controller for link in value.links if link.node in moving}
            controls = {key: adapt(v, key in guarded) for key, v in value.controllers.items()}
            return value.model_copy(update={"controllers": controls, "nodes": adapt(value.nodes, False)})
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


def sweep_for_wipe(step: VisualRecipe) -> LightSweepEffect:
    """Validate the link and return the unique matching sweep."""
    wipe = step.wipe
    effects = step.post.effects if step.post else ()
    sweeps = [op for op in effects if isinstance(op, LightSweepEffect)]
    if not isinstance(wipe, LinearWipe) or len(sweeps) != 1:
        raise ValueError("Sweep tracking needs one post sweep and a linear wipe.")
    sweep = sweeps[0]
    if isinstance(wipe.angle_deg, ScalarCurve) or wipe.angle_deg != sweep.angle_deg:
        raise ValueError("Sweep tracking needs matching fixed angles.")
    return sweep


def _follow(step: _Recipe) -> _Recipe:
    """Place one post sweep on the half-coverage line of a parallel wipe."""
    sweep = sweep_for_wipe(step)
    wipe = step.wipe
    effects = step.post.effects
    n = step.duration_frames
    keys = []
    for i in range(n):
        t = i / (n - 1)
        feather = wipe.at("feather", t)
        center = wipe.progress(t) * (1 + feather) - feather / 2
        keys.append(ScalarKey(at=i / n, value=1 - center if wipe.reverse else center))
    keys.append(ScalarKey(at=1, value=keys[-1].value))
    linked = sweep.model_copy(update={"position": ScalarCurve(keys=tuple(keys))})
    post = step.post.model_copy(update={"effects": tuple(linked if op is sweep else op for op in effects)})
    return step.model_copy(update={"post": post})


def shorten_transition(
    plan: EditPlan, after_clip: int, frames: int, *, follow_wipe: bool = False
) -> EditPlan:
    """Fit stack keys on a copy of the authored plan. One or two frames become a plain cut.

    :param follow_wipe: Replace the post sweep position with sampled linear wipe centers.
    :raises ValueError: Invalid selection, expansion, incompatible tracking or timing conflict.
    """
    if type(after_clip) is not int or type(frames) is not int or frames < 1:
        raise ValueError("Expected an integer clip index and positive frame count.")
    steps = list(plan.transitions)
    index = next((i for i, s in enumerate(steps) if s.after_clip == after_clip), None)
    if index is None or frames > steps[index].duration_frames:
        raise ValueError("Select an existing transition and do not increase its duration.")
    steps[index] = shorten_recipe(steps[index], frames, follow_wipe=follow_wipe)
    result = plan.model_copy(update={"transitions": tuple(steps)}, deep=True)
    result.transition_windows()
    return result


def shorten_recipe(step: _Recipe, frames: int, *, follow_wipe: bool = False) -> _Recipe:
    """Fit a detached recipe. Validate placement and source handles on the final EditPlan."""
    if type(frames) is not int or not 1 <= frames <= step.duration_frames:
        raise ValueError("Choose a positive duration no longer than the authored transition.")
    if frames == step.duration_frames:
        return step.model_copy(deep=True)
    if frames <= 2:
        if isinstance(step, TimedRecipe):
            return TimedRecipe(duration_frames=frames, alignment=step.alignment)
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
        if follow_wipe:
            fitted = _follow(fitted)
    return fitted
