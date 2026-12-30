"""Apply saved effect recipes and report how their timing lands."""

from __future__ import annotations

from itertools import islice
from typing import Union

from clipflow.core.contracts.effects.transform import CameraShakeEffect
from clipflow.core.contracts.effects.visual_recipe import TimedRecipe
from clipflow.core.contracts.plan import PlanTransition
from clipflow.core.files import digest_json
from clipflow.picture.effects.transition_fit import shorten_recipe


def _issues(step: Union[PlanTransition, TimedRecipe]):
    for side in ("outgoing", "incoming", "post"):
        stack = getattr(step, side)
        if not stack:
            continue
        for index, op in enumerate(stack.effects):
            if isinstance(op, CameraShakeEffect) and op.cycles >= step.duration_frames / 2:
                yield dict(
                    side=side, index=index, code="sampling_risk", rate=op.cycles,
                    source="shake" if op.seed is None else "noise",
                )


def timing_warnings(step: Union[PlanTransition, TimedRecipe]) -> list[dict]:
    """Warn when a camera shake runs at or above half the frame rate."""
    warnings = list(islice(_issues(step), 65))
    if len(warnings) > 64:
        return warnings[:63] + [{"code": "analysis_incomplete"}]
    return warnings


def visual_identity(recipe: TimedRecipe, fps: int) -> str:
    """Group identical treatments without changing public IDs, revisions or search terms."""
    return digest_json(dict(version=1, recipe=recipe.model_dump(mode="json"), fps=fps))


def expand_recipe(
    source: TimedRecipe,
    frames: int,
    after_clip: int | None,
    as_stack: bool,
    fps: int,
    result: dict,
) -> dict:
    """Fit one unbound visual recipe and return its placement requirements."""
    result = result.copy()
    if as_stack:
        if after_clip is not None or not source.standalone or frames < 3:
            raise ValueError("Stack reuse needs a post-only cut, at least three frames and no clip index.")
    elif after_clip is None:
        raise ValueError("Choose the zero-based after_clip for a transition.")
    step = shorten_recipe(source, frames)
    warnings = timing_warnings(step)
    if warnings:
        result["timing_warnings"] = warnings
    result.update(authored_frames=source.duration_frames, authored_fps=fps)
    if as_stack:
        assert step.post is not None  # `standalone` recipes are post-only.
        result["stack"] = step.post.model_dump(mode="json", exclude_none=True)
        return result
    placed = PlanTransition.model_validate(dict(step, after_clip=after_clip))
    result["transition"] = placed.model_dump(
        mode="json", exclude_none=True, exclude={"left_tail", "right_head"}
    )
    window = placed.preview_window(frames)
    result["required_at_cut"] = {"left_tail": window.required_tail, "right_head": window.required_head}
    if frames <= 2:
        result["warning"] = "Plain cut only. No transition effects survive this duration."
    return result
