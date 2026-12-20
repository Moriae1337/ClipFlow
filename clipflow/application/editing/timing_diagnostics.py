"""Report frame-grid timing risks without modifying or rendering the fitted recipe."""

from itertools import islice
from math import isclose, isfinite
from typing import Union

from clipflow.contracts.effect_stack import ApplyNode, CameraShakeEffect, EffectGraph
from clipflow.contracts.parameter_links import NoiseToken, ParameterLink
from clipflow.contracts.plan import PlanTransition
from clipflow.contracts.visual_recipe import TimedRecipe


def _same(a: float, b: float) -> bool:
    return isclose(a, b, abs_tol=1e-12)


def _crop(link: ParameterLink, control, frames: int) -> list[dict]:
    """Compare integer samples with the same fitted link at zero shift."""
    original = link.model_copy(update={"offset_frames": 0})
    values = [original.sample_expression(control, i / frames) for i in range(frames)]
    if not all(map(isfinite, values)):
        return [{"code": "analysis_incomplete"}]
    shift = link.offset_frames
    start = min(frames - 1, max(0, -shift))
    end = max(0, min(frames - 1, frames - 1 - shift))
    edge = 0 if shift > 0 else frames - 1
    baseline = values[edge]
    if all(_same(v, baseline) for v in values):
        return []
    if all(_same(values[i], baseline) for i in range(start, end + 1)):
        return [{"code": "motion_lost", "held_value": baseline}]
    warnings = []
    distance = [abs(v - baseline) for v in values]
    peak = max(distance)
    if not _same(peak, max(distance[start:end + 1])):
        warnings.append({"code": "peak_clipped", "peak_frame": distance.index(peak) + shift})
    boundary = frames - 1 - edge
    actual = values[end if shift > 0 else start]
    if not _same(actual, values[boundary]):
        warnings.append(dict(code="edge_changed", frame=boundary, before=values[boundary], after=actual))
    return warnings


def _rates(link: ParameterLink):
    """Recognize literal t Ã— rate followed by a sine or noise token."""
    tokens = link.expression
    for i in range(3, len(tokens)):
        t, rate, multiply, op = tokens[i - 3:i + 1]
        if t == "t" and isinstance(rate, float) and multiply == "*":
            if op == "sin_turns" or isinstance(op, NoiseToken):
                yield abs(rate), "sine" if op == "sin_turns" else "noise"


def _issues(step: Union[PlanTransition, TimedRecipe]):
    frames = step.duration_frames
    budget = 32768
    for side in ("outgoing", "incoming", "post"):
        stack = getattr(step, side)
        if not stack:
            continue
        for index, effect in enumerate(stack.effects):
            where = dict(side=side, index=index)
            nodes = [(None, effect)]
            if isinstance(effect, EffectGraph):
                nodes = [(n.id, n.effect) for n in effect.nodes if isinstance(n, ApplyNode)]
            for node, op in nodes:
                if isinstance(op, CameraShakeEffect) and op.cycles >= frames / 2:
                    yield dict(
                        **where, node=node, code="sampling_risk", rate=op.cycles,
                        source="shake" if op.seed is None else "noise",
                    )
            if not isinstance(effect, EffectGraph):
                continue
            for link in effect.links:
                if not link.scale:
                    continue
                target = dict(**where, node=link.node, parameter=link.parameter, offset_frames=link.offset_frames)
                for rate, source in _rates(link):
                    if rate >= frames / 2:
                        yield dict(**target, code="sampling_risk", source=source, rate=rate)
                if not link.offset_frames:
                    continue
                if frames > budget:
                    yield dict(**target, code="analysis_incomplete")
                    return
                budget -= frames
                try:
                    issues = _crop(link, effect.controllers[link.controller], frames)
                except (ValueError, OverflowError):
                    issues = [{"code": "analysis_incomplete"}]
                for issue in issues:
                    yield {**target, **issue}


def timing_warnings(step: Union[PlanTransition, TimedRecipe]) -> list[dict]:
    """Inspect fitted parameter samples on zero-based frames, excluding shutter subframes."""
    warnings = list(islice(_issues(step), 65))
    if len(warnings) > 64:
        return warnings[:63] + [{"code": "analysis_incomplete"}]
    return warnings
