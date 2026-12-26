"""Apply saved effect recipes and report how their timing lands."""

from __future__ import annotations

import json
from dataclasses import dataclass
from difflib import get_close_matches
from functools import lru_cache
from hashlib import sha256
from itertools import islice
from math import isclose, isfinite
from pathlib import Path
from typing import Any, Optional, Union

from clipflow.core.contracts.effects.effect_stack import ApplyNode, EffectGraph
from clipflow.core.contracts.effects.parameter_links import NoiseToken, ParameterLink
from clipflow.core.contracts.effects.transform import CameraShakeEffect
from clipflow.core.contracts.effects.visual_recipe import TimedRecipe, VFXUsage
from clipflow.core.contracts.plan import PlanTransition
from clipflow.core.files import digest_json
from clipflow.picture.animation.animation_recipes import PRESETS, expand
from clipflow.picture.effects.programs.program import EffectPreset, EffectProgram, append_preset
from clipflow.picture.effects.programs.style_presets import builtin_catalog, builtin_payload
from clipflow.picture.effects.transition_fit import shorten_recipe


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
    """Recognize literal t × rate followed by a sine or noise token."""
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
            nodes: list[tuple[Optional[str], Any]] = [(None, effect)]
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


def _revision(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256(data).hexdigest()


@dataclass(frozen=True)
class _Preset:
    category: str
    number: int
    revision: str
    recipe: TimedRecipe
    follow_wipe: bool


def _load_presets(data: dict) -> dict[str, _Preset]:
    """Resolve shared operations once, retaining the historical revision byte format."""
    entries = {}
    for item in data["recipes"]:
        key = item["id"]
        if key in entries:
            raise ValueError("Duplicate visual recipe ID.")
        body = dict(item["recipe"], duration_frames=item["frames"])
        for field, value in body.items():
            if isinstance(value, dict) and "ref" in value:
                if len(value) != 1 or value["ref"] not in data["blocks"]:
                    raise ValueError("Expected a single known VFX block reference.")
                body[field] = data["blocks"][value["ref"]]
        legacy = dict(
            name=key.split(":", 1)[-1], category=item["category"], number=item["number"], transition=body
        )
        if "follow_wipe" in item:
            legacy["follow_wipe"] = item["follow_wipe"]
        entries[key] = _Preset(
            item["category"],
            item["number"],
            _revision(legacy),
            TimedRecipe.model_validate(body),
            item.get("follow_wipe", False),
        )
    return entries


@lru_cache(maxsize=1)
def _presets() -> dict[str, _Preset]:
    path = Path(__file__).with_name("visual_recipes.json")
    return _load_presets(json.loads(path.read_text(encoding="utf-8")))


def visual_identity(recipe: TimedRecipe, fps: int, follow_wipe: bool) -> str:
    """Group identical treatments without changing public IDs, revisions or search terms."""
    return digest_json(dict(version=1, recipe=recipe.model_dump(mode="json"), fps=fps, follow_wipe=follow_wipe))


def canonical_recipe_id(key: str) -> str:
    """Resolve historical join IDs at input boundaries without listing aliases."""
    if key.startswith("transition:"):
        return "recipe:" + key.removeprefix("transition:")
    return key


def builtin_identity(key: str) -> str:
    """Return the normalized identity of a timed visual recipe, if applicable."""
    preset = _presets().get(canonical_recipe_id(key))
    return visual_identity(preset.recipe, 60, preset.follow_wipe) if preset else ""


def builtin_usage(key: str) -> VFXUsage:
    """Read built-in requirements without rendering or changing recipe identities."""
    from clipflow.core.contracts.effects.temporal import TemporalEffect

    key = canonical_recipe_id(key)
    if key in _presets():
        return _presets()[key].recipe.usage
    if key.startswith("builtin:"):
        steps = EffectPreset.model_validate_json(builtin_payload(key)).program.steps
        if any(isinstance(op, TemporalEffect) and op.enabled and op.lookback() for op in steps):
            return VFXUsage(requires=("frame", "frame_history"))
    return VFXUsage()


def recipe_catalog() -> dict:
    """Group stable IDs by family without embedding the full keyframes."""
    groups = {
        "animation": {"animation:" + name: {"revision": _revision(ops)} for name, ops in PRESETS.items()},
        "program": {k: {"revision": v} for k, v in builtin_catalog().items()},
    }
    for key, row in _presets().items():
        groups.setdefault(row.category, {})[key] = {
            "revision": row.revision,
            "number": row.number,
            "frames": row.recipe.duration_frames,
            "stack": row.recipe.standalone,
        }
    return groups


def visual_recipe(
    recipe_id: str, frames: int, revision: str = "", *, after_clip: int | None = None, as_stack: bool = False
) -> dict:
    """Expand to editable JSON on a zero-based local clock without claiming available handles."""
    if type(frames) is not int or not 1 <= frames <= 108000:
        raise ValueError("Choose 1 to 108000 frames.")
    recipe_id = canonical_recipe_id(recipe_id)
    row = _presets().get(recipe_id)
    if row is not None:
        actual = row.revision
    elif recipe_id.startswith("animation:") and recipe_id.removeprefix("animation:") in PRESETS:
        actual = _revision(PRESETS[recipe_id.removeprefix("animation:")])
    elif recipe_id.startswith("builtin:"):
        payload = builtin_payload(recipe_id)
        actual = sha256(payload).hexdigest()
    else:
        known = [key for group in recipe_catalog().values() for key in group]
        name = recipe_id.rsplit(":", 1)[-1]
        near = [key for key in known if name in key] or get_close_matches(recipe_id, known, cutoff=0.4)
        raise ValueError(f"Unknown recipe ID. Nearby IDs: {near[:6]}")
    if revision and actual != revision:
        raise ValueError("Recipe revision mismatch.")
    result = {"id": recipe_id, "revision": actual, "frames": frames}
    if row is None:
        if after_clip is not None or as_stack:
            raise ValueError("Single-source presets use their own animation or program format.")
        if recipe_id.startswith("animation:"):
            effects = expand(recipe_id.removeprefix("animation:"), 0, frames, "")
            result["effects"] = [e.model_dump(mode="json", exclude_none=True) for e in effects]
        else:
            preset = EffectPreset.model_validate_json(payload)
            target = EffectProgram(frames=frames, rate=preset.program.rate)
            program = append_preset(target, preset, 0, frames, "")
            result["program"] = program.model_dump(mode="json", exclude_none=True)
        return result

    return expand_recipe(row.recipe, frames, after_clip, as_stack, row.follow_wipe, 60, result)


def expand_recipe(
    source: TimedRecipe,
    frames: int,
    after_clip: int | None,
    as_stack: bool,
    follow_wipe: bool,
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
    step = shorten_recipe(source, frames, follow_wipe=follow_wipe)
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
    window = placed.window(
        left_start=0,
        left_end=frames,
        right_start=frames,
        right_end=2 * frames,
        left_tail=frames,
        right_head=frames,
    )
    result["required_at_cut"] = {"left_tail": window.required_tail, "right_head": window.required_head}
    if frames <= 2:
        result["warning"] = "Plain cut only. No transition effects survive this duration."
    return result
