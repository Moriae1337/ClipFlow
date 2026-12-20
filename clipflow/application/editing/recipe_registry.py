"""Discover and expand editable built-ins without rendering or binding source media."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from clipflow.animation.recipes import PRESETS, expand
from clipflow.application.editing.effect_preset import EffectPreset, append_preset
from clipflow.application.editing.effect_program import EffectProgram
from clipflow.application.editing.style_presets import builtin_catalog, builtin_payload
from clipflow.application.editing.timing_diagnostics import timing_warnings
from clipflow.application.editing.transition_fit import shorten_recipe
from clipflow.contracts.plan import PlanTransition
from clipflow.contracts.vfx_usage import VFXUsage
from clipflow.contracts.visual_recipe import TimedRecipe
from clipflow.infrastructure.json_io import digest_json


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
    from clipflow.contracts.temporal import TemporalEffect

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
        raise ValueError("Unknown recipe ID.")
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
    result.update(authored_frames=source.duration_frames, authored_fps=fps, native_export="unsupported")
    if as_stack:
        result["stack"] = step.post.model_dump(mode="json", exclude_none=True)
        return result
    step = PlanTransition(after_clip=after_clip, **dict(step))
    result["transition"] = step.model_dump(
        mode="json", exclude_none=True, exclude={"left_tail", "right_head"}
    )
    window = step.window(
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
