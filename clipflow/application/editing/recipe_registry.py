"""Discover and expand editable built-ins without rendering or binding source media."""

from __future__ import annotations

import json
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


@lru_cache(maxsize=1)
def _transitions() -> dict:
    """Keep the packaged definitions private. Each expansion builds a fresh model."""
    rows = json.loads(Path(__file__).with_name("transition_recipes.json").read_text(encoding="utf-8"))
    entries = {"transition:" + row["name"]: row for row in rows}
    if len(entries) != len(rows):
        raise ValueError("Duplicate transition ID.")
    return entries


def _revision(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return sha256(data).hexdigest()


def _standalone(body: dict) -> bool:
    """Allow reuse only when the entire effect lives on the combined frame."""
    return (
        body["mode"] == "cut"
        and bool(body.get("post", {}).get("effects"))
        and not any(body.get(side, {}).get("effects") for side in ("incoming", "outgoing"))
    )


def recipe_catalog() -> dict:
    """Group stable IDs by family without embedding the full keyframes."""
    groups = {
        "animation": {"animation:" + name: {"revision": _revision(ops)} for name, ops in PRESETS.items()},
        "program": {k: {"revision": v} for k, v in builtin_catalog().items()},
    }
    for key, row in _transitions().items():
        body = row["transition"]
        groups.setdefault(row["category"], {})[key] = {
            "revision": _revision(row),
            "number": row["number"],
            "frames": body["duration_frames"],
            "stack": _standalone(body),
        }
    return groups


def visual_recipe(
    recipe_id: str, frames: int, revision: str = "", *, after_clip: int | None = None, as_stack: bool = False
) -> dict:
    """Expand to editable JSON on a zero-based local clock without claiming available handles."""
    if type(frames) is not int or not 1 <= frames <= 108000:
        raise ValueError("Choose 1 to 108000 frames.")
    row = _transitions().get(recipe_id)
    if row is not None:
        actual = _revision(row)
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

    return expand_transition(
        row["transition"], frames, after_clip, as_stack, row.get("follow_wipe", False), 60, result
    )


def expand_transition(
    body: dict, frames: int, after_clip: int | None, as_stack: bool, follow_wipe: bool, fps: int, result: dict
) -> dict:
    """Fit one unbound visual recipe and return its placement requirements."""
    result = result.copy()
    if as_stack:
        if after_clip is not None or not _standalone(body) or frames < 3:
            raise ValueError("Stack reuse needs a post-only cut, at least three frames and no clip index.")
    elif after_clip is None:
        raise ValueError("Choose the zero-based after_clip for a transition.")
    source = PlanTransition(after_clip=0 if as_stack else after_clip, **body)
    step = shorten_recipe(source, frames, follow_wipe=follow_wipe)
    warnings = timing_warnings(step)
    if warnings:
        result["timing_warnings"] = warnings
    result.update(authored_frames=source.duration_frames, authored_fps=fps, native_export="unsupported")
    if as_stack:
        result["stack"] = step.post.model_dump(mode="json", exclude_none=True)
        return result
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
