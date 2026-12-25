"""Coordinate preview and save-time visual checks for ClipFlow recipes and trusted SDK functions."""

import inspect
from functools import partial
from pathlib import Path

import cv2

from clipflow.core.contracts.effects.custom_vfx import VFXContext, VFXParams
from clipflow.core.contracts.effects.visual_recipe import TimedRecipe
from clipflow.core.workspace import Workspace
from clipflow.picture.effects import custom_recipes
from clipflow.picture.effects.effect_recipes import expand_recipe, visual_identity
from clipflow.picture.effects.preview import compare
from clipflow.picture.effects.python import python_trials as python_vfx
from clipflow.picture.effects.python.python_effect import check_custom_vfx, render_custom_frame
from clipflow.picture.effects.python.python_library import canonical_source
from clipflow.picture.effects.search import fingerprints as fp
from clipflow.picture.effects.search import similarity


def _pairs(body, a, b):
    cut = len(a) // 2
    for _, clean, result in compare({}, body, len(a), a[:cut] + b[cut:], cut=cut):
        yield clean, result


def _custom(key, recipe):
    timed = TimedRecipe.model_validate(recipe.transition)
    n = min(timed.duration_frames, fp.N)
    body = expand_recipe(timed, n, 0, False, recipe.follow_wipe, recipe.fps, {})
    return similarity.Sample(key, key, n, partial(_pairs, body))


def _compare(ws, target):
    available = custom_recipes.list_custom(ws)
    others = []
    invalid = len(available["invalid"])
    for row in available["recipes"]:
        key = row["id"]
        if key == target.key:
            continue
        try:
            others.append(_custom(key, custom_recipes.load_recipe(ws, key)))
        except (ValueError, OSError):
            invalid += 1
    packages, broken = python_vfx.packages(ws)
    others.extend(similarity.Sample(key, key, fp.N, None, True) for key in packages if key != target.key)
    report = similarity.compare_samples(ws.root, target, others)
    if invalid + broken:
        report["invalid"] = invalid + broken
    return report


def recipe_check(ws, key, recipe):
    """Keep unsupported preview inputs from preventing an editable snapshot."""
    try:
        return _compare(ws, _custom(key, recipe))
    except (OSError, ValueError, ArithmeticError, cv2.error) as exc:
        return dict(status="unavailable", reason=str(exc)[:180])


def draft_check(ws, recipe, memo):
    """Return the strongest sampled match without echoing the entire save report."""
    timed = TimedRecipe.model_validate(recipe.transition)
    key = "draft:" + visual_identity(timed, recipe.fps, recipe.follow_wipe)
    if key not in memo:
        report = recipe_check(ws, key, recipe)
        matches = report.pop("candidates", [])
        report.pop("next", None)
        if matches:
            report["best"] = next((m for m in matches if m.get("pixel_match")), matches[0])
        memo[key] = report
    return memo[key]


def program_check(ws, revision, preset):
    """Probe portable timed programs on the standard synthetic clock."""
    from clipflow.picture.effects.programs.program import EffectProgram, append_preset

    if preset.version != "clipflow.preset/1":
        return dict(status="unavailable", reason="Preset requires external maps.")
    try:
        n = min(fp.N, preset.program.frames)
        program = append_preset(EffectProgram(frames=n, rate=preset.program.rate), preset, 0, n, "")
        render = partial(_pairs, {"program": program.model_dump(mode="json", exclude_none=True)})
        return _compare(ws, similarity.Sample("program:" + revision, revision, n, render))
    except (OSError, ValueError, ArithmeticError, cv2.error) as exc:
        return dict(status="unavailable", reason=str(exc)[:180])


def python_check(root, revision, code, render, params):
    """Never import package files. Use only a function supplied by its author."""
    key = "python:" + revision
    if render is None and params is None:
        return dict(
            status="source_only", reason="Pass trusted render and params to save for a visual comparison."
        )
    module = inspect.getsourcefile(render) if inspect.isfunction(render) else None
    if (
        not module
        or render.__name__ != "render"
        or canonical_source(Path(module).read_bytes()) != canonical_source(code)
        or not isinstance(params, VFXParams)
    ):
        raise ValueError("Pass the source module's trusted render function and VFXParams together.")

    def pairs(a, b):
        for i in range(fp.N):
            # Resizing an opaque float plate can overshoot alpha by one ULP.
            frame = (a if i < fp.N // 2 else b)[i].clip(0, 1)
            frame[..., 3] = 1
            ctx = VFXContext(width=fp.W, height=fp.H, frame=i, frame_count=fp.N, fps=30)
            apply = check_custom_vfx if i == 0 else render_custom_frame
            yield frame, apply(render, frame, ctx, params)

    return _compare(Workspace(root), similarity.Sample(key, key, fp.N, pairs, True))
