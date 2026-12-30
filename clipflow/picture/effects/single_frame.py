"""Apply one ClipFlow effect to one picture, for scripts that draw their own frames."""

import ast
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ValidationError

from clipflow.core.contracts import animation
from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.workspace import Workspace
from clipflow.picture.effects.search.effect_search import stack_models

# They need saved files or an alpha channel, which a plain picture does not have.
_NOT_FOR_PICTURES = {"python", "mask", "opacity"}
# Effects whose models do not say what the viewer sees.
_LOOKS = {
    "blur": "Even softness over the whole picture, or along one axis",
    "flash": "Push the picture toward white or a tint",
    "grade": "Exposure, contrast and saturation",
    "grain": "Film grain that changes on every frame",
    "look": "Map brightness to a color gradient, or apply RGB curves",
    "selective": "Change only colors near one hue",
    "transform": "Move, scale or rotate the picture",
}


@lru_cache(maxsize=1)
def _kinds() -> dict[str, type[BaseModel] | None]:
    stack = stack_models()
    kinds = {**dict.fromkeys(animation.CONTROLS), **stack}
    return {kind: model for kind, model in kinds.items() if kind not in _NOT_FOR_PICTURES}


def _timed(rgb, kind, params, frame, frame_count):
    from clipflow.picture.rendering.animation_video import apply_timed_effect

    controls = animation.CONTROLS[kind]
    options = {name: params.pop(name) for name in list(params) if name not in controls}
    effect = animation.Effect(id="e", kind=kind, params={k: float(v) for k, v in params.items()}, **options)
    row = effect.sample(frame, frame_count)
    return rgb if row is None else apply_timed_effect(rgb, effect, row, frame)


def _stacked(rgb, stack, frame, frame_count):
    from clipflow.picture.rendering.raster.stack_cpu import render_stack

    layer = np.dstack((rgb, np.ones(rgb.shape[:2], np.float32)))
    # Transparent edges show black, as in a finished render.
    return render_stack(layer, stack, frame, frame_count=frame_count)[..., :3]


def _saved_key(root: str, name: str) -> str:
    """Resolve shorthand before caching so a new project copy supersedes a personal one."""
    from clipflow.picture.effects.python.python_library import CustomVFXLibrary

    if name.startswith("python:"):
        return name
    library = CustomVFXLibrary(root)
    for personal in (False, True):
        try:
            return "python:" + library.metadata(name, personal=personal)["revision"]
        except (OSError, ValueError):
            continue
    raise ValueError(f"Unknown effect {name}. Print clipflow.sdk.effect_index('.') for names and parameters.")


@lru_cache(maxsize=16)
def _saved_stack(root: str, key: str, controls: str, fps: float) -> EffectStack:
    """Prepare one saved effect. Its worker still checks the user's approval on every frame."""
    from clipflow.picture.effects.python.runtime import prepare_python

    stack = EffectStack.model_validate({"effects": [dict(kind="python", id=key, params=json.loads(controls))]})
    prepare_python(Workspace(Path(root)), stack, fps)
    return stack


def effect(image: np.ndarray, kind: str, *, frame: int = 0, frame_count: int = 1, mix: float = 1.0,
           mask: np.ndarray | None = None, workspace: str | Path | None = None, fps: float = 30,
           **params: Any) -> np.ndarray:
    """Return a copy of a BGR uint8 picture with one effect from `effect_index` applied.

    Args:
        kind: Built-in name, or with `workspace` an approved Python effect's name or exact `python:<revision>` ID.
        frame: Frame inside the effect, which drives grain, noise and shakes.
        frame_count: Length of the effect in frames.
        mix: Strength from 0 (original) to 1.
        mask: HГ—W uint8 coverage, for example a frame of a ClipFlow mask. 255 applies the effect fully.
        workspace: Project folder whose saved effects may be used.
        fps: Output rate, which only saved effects read.

    Raises:
        ValueError: The effect or one of its parameters is unknown or out of range.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR uint8 picture.")
    kinds = _kinds()
    builtin = kind in kinds
    if not builtin and workspace is None:
        raise ValueError(f"Unknown effect {kind}. Print clipflow.sdk.effect_index() for names and parameters.")
    rgb = image[..., ::-1].astype(np.float32) / 255
    try:
        if builtin and kinds[kind] is None:
            changed = _timed(rgb, kind, params, frame, frame_count)
        else:
            if builtin:
                stack = EffectStack.model_validate({"effects": [dict(kind=kind, **params)]})
            else:
                assert workspace is not None
                root = str(Path(workspace).resolve())
                stack = _saved_stack(root, _saved_key(root, kind), json.dumps(params, sort_keys=True), float(fps))
            changed = _stacked(rgb, stack, frame, frame_count)
    except ValidationError as error:
        problems = "; ".join(f"{'.'.join(map(str, row['loc'][-1:]))}: {row['msg']}" for row in error.errors()[:3])
        raise ValueError(f"{kind}: {problems}") from error
    weight: Any = mix
    if mask is not None:
        if mask.shape != image.shape[:2] or mask.dtype != np.uint8:
            raise ValueError("Expected a uint8 mask of the picture's size.")
        weight = mix * (mask.astype(np.float32) / 255)[..., None]
    result = rgb + (changed - rgb) * weight
    return np.rint(result.clip(0, 1) * 255).astype(np.uint8)[..., ::-1].copy()


def _written_controls(source: bytes) -> dict[str, Any]:
    """Read the parameters of a saved effect from its `Params` class without running the code."""
    fields = next((node.body for node in ast.parse(source).body
                   if isinstance(node, ast.ClassDef) and node.name == "Params"), [])
    controls: dict[str, Any] = {}
    for field in fields:
        if not isinstance(field, ast.AnnAssign) or not isinstance(field.target, ast.Name):
            continue
        value = field.value
        if isinstance(value, ast.Call):  # Field(0.5, ge=0) or Field(default=0.5, ge=0)
            named = [item.value for item in value.keywords if item.arg == "default"]
            value = next(iter([*value.args, *named]), None)
        try:
            controls[field.target.id] = ast.literal_eval(value) if value is not None else ...
        except ValueError:
            controls[field.target.id] = ...
    return controls


def _saved_lines(workspace: str | Path) -> list[str]:
    from clipflow.picture.effects.python.python_library import CustomVFXLibrary
    from clipflow.picture.effects.python.python_trials import packages

    library, lines = CustomVFXLibrary(workspace), []
    cards, _ = packages(Workspace(library.root))
    taken = set(_kinds())
    for card in sorted(cards.values(), key=lambda c: c.slug):
        name = card.slug if card.slug not in taken else card.key
        taken.add(card.slug)
        try:
            controls = _written_controls(
                library.verified_source(card.slug, card.revision, personal=card.scope == "personal"))
        except (ValueError, OSError, SyntaxError):
            continue  # A damaged package cannot run either. The catalog reports it.
        label = f"{card.slug} ({card.scope}) - " if name == card.key else ""
        lines.append(f"{name}({_shown(controls)}) - {label}{card.description or card.title}")
    return lines


def _shown(controls: dict[str, Any]) -> str:
    return ", ".join(name if isinstance(value, (BaseModel, tuple, dict)) or value is ... else f"{name}={value!r}"
                     for name, value in controls.items())


def _controls(kind: str, model: type[BaseModel] | None) -> dict[str, Any]:
    """Return parameter names with their defaults, `...` where a value is required."""
    if model is None:
        return {name: control.default for name, control in animation.CONTROLS[kind].items()}
    return {name: ... if field.is_required() else field.get_default(call_default_factory=True)
            for name, field in model.model_fields.items() if name not in ("kind", "mix")}


def effect_call(kind: str) -> str | None:
    """Write the Python line that applies one built-in effect with its defaults, or None if `effect` lacks it."""
    kinds = _kinds()
    if kind not in kinds:
        return None
    given = [f'image, "{kind}", frame=n, frame_count=total']
    given += [f"{name}={value!r}" for name, value in _controls(kind, kinds[kind]).items()
              if not isinstance(value, (BaseModel, tuple, dict)) and value is not ...]
    return f"clipflow.sdk.effect({', '.join(given)})"


def effect_index(workspace: str | Path | None = None) -> str:
    """List every effect as a call with its defaults, generated from the effect models.

    Args:
        workspace: Project folder whose saved Python effects, and the user's personal ones, are listed too.
    """
    lines = ["# effect(bgr_uint8, kind, frame=0, frame_count=1, mix=1.0, mask=None, **parameters) returns a new picture.",
             "# Sizes and offsets are fractions of the picture, angles are degrees. Grain size is in pixels."]
    for kind, model in sorted(_kinds().items()):
        about = _LOOKS.get(kind) or (getattr(model, "__doc__", "") or "").strip().partition("\n")[0].partition(". ")[0]
        lines.append(f"{kind}({_shown(_controls(kind, model))})" + (f" - {about.rstrip('.')}" if about else ""))
    if workspace is not None and (saved := _saved_lines(workspace)):
        lines.append("# Saved effects. Add workspace='.' to the call. The user approves each one once.")
        lines += saved
    lines.append("# Float RGB [0,1] in clipflow.sdk: pixel_motion_blur(current, previous), "
                 "echo(current, history), trails(current, history). Reset history at cuts.")
    return "\n".join(lines)
