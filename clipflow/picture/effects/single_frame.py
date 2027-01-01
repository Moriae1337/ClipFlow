"""Apply a saved Python effect to one picture and list every ready effect."""

import ast
import inspect
import json
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from clipflow.picture.effects import basic
from clipflow.picture.effects.custom_library import CustomVFXLibrary


def _saved_key(root: Path, name: str) -> str:
    """Resolve shorthand before caching so a new project copy supersedes a personal one."""
    if name.startswith("python:"):
        return name
    if name in basic.EXAMPLES:
        raise ValueError(f"Call clipflow.fx.{name}(image, ...) for this effect.")
    library = CustomVFXLibrary(root)
    for personal in (False, True):
        try:
            return "python:" + library.metadata(name, personal=personal)["revision"]
        except (OSError, ValueError):
            continue
    raise ValueError(f"Unknown effect {name}. Print clipflow.effect_index('.') for names and parameters.")


@lru_cache(maxsize=16)
def _bound(root: Path, key: str, controls: str, fps: float) -> Callable[[np.ndarray, int, int], np.ndarray]:
    """Prepare one saved effect. Its worker still checks the user's approval on every frame."""
    from clipflow.picture.effects.custom_runtime import bind_effect

    return bind_effect(root, key, json.loads(controls), fps)


def effect(image: np.ndarray, kind: str, *, frame: int = 0, frame_count: int = 1, mix: float = 1.0,
           mask: np.ndarray | None = None, workspace: str | Path = ".", fps: float = 30,
           **params: Any) -> np.ndarray:
    """Return a copy of a BGR uint8 picture with one saved effect applied.

    Args:
        kind: Name of an approved Python effect, or its exact `python:<revision>` ID.
        frame: Frame inside the effect, which drives animated parameters.
        frame_count: Length of the effect in frames.
        mix: Strength from 0 (original) to 1.
        mask: H by W uint8 coverage, for example a frame of a ClipFlow mask. 255 applies the effect fully.
        workspace: Project folder whose saved effects, and the user's personal ones, may be used.
        fps: Output rate.

    Raises:
        ValueError: The effect is unknown or not approved, or a parameter is out of range.
    """
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR uint8 picture.")
    weight: Any = mix
    if mask is not None:
        if mask.shape != image.shape[:2] or mask.dtype != np.uint8:
            raise ValueError("Expected a uint8 mask of the picture's size.")
        weight = mix * (mask.astype(np.float32) / 255)[..., None]
    root = Path(workspace).resolve()
    render = _bound(root, _saved_key(root, kind), json.dumps(params, sort_keys=True), float(fps))
    rgb = image[..., ::-1].astype(np.float32) / 255
    # Transparent parts show black, as in a finished render.
    changed = render(np.dstack((rgb, np.ones(rgb.shape[:2], np.float32))), frame, frame_count)[..., :3]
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
    """Write a call with defaults for every saved effect."""
    library, lines = CustomVFXLibrary(workspace), []
    taken: set[str] = set()
    for key, row in sorted(library.effects()[0].items(), key=lambda item: item[1]["slug"]):
        name = row["slug"] if row["slug"] not in taken else key
        taken.add(row["slug"])
        try:
            controls = _written_controls(
                library.verified_source(row["slug"], row["revision"], personal=row["scope"] == "personal"))
        except (ValueError, OSError, SyntaxError):
            continue  # A damaged package cannot run either.
        shown = "".join(f", {field}" if value is ... else f", {field}={value!r}" for field, value in controls.items())
        label = f"{row['slug']} ({row['scope']}) - " if name == key else ""
        lines.append(f'cf.effect(image, "{name}", frame=n, frame_count=total{shown}) - {label}{row["description"]}')
    return lines


def _controls(draw: Callable[..., np.ndarray]) -> str:
    """Write the parameters of a basic effect, leaving out the types that a default value already shows."""
    signature = inspect.signature(draw)
    short = [item if item.default is item.empty and item.name != "image" else item.replace(annotation=item.empty)
             for item in signature.parameters.values()]
    return str(signature.replace(parameters=short, return_annotation=signature.empty))


def effect_index(workspace: str | Path | None = ".") -> str:
    """List every ready effect as a call with its defaults, generated from the code.

    Args:
        workspace: Project folder, defaulting to the current directory. Pass None to omit saved effects.
    """
    lines = ["import clipflow as cf  # BGR uint8 images. Sizes are fractions of the short side."]
    for name in basic.EXAMPLES:
        draw = getattr(basic, name)
        about = (inspect.getdoc(draw) or "").partition("\n")[0].rstrip(".")
        lines.append(f"cf.fx.{name}{_controls(draw)} - {about}")
    if workspace is not None and (saved := _saved_lines(workspace)):
        lines.append("# Saved effects also accept mix (0 to 1) and a uint8 mask. "
                     "The user approves each one once with clipflow vfx-trust.")
        lines += saved
    lines.append("# Float RGB [0,1] in cf.pixel_motion_blur(current, previous), "
                 "cf.echo(current, history), cf.trails(current, history). Reset history at cuts.")
    lines.append("# Write anything else in the edit script in the same form.")
    return "\n".join(lines)
