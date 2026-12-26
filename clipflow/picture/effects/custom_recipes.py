"""Save self-contained visual recipes as immutable, portable workspace snapshots."""

import json
import re
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from clipflow.core.contracts.effects.visual_recipe import TimedRecipe
from clipflow.core.contracts.effects.warps import DisplacementEffect
from clipflow.core.contracts.plan import PlanTransition
from clipflow.core.files import publish_new
from clipflow.core.workspace import Workspace
from clipflow.picture.effects import personal
from clipflow.picture.effects.effect_recipes import expand_recipe, visual_identity
from clipflow.picture.effects.transition_fit import sweep_for_wipe

_LIMIT = 8 * 1024 * 1024
_ID = r"custom:[0-9a-f]{64}"
_PLACEMENT = {"after_clip", "beat_time", "left_tail", "right_head", "shortage"}


class Snapshot(BaseModel):
    """Store authored timing and editable operations without source bindings."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal["clipflow.visual/1"] = "clipflow.visual/1"
    name: str = Field(min_length=1, max_length=100, pattern=r"\S")
    fps: int = Field(strict=True, gt=0)
    parent: Optional[str] = Field(default=None, pattern="^" + _ID + "$")
    follow_wipe: StrictBool = False
    transition: dict

    @model_validator(mode="after")
    def validate_body(self):
        if _PLACEMENT.intersection(self.transition):
            raise ValueError("Recipe contains placement fields.")
        step = TimedRecipe.model_validate(self.transition)
        if not 3 <= step.duration_frames <= 108000:
            raise ValueError("Author a recipe on 3 to 108000 frames.")
        ops = [op for stack in (step.incoming, step.outgoing, step.post) if stack for op in stack.effects]
        if step.mode == "cut" and not ops:
            raise ValueError("A plain cut has no effects to save.")
        if (step.track_matte and step.track_matte.asset_path) or any(
            isinstance(op, DisplacementEffect) and op.asset_path for op in ops
        ):
            raise ValueError("Custom recipes require self-contained maps and mattes.")
        if self.follow_wipe:
            sweep_for_wipe(step)
        return self


def _file(ws: Workspace, key: str) -> Path:
    if not re.fullmatch(_ID, key):
        raise ValueError("Invalid custom recipe ID.")
    candidate = ws.root / ".clipflow-recipes" / (key[7:] + ".recipe.json")
    if ws.contained(candidate.parent) != candidate.parent or ws.contained(candidate) != candidate:
        raise ValueError("Redirected recipe path.")
    return candidate


def load_recipe(ws: Workspace, key: str) -> Snapshot:
    path = _file(ws, key)
    if not path.exists() and key[7:] in personal.keys("vfx"):
        return Snapshot.model_validate_json(personal.read("vfx", key[7:])[0])
    if not path.is_file() or path.stat().st_size > _LIMIT:
        raise ValueError("Missing or oversized custom recipe.")
    data = path.read_bytes()
    if sha256(data).hexdigest() != key[7:]:
        raise ValueError("Modified custom recipe.")
    return Snapshot.model_validate_json(data)


def _info(key: str, recipe: Snapshot) -> dict:
    return dict(
        id=key,
        revision=key[7:],
        name=recipe.name,
        parent=recipe.parent,
        frames=recipe.transition["duration_frames"],
        fps=recipe.fps,
    )


def detached_body(step: PlanTransition) -> dict:
    """Strip only project-specific bindings, keeping the visual timing and alignment."""
    return step.model_dump(mode="json", exclude=_PLACEMENT, exclude_none=True)


def save_custom(
    ws: Workspace,
    name: str,
    fps: int,
    transition: Optional[dict],
    stack: Optional[dict],
    frames: Optional[int],
    parent: Optional[str],
    follow_wipe: bool,
    visual: Optional[dict] = None,
    keep_variant: bool = False,
) -> dict:
    """Publish a new revision without overwriting a prior snapshot."""
    if sum(x is not None for x in (transition, stack, visual)) != 1 or (frames is None) != (
        transition is not None
    ):
        raise ValueError("Supply transition alone or stack with frames. A visual recipe also needs frames.")
    if parent is not None:
        load_recipe(ws, parent)
    if transition is not None:
        step = PlanTransition.model_validate({"after_clip": 0, **transition})
        body = detached_body(step)
    else:
        operations = {"post": stack} if stack is not None else visual or {}
        if "duration_frames" in operations:
            raise ValueError("Pass duration through frames only.")
        timed = TimedRecipe.model_validate(dict(operations, duration_frames=frames))
        body = timed.model_dump(mode="json", exclude_none=True)
    recipe = Snapshot(name=name, fps=fps, parent=parent, follow_wipe=follow_wipe, transition=body)
    data = json.dumps(
        recipe.model_dump(mode="json", exclude_none=True), sort_keys=True, ensure_ascii=False, indent=2
    ).encode()
    if len(data) > _LIMIT:
        raise ValueError("Custom recipe exceeds 8 MiB.")
    key = "custom:" + sha256(data).hexdigest()
    dest = _file(ws, key)
    from clipflow.picture.effects.checks import recipe_check

    report = None
    identity = visual_identity(TimedRecipe.model_validate(body), fps, follow_wipe)
    if not dest.exists() and not keep_variant:
        for row in list_custom(ws, include_usage=True)["recipes"]:
            if row["identity"] == identity and row["parent"] == parent:
                key = row["id"]
                dest = _file(ws, key)
                recipe = load_recipe(ws, key)
                report = dict(status="reused", id=key, reason="Identical recipe settings and timing.")
                if dest.is_file():
                    return dict(
                        **_info(key, recipe),
                        path=dest.relative_to(ws.root).as_posix(),
                        duplicate_check=report,
                    )
                data, _ = personal.read("vfx", key[7:])
                break
    if report is None:
        report = recipe_check(ws, key, recipe)
    dest.parent.mkdir(exist_ok=True)
    temp = NamedTemporaryFile(dir=dest.parent, delete=False)
    path = Path(temp.name)
    try:
        with temp:
            temp.write(data)
        try:
            publish_new(path, dest)
        except FileExistsError:
            load_recipe(ws, key)
    finally:
        path.unlink(missing_ok=True)
    return {**_info(key, recipe), "path": dest.relative_to(ws.root).as_posix(), "duplicate_check": report}


def publish_visual(ws, options):
    """Promote a validated local stack or transition without changing its ID."""
    request = personal.Publication.model_validate(options)
    path = _file(ws, request.recipe_id)
    if not path.is_file():
        raise ValueError("Save the visual recipe locally first.")
    load_recipe(ws, request.recipe_id)
    return personal.publish(request, path.read_bytes())


def list_custom(ws: Workspace, *, include_usage: bool = False) -> dict:
    """List local and personal snapshots and flag corrupt files separately."""

    def describe(key, recipe):
        info = _info(key, recipe)
        if include_usage:
            timed = TimedRecipe.model_validate(recipe.transition)
            info["usage"] = timed.usage
            info["identity"] = visual_identity(timed, recipe.fps, recipe.follow_wipe)
        return info

    folder = ws.root / ".clipflow-recipes"
    if ws.contained(folder) != folder:
        raise ValueError("Redirected recipe directory.")
    items, invalid = [], []
    for path in sorted(folder.glob("*.recipe.json")):
        key = "custom:" + path.name.removesuffix(".recipe.json")
        try:
            items.append(describe(key, load_recipe(ws, key)))
        except (OSError, ValueError):
            invalid.append(path.name)
    local = {item["id"]: item for item in items}
    for digest in personal.keys("vfx"):
        key = "custom:" + digest
        try:
            raw, labels = personal.read("vfx", digest)
            if key in local:
                local[key].update(labels)
            elif not _file(ws, key).exists():
                items.append(dict(describe(key, Snapshot.model_validate_json(raw)), **labels))
        except (OSError, ValueError):
            invalid.append("personal/" + digest)
    return {"recipes": items, "invalid": invalid}


def load_custom(
    ws: Workspace, key: str, frames: int, revision: str, after_clip: Optional[int], as_stack: bool
) -> dict:
    """Expand a verified snapshot through the built-in transition fitter."""
    recipe = load_recipe(ws, key)
    if revision and key[7:] != revision:
        raise ValueError("Recipe revision mismatch.")
    result = {"id": key, "name": recipe.name, "revision": key[7:], "frames": frames}
    return expand_recipe(
        TimedRecipe.model_validate(recipe.transition),
        frames,
        after_clip,
        as_stack,
        recipe.follow_wipe,
        recipe.fps,
        result,
    )
