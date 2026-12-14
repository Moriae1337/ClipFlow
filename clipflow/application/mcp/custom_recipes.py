"""Save self-contained visual recipes as immutable, portable workspace snapshots."""

import json
import os
import re
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from clipflow.application.editing.recipe_registry import expand_transition
from clipflow.application.editing.transition_fit import sweep_for_wipe
from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.effect_stack import DisplacementEffect
from clipflow.contracts.plan import PlanTransition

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
        step = PlanTransition(after_clip=0, **self.transition)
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


def _load(ws: Workspace, key: str) -> Snapshot:
    path = _file(ws, key)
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


def save_custom(
    ws: Workspace,
    name: str,
    fps: int,
    transition: Optional[dict],
    stack: Optional[dict],
    frames: Optional[int],
    parent: Optional[str],
    follow_wipe: bool,
) -> dict:
    """Publish a new revision without overwriting a prior snapshot."""
    if (transition is None) == (stack is None) or (stack is None) != (frames is None):
        raise ValueError("Supply transition alone or stack with frames.")
    if parent is not None:
        _load(ws, parent)
    if stack is not None:
        transition = dict(after_clip=0, duration_frames=frames, post=stack)
    step = PlanTransition.model_validate({"after_clip": 0, **transition})
    body = step.model_dump(mode="json", exclude=_PLACEMENT, exclude_none=True)
    recipe = Snapshot(name=name, fps=fps, parent=parent, follow_wipe=follow_wipe, transition=body)
    data = json.dumps(
        recipe.model_dump(mode="json", exclude_none=True), sort_keys=True, ensure_ascii=False, indent=2
    ).encode()
    if len(data) > _LIMIT:
        raise ValueError("Custom recipe exceeds 8 MiB.")
    key = "custom:" + sha256(data).hexdigest()
    dest = _file(ws, key)
    dest.parent.mkdir(exist_ok=True)
    temp = NamedTemporaryFile(dir=dest.parent, delete=False)
    path = Path(temp.name)
    try:
        with temp:
            temp.write(data)
        try:
            os.link(path, dest)
        except FileExistsError:
            _load(ws, key)
    finally:
        path.unlink(missing_ok=True)
    return {**_info(key, recipe), "path": dest.relative_to(ws.root).as_posix()}


def list_custom(ws: Workspace) -> dict:
    """List local snapshots and flag corrupt files separately."""
    folder = ws.root / ".clipflow-recipes"
    if ws.contained(folder) != folder:
        raise ValueError("Redirected recipe directory.")
    items, invalid = [], []
    for path in sorted(folder.glob("*.recipe.json")):
        key = "custom:" + path.name.removesuffix(".recipe.json")
        try:
            items.append(_info(key, _load(ws, key)))
        except (OSError, ValueError):
            invalid.append(path.name)
    return {"recipes": items, "invalid": invalid}


def load_custom(
    ws: Workspace, key: str, frames: int, revision: str, after_clip: Optional[int], as_stack: bool
) -> dict:
    """Expand a verified snapshot through the built-in transition fitter."""
    recipe = _load(ws, key)
    if revision and key[7:] != revision:
        raise ValueError("Recipe revision mismatch.")
    result = {"id": key, "name": recipe.name, "revision": key[7:], "frames": frames}
    return expand_transition(
        recipe.transition, frames, after_clip, as_stack, recipe.follow_wipe, recipe.fps, result
    )
