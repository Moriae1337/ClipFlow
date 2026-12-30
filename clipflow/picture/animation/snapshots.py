"""Persist immutable animation snapshots within the configured MCP workspace."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from clipflow.core.contracts.animation import Animation
from clipflow.core.workspace import Workspace


def revision(plan: Animation) -> str:
    """Return the content digest that names one version of an animation."""
    fields = plan.model_dump(mode="json")
    data = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def load_animation(workspace: Workspace, path: str) -> Animation:
    """Read a workspace animation and check its video.

    Raises:
        ValueError: If the file is missing or larger than 8 MiB.
    """
    plan = Animation.model_validate_json(workspace.document(path, ".animation.json", 8).read_bytes())
    workspace.video(plan.video, allow_generated=True)
    return plan


def snapshot(directory: Path, plan: Animation) -> dict:
    """Write an animation into a new file and return its path, revision and effect order."""
    path = directory / "clip.animation.json"
    payload = plan.model_dump_json(indent=2, exclude_none=True).encode()
    if len(payload) > 8 * 1024 * 1024:
        raise ValueError("Animation JSON exceeds 8 MiB.")
    with path.open("xb") as output:
        output.write(payload)
    return {"path": str(path), "revision": revision(plan), "order": [e.id for e in plan.effects]}


def needs_masks(plan: Animation) -> list[str]:
    """Name enabled effects bound to tracked masks, which only a Python render can supply."""
    return [e.id for e in plan.effects if e.enabled and e.mask_ref is not None]
