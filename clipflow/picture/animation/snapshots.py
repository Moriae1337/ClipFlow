"""Persist immutable animation snapshots for project renders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from clipflow.core.contracts.animation import Animation


def revision(plan: Animation) -> str:
    """Return the content digest that names one version of an animation."""
    fields = plan.model_dump(mode="json")
    data = json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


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
