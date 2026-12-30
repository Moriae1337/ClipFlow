"""Persist immutable animation snapshots within the configured MCP workspace."""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

from clipflow.core.contracts.animation import Animation, Effect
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


def _fit_interval(effect: Effect, duration: int, frames: int) -> tuple[int, int]:
    """Round source boundaries exactly and preserve single-frame events."""
    end = effect.end or duration
    left = round(Fraction(effect.start * frames, duration))
    if end - effect.start == 1:
        left = min(left, frames - 1)
        return left, left + 1
    right = round(Fraction(end * frames, duration))
    if left >= right:
        raise ValueError(f"{effect.id} collapses on the destination clock. Choose a longer window.")
    return left, right


def recipe(workspace: Workspace, frames: int, path: str, start: int = 0, prefix: str = "") -> dict:
    """Fit the effects of a saved animation to a frame range."""
    source = load_animation(workspace, path)
    if type(start) is not int or start < 0 or type(frames) is not int or frames <= 0 or start + frames > 108000:
        raise ValueError("Choose a nonempty destination within the 108000-frame timeline.")
    rows = []
    for effect in source.effects:
        left, right = _fit_interval(effect, source.frames, frames)
        fitted = Effect.model_validate({**effect.model_dump(), "id": prefix + effect.id,
                                        "start": start + left, "end": start + right})
        rows.append(fitted.model_dump(mode="json", exclude_none=True, exclude_defaults=True))
    return {"effects": rows, "start": start, "end": start + frames}


def needs_masks(plan: Animation) -> list[str]:
    """Name enabled effects bound to tracked masks, which only a Python render can supply."""
    return [e.id for e in plan.effects if e.enabled and e.mask_ref is not None]
