"""Persist immutable animation snapshots within the configured MCP workspace."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from clipflow.animation.edit import Change, revise, revision
from clipflow.animation.model import Animation
from clipflow.application.mcp.workspace import Workspace


def load_animation(workspace: Workspace, path: str) -> Animation:
    source = workspace.contained(workspace.root / path)
    if not source.name.endswith(".animation.json") or not source.is_file():
        raise ValueError("Expected an existing workspace .animation.json file.")
    if source.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("Animation JSON exceeds 8 MiB.")
    plan = Animation.model_validate_json(source.read_bytes())
    workspace.video(plan.video, allow_generated=True)
    return plan


def snapshot(directory: Path, plan: Animation) -> dict:
    path = directory / "clip.animation.json"
    payload = plan.model_dump_json(indent=2, exclude_none=True).encode()
    if len(payload) > 8 * 1024 * 1024:
        raise ValueError("Animation JSON exceeds 8 MiB.")
    with path.open("xb") as output:
        output.write(payload)
    return {"path": str(path), "revision": revision(plan), "order": [e.id for e in plan.effects]}


def save_animation(workspace: Workspace, plan: Animation) -> dict:
    source = workspace.video(plan.video, allow_generated=True)
    portable = plan.model_copy(update={"video": source.relative_to(workspace.root).as_posix()})
    return snapshot(workspace.create_run("animation_" + uuid4().hex), portable)


def update_animation(workspace: Workspace, path: str, changes: list[Change], expected: str) -> dict:
    plan = load_animation(workspace, path)
    if revision(plan) != expected:
        raise ValueError("Revision mismatch. Inspect the animation before editing.")
    if not changes:
        raise ValueError("At least one change is required.")
    result = save_animation(workspace, revise(plan, changes))
    return {**result, "parent": expected}


def inspect_animation(workspace: Workspace, path: str, frames: list[int]) -> dict:
    plan = load_animation(workspace, path)
    if len(frames) > 64:
        raise ValueError("Inspect up to 64 output frames at once.")
    return {"revision": revision(plan), "plan": plan.model_dump(mode="json", exclude_none=True),
            "samples": [{"frame": i, "seconds": float(i / plan.rate.fps), "active": plan.sample(i)}
                        for i in frames]}


def preview_animation(workspace: Workspace, path: str) -> dict:
    from clipflow.rendering.animation_video import render_video

    plan = load_animation(workspace, path)
    source = workspace.video(plan.video, allow_generated=True)
    run = workspace.create_run("animation_preview_" + uuid4().hex)
    result = render_video(source, run / "preview.mp4", plan)
    return {**result, **snapshot(run, plan)}
