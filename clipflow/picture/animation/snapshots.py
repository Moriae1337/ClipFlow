"""Persist immutable animation snapshots within the configured MCP workspace."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from clipflow.core.contracts.animation import Animation
from clipflow.core.workspace import Workspace
from clipflow.picture.animation.cut import Placement, bind_cut, verify_cut
from clipflow.picture.animation.edit import Change, revise, revision


def load_animation(workspace: Workspace, path: str) -> Animation:
    """Read a workspace animation and check its video and cut.

    Raises:
        ValueError: If the file is missing, larger than 8 MiB or bound to a changed cut.
    """
    plan = Animation.model_validate_json(workspace.document(path, ".animation.json", 8).read_bytes())
    workspace.video(plan.video, allow_generated=True)
    verify_cut(workspace, plan)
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


def save_animation(workspace: Workspace, plan: Animation) -> dict:
    """Save an animation as a new snapshot with a workspace-relative video path."""
    source = workspace.video(plan.video, allow_generated=True)
    verify_cut(workspace, plan)
    portable = plan.model_copy(update={"video": source.relative_to(workspace.root).as_posix()})
    return snapshot(workspace.create_run("animation_" + uuid4().hex), portable)


def animate_cut(workspace: Workspace, video: str, edit_plan: str, placements: list[Placement], fps: int) -> dict:
    """Bind effects to the shots of a rendered cut and save the animation."""
    plan = bind_cut(workspace, video, edit_plan, placements, fps)
    assert plan.cut is not None
    return {**save_animation(workspace, plan), "shots": [s.model_dump() for s in plan.cut.shots],
            "base": "Existing rendered cut. Verify the preview matches the edit content."}


def recipe(workspace: Workspace, frames: int, preset: str, path: str, start: int, prefix: str) -> dict:
    """Return a preset or the effects of a saved animation, fitted to a frame range."""
    from clipflow.picture.animation.animation_recipes import expand, transfer

    if bool(preset) == bool(path):
        raise ValueError("Supply one preset name or one animation path.")
    if path:
        source = load_animation(workspace, path)
        effects = transfer(source.effects, source.frames, start, frames, prefix)
    else:
        effects = expand(preset, start, frames, prefix)
    rows = [e.model_dump(mode="json", exclude_none=True, exclude_defaults=True) for e in effects]
    return {"effects": rows, "changes": [
        {"op": "add", "id": row["id"], "fields": {k: v for k, v in row.items() if k != "id"}} for row in rows
    ], "start": start, "end": start + frames}


def update_animation(workspace: Workspace, path: str, changes: list[Change], expected: str) -> dict:
    """Apply changes to the expected revision and save the result as a new snapshot."""
    plan = load_animation(workspace, path)
    if revision(plan) != expected:
        raise ValueError("Revision mismatch. Inspect the animation before editing.")
    if not changes:
        raise ValueError("At least one change is required.")
    result = save_animation(workspace, revise(plan, changes))
    return {**result, "parent": expected}


def inspect_animation(workspace: Workspace, path: str, frames: list[int]) -> dict:
    """Return the plan and the active values on up to 64 output frames."""
    plan = load_animation(workspace, path)
    if len(frames) > 64:
        raise ValueError("Inspect up to 64 output frames at once.")
    return {"revision": revision(plan), "plan": plan.model_dump(mode="json", exclude_none=True),
            "samples": [{"frame": i, "seconds": float(i / plan.rate.fps), "active": plan.sample(i)}
                        for i in frames]}


def preview_animation(workspace: Workspace, path: str, profile: str = "preview") -> dict:
    """Render an animation into a new folder, with a snapshot beside the video."""
    from clipflow.picture.rendering.animation_video import PROFILES, render_video

    plan = load_animation(workspace, path)
    source = workspace.video(plan.video, allow_generated=True)
    if profile not in PROFILES:
        raise ValueError("Unknown render profile.")
    run = workspace.create_run("animation_" + profile + "_" + uuid4().hex)
    result = render_video(source, run / (profile + PROFILES[profile][0]), plan, profile)
    return {**result, **snapshot(run, plan)}


def review_animation(workspace: Workspace, path: str, frames: list[int], omit: list[str]) -> dict:
    """Compare source and processed frames, also without each effect in `omit`."""
    from clipflow.picture.rendering.animation_review import review

    plan = load_animation(workspace, path)
    source = workspace.video(plan.video, allow_generated=True)
    return {**review(source, plan, frames, omit), "revision": revision(plan)}


def check_animation(workspace: Workspace, path: str) -> dict:
    """Check every visible frame value and name the effects no render here can draw."""
    plan = load_animation(workspace, path)
    for e in plan.effects:
        if not e.enabled:
            continue
        for frame in range(e.start, e.end or plan.frames):
            try:
                row = e.sample(frame, plan.frames)
                if e.mask and row is not None:
                    e.mask.sample(row["progress"], width=1, height=1)
            except ValueError as exc:
                raise ValueError(f"{e.id} at frame {frame}: {exc}") from exc
    blocked = needs_masks(plan)
    return {"revision": revision(plan), "supported": not blocked, "needs_mask_frames": blocked,
            "local_profiles": ["preview", "ffv1", "prores"]}


def needs_masks(plan: Animation) -> list[str]:
    """Name enabled effects bound to tracked masks, which only a Python render can supply."""
    return [e.id for e in plan.effects if e.enabled and e.mask_ref is not None]
