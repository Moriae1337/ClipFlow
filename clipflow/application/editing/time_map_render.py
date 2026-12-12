"""Render a workspace-scoped time map with an inspectable decision summary."""

from uuid import uuid4

from clipflow.application.mcp.workspace import Workspace
from clipflow.contracts.plan import EditPlan
from clipflow.contracts.retiming import preview_frame
from clipflow.application.editing.motion_review import motion_review
from clipflow.rendering.renderer import render_preview


def render_time_map(workspace: Workspace, plan: EditPlan, width: int, height: int, fps: int) -> dict:
    """Resolve workspace media and render into an exclusive output directory."""
    if not any(clip.time_map is not None for clip in plan.clips):
        raise ValueError("Provide at least one clip with a time_map.")
    if min(width, height, fps) <= 0 or width % 2 or height % 2:
        raise ValueError("Expected positive even dimensions and a positive FPS.")
    resolved = plan.model_copy(deep=True)
    for clip in resolved.clips:
        clip.asset_path = str(workspace.video(clip.asset_path))
    resolved.music_path = str(workspace.audio(plan.music_path))
    for line in resolved.dialogue_overlays:
        line.asset_path = str(workspace.audio(line.asset_path))
    run = workspace.create_run("time-map-" + uuid4().hex)
    output = run / "preview.mp4"
    snapshot = run / "preview.edit_plan.json"
    snapshot.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    with motion_review(resolved, fps) as review_data:
        render_preview(resolved, str(output), width, height, fps)
    return {
        "output": output.relative_to(workspace.root).as_posix(),
        "plan": snapshot.relative_to(workspace.root).as_posix(),
        **review_data,
        "fps": fps,
        "frame_count": preview_frame(plan.music_end, plan.music_start, fps),
    }
