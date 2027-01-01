"""Retime, reverse or reframe shots and report where interpolated motion needs a look."""

from typing import Any
from uuid import uuid4

from clipflow.core.contracts.plan import EditPlan
from clipflow.core.workspace import Workspace
from clipflow.picture.rendering.clip_renderer import render_clips
from clipflow.picture.rendering.enhance.interpolation import InterpolationSession


def motion_report(plan: EditPlan, session: InterpolationSession, fps: int = 30) -> dict[str, Any]:
    """Describe how the retimed clips of a rendered plan were drawn, with advice for suspicious ones."""
    clips = []
    for i, row in session.clips.items():
        clip = plan.clips[i]
        notes = []
        if row["frames"] and row["duplicates"] * 2 >= row["frames"]:
            if getattr(clip, "interpolation", None) == "off":
                notes.append("Repeated timestamps. For continuous motion within one shot, compare interpolation "
                             "'rife' on the same time map. Keep intentional holds.")
            else:
                notes.append("Check for stutter. Try a faster curve or a more active source interval.")
        elif row["decisions"]["repeat"] * 2 > row["frames"]:
            notes.append("Many source pairs look alike. Check motion before slowing further.")
        if row["issues"]["local_warp"]:
            notes.append("Local edge distortion suspected. Frames with this warning were retained.")
        if row["issues"]:
            notes.append("Inspect flagged frames. Try off or shorten the ramp if edges double or bend.")
        if row["decisions"]["missing_weights"]:
            notes.append("No local interpolation weights. Original frames held.")
        if row["decisions"]["missing_dependency"]:
            notes.append("Install clipflow[interpolation] for local inference. Original frames held.")
        for sample in row["samples"]:
            sample["preview_seconds"] = round(sample["frame"] / fps, 6)
        clips.append(dict(clip=i, **row, notes=notes,
                          grid_offset_ms=round((row["first"] / fps + plan.timeline_start - clip.timeline_start) * 1000, 3)))
    return dict(mapped_decisions=dict(session.counts), motion_review=clips)


def prepare_video(workspace: Workspace, plan: EditPlan, width: int = 1280, height: int = 720, fps: int = 30) -> dict:
    """Resolve workspace media and render a silent video into an exclusive output directory."""
    if not any(clip.framing or clip.time_map for clip in plan.clips):
        raise ValueError("Provide a time_map or framing.")
    if min(width, height, fps) <= 0 or width % 2 or height % 2:
        raise ValueError("Expected positive even dimensions and a positive FPS.")
    resolved = plan.model_copy(deep=True)
    for clip in resolved.clips:
        clip.asset_path = str(workspace.video(clip.asset_path))
    run = workspace.create_run("time-map-" + uuid4().hex)
    output = run / "preview.mp4"
    snapshot = run / "preview.edit_plan.json"
    snapshot.write_text(plan.model_dump_json(indent=2), encoding="utf-8")
    session = InterpolationSession()
    render_clips(resolved, output, width, height, fps, session)
    return {
        "output": output.relative_to(workspace.root).as_posix(),
        "plan": snapshot.relative_to(workspace.root).as_posix(),
        **(motion_report(resolved, session, fps) if session.clips else {}),
        "fps": fps,
        "frame_count": plan.frame_at(plan.timeline_end, fps),
    }
