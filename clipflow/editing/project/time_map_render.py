"""Render workspace time maps and editable effects with frame-level review data."""

from uuid import uuid4

from clipflow.core.contracts.effects.effect_stack import EffectStack
from clipflow.core.contracts.effects.surfaces import Slide
from clipflow.core.contracts.effects.warps import DisplacementEffect
from clipflow.core.contracts.plan import EditPlan
from clipflow.core.contracts.retiming import preview_frame
from clipflow.core.workspace import Workspace
from clipflow.editing.review.video_inspection import motion_review
from clipflow.picture.rendering.renderer import render_preview
from clipflow.sound.sound_timeline import save_edit_audio


def _effect_review(plan: EditPlan, fps: int) -> dict:
    """Report zero-based preview frames and actual holds in authored order."""
    clips = [
        {"clip": i, "effects": [op.kind for op in clip.effect_stack.effects]}
        for i, clip in enumerate(plan.clips)
        if clip.effect_stack and clip.effect_stack.effects
    ]
    if not clips and not plan.transitions:
        return {}
    transitions = []
    for step, window in zip(plan.transitions, plan.transition_windows()):
        transitions.append(
            {
                "after_clip": step.after_clip,
                "mode": step.mode,
                **({"post": [op.kind for op in step.post.effects]} if step.post else {}),
                **({"surface": step.surface.kind} if step.surface else {}),
                **({"slide_mode": step.surface.mode} if isinstance(step.surface, Slide) else {}),
                **({"wipe": step.wipe.kind} if step.wipe else {}),
                **({"light_wrap": step.light_wrap.model_dump(mode="json")} if step.light_wrap else {}),
                **(
                    {"blend_mode": step.blend_mode, "blend_matrix": step.blend_matrix}
                    if step.blend_mode != "normal"
                    else {}
                ),
                **(
                    {"matte_mode": step.track_matte.mode, "matte_start_frame": step.track_matte.start_frame}
                    if step.track_matte is not None
                    else {}
                ),
                "start_frame": window.start,
                "cut_frame": window.cut,
                "end_frame_exclusive": window.end,
                "beat_frame": (
                    preview_frame(step.beat_time, plan.music_start, fps)
                    if step.beat_time is not None
                    else None
                ),
                "held_tail": window.held_tail,
                "held_head": window.held_head,
                "review_seconds": [
                    i / fps for i in sorted({window.start, min(window.cut, window.end - 1), window.end - 1})
                ],
            }
        )
    return {"effect_review": {"clips": clips, "transitions": transitions}}


def render_time_map(workspace: Workspace, plan: EditPlan, width: int, height: int, fps: int) -> dict:
    """Resolve workspace media and render into an exclusive output directory."""
    if not (
        plan.transitions
        or any(
            clip.time_map is not None or (clip.effect_stack and clip.effect_stack.effects)
            for clip in plan.clips
        )
    ):
        raise ValueError("Provide a time_map, nonempty effect_stack or transition.")
    if min(width, height, fps) <= 0 or width % 2 or height % 2:
        raise ValueError("Expected positive even dimensions and a positive FPS.")
    if plan.transitions and fps != plan.transition_fps:
        raise ValueError("Output fps differs from transition_fps.")
    effects = _effect_review(plan, fps)

    def map_path(path: str) -> str:
        if not path.lower().endswith(".png"):
            return str(workspace.video(path))
        source = workspace.overlay(path)
        if source.suffix.lower() != ".png":
            raise ValueError("Expected a PNG map.")
        return str(source)

    def resolve_stack(stack: EffectStack) -> EffectStack:
        effects = tuple(
            op.model_copy(update={"asset_path": map_path(op.asset_path)})
            if isinstance(op, DisplacementEffect) and op.asset_path is not None else op
            for op in stack.effects
        )
        return stack.model_copy(update={"effects": effects})

    resolved = plan.model_copy(deep=True)
    for clip in resolved.clips:
        clip.asset_path = str(workspace.video(clip.asset_path))
        if clip.effect_stack is not None:
            clip.effect_stack = resolve_stack(clip.effect_stack)
    steps = []
    for step in resolved.transitions:
        matte = step.track_matte
        if matte is not None and matte.asset_path is not None:
            matte = matte.model_copy(update={"asset_path": map_path(matte.asset_path)})
        steps.append(step.model_copy(update={
            "track_matte": matte,
            "incoming": resolve_stack(step.incoming),
            "outgoing": resolve_stack(step.outgoing),
            "post": resolve_stack(step.post) if step.post else None,
        }))
    resolved.transitions = tuple(steps)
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
        "editable_audio": save_edit_audio(workspace, plan, run),
        **review_data,
        **effects,
        "fps": fps,
        "frame_count": preview_frame(plan.music_end, plan.music_start, fps),
    }
