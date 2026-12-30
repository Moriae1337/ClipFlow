"""Revise saved projects and change frame rate while preserving timing in seconds."""

from pathlib import PurePath

from clipflow.core.contracts.project import ProjectPlan
from clipflow.core.workspace import Workspace
from clipflow.picture.rendering.frame_timeline import timeline_video_parts

_FIELDS = {"source_start", "source_end", "speed", "time_map", "interpolation", "effect_stack", "framing"}


def revise_clips(plan: ProjectPlan, changes: list[dict]) -> ProjectPlan:
    """Replace selected fields, revalidating the whole project before any rendering.

    Args:
        changes: One object per zero-based clip index with replacement fields.

    Returns:
        A new in-memory plan. The original document and its audio lock remain intact.
    """
    if not isinstance(changes, list) or not changes:
        raise ValueError("Supply a nonempty clip_updates list")
    data = plan.model_dump(mode="json")
    clips = data["edit"]["clips"]
    seen = set()
    for change in changes:
        if not isinstance(change, dict):
            raise ValueError("Each clip update must be an object")
        index = change.get("index")
        if type(index) is not int or not 0 <= index < len(clips) or index in seen:
            raise ValueError("Use each valid zero-based clip index once")
        seen.add(index)
        fields = set(change) - {"index"}
        if not fields or not fields <= _FIELDS:
            raise ValueError(f"Supply replacement clip fields from {sorted(_FIELDS)}")
        clips[index].update({name: change[name] for name in fields})
    return ProjectPlan.model_validate(data)


def save_preflight(workspace: Workspace, plan: ProjectPlan) -> str:
    """Publish a new snapshot only after successful preflight, leaving earlier revisions untouched."""
    from uuid import uuid4

    from clipflow.core.files import write_json_atomic

    payload = plan.model_dump(mode="json")
    path = workspace.create_run("preflight-" + uuid4().hex) / "project.json"
    write_json_atomic(path, payload, overwrite=False)
    return path.relative_to(workspace.root).as_posix()


def change_rate(plan: ProjectPlan, fps: int) -> ProjectPlan:
    """Return the project at `fps`. Clips and sound are timed in seconds and stay untouched.

    Raises:
        ValueError: If a part follows its media frame by frame, or an interval cannot fit the new rate.
    """
    if fps == plan.fps:
        return plan
    if plan.animation:
        raise ValueError("its animations are made for one frame rate")
    data = plan.model_dump(mode="json")
    ratio = fps / plan.fps
    for step in plan.edit.transitions:
        matte = step.track_matte
        if matte and matte.asset_path and PurePath(matte.asset_path).suffix.lower() != ".png":
            raise ValueError("a video matte plays one frame per output frame")
    if plan.edit.transition_fps:
        data["edit"]["transition_fps"] = fps
        _scale_transitions(data["edit"], ratio)
    total = timeline_video_parts(plan.edit, fps)[1]
    for grade in data["adjustments"]:
        grade["start"] = min(round(grade["start"] * ratio), total - 1)
        if grade["end"] is not None:
            grade["end"] = min(max(round(grade["end"] * ratio), grade["start"] + 1), total)
    for marker in data["markers"]:
        marker["frame"] = min(round(marker["frame"] * ratio), total - 1)
    return ProjectPlan.model_validate(dict(data, fps=fps))


def _scale_transitions(edit: dict, ratio: float) -> None:
    from clipflow.core.contracts.plan import EditPlan

    steps = edit.get("transitions", [])
    lengths = [max(1, round(step["duration_frames"] * ratio)) for step in steps]
    for step in steps:
        for handle in ("left_tail", "right_head"):
            step[handle] = int(step[handle] * ratio + 1e-9)
    for shorter in range(3):  # Rounded handles can be a frame too short for the rounded length.
        for step, length in zip(steps, lengths):
            step["duration_frames"] = max(1, length - shorter)
        try:
            EditPlan.model_validate(edit)
            return
        except ValueError:
            if shorter == 2:
                raise
