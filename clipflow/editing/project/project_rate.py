"""Move a project to another frame rate. Everything counted in frames keeps its moment in seconds."""

from pathlib import PurePath

from clipflow.core.contracts.project import ProjectPlan
from clipflow.picture.rendering.frame_timeline import timeline_video_parts


def change_rate(plan: ProjectPlan, fps: int) -> ProjectPlan:
    """Return the project at `fps`. Clips and sound are timed in seconds and stay untouched.

    Raises:
        ValueError: If a part follows its media frame by frame, or an interval cannot fit the new rate.
    """
    if fps == plan.fps:
        return plan
    if plan.layers or plan.animation:
        raise ValueError("its layers and animation are made for one frame rate")
    data = plan.model_dump(mode="json")
    ratio = fps / plan.fps
    _scale_offsets([data["edit"]["clips"], data["edit"].get("transitions", [])], ratio)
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


def _scale_offsets(value, ratio: float) -> None:
    """Scale delays between linked effect controls and refuse maps that play one frame per output frame."""
    if isinstance(value, dict):
        # Clips name their footage the same way, but follow it in seconds.
        if "source_start" not in value and (path := value.get("asset_path")) and PurePath(path).suffix.lower() != ".png":
            raise ValueError("a video map in an effect or transition plays one frame per output frame")
        if value.get("offset_frames"):
            value["offset_frames"] = round(value["offset_frames"] * ratio)
        for item in value.values():
            _scale_offsets(item, ratio)
    elif isinstance(value, list):
        for item in value:
            _scale_offsets(item, ratio)


def _scale_transitions(edit: dict, ratio: float) -> None:
    from clipflow.core.contracts.plan import EditPlan

    steps = edit["transitions"] if "transitions" in edit else []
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
