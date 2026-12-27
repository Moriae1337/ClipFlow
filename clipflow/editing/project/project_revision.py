"""Revise saved projects and change frame rate while preserving timing in seconds."""

from pathlib import PurePath
from typing import Union

from clipflow.core.contracts.project import ProjectPlan
from clipflow.core.workspace import Workspace
from clipflow.editing.project.project_render import load_project_plan
from clipflow.picture.rendering.frame_timeline import timeline_video_parts

_FIELDS = {"source_start", "source_end", "speed", "time_map", "interpolation", "effect_stack", "framing"}


def revise_clips(workspace: Workspace, plan: Union[str, ProjectPlan], changes: list[dict]) -> ProjectPlan:
    """Replace selected fields, revalidating the whole project before any rendering.

    Args:
        changes: One object per zero-based clip index with replacement fields.

    Returns:
        A new in-memory plan. The original document and its audio lock remain intact.
    """
    if not isinstance(plan, (str, ProjectPlan)) or not isinstance(changes, list) or not changes:
        raise ValueError("Supply a project JSON path and a nonempty clip_updates list")
    snapshot = load_project_plan(workspace, plan) if isinstance(plan, str) else plan
    data = snapshot.model_dump(mode="json")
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


def prepare_revision(workspace: Workspace, options: dict) -> tuple[dict, bool]:
    """Validate snapshot controls and resolve saved adjustments before the normal project preflight."""
    values = dict(options)
    save = values.pop("save_plan", False)
    if type(save) is not bool:
        raise ValueError("save_plan must be a boolean")
    if "adjustments" in values:
        if not isinstance(values.get("plan"), str):
            raise ValueError("Use adjustments with a saved project path")
        original = load_project_plan(workspace, values["plan"])
        data = original.model_dump(mode="json")
        data["adjustments"] = values.pop("adjustments")
        values["plan"] = ProjectPlan.model_validate(data)
    if save:
        if values.get("render") or not isinstance(values.get("plan"), (dict, ProjectPlan)):
            raise ValueError("save_plan only checks and saves an inline plan. Omit render, then render the returned plan path.")
        plan = ProjectPlan.model_validate(values["plan"])
        data = plan.model_dump(mode="json")
        if values.get("audio_lock") is not None and plan.audio_lock is None:
            data["audio_lock"] = values["audio_lock"]
        values["plan"] = ProjectPlan.model_validate(data)
    return values, save


def save_preflight(workspace: Workspace, plan: Union[dict, ProjectPlan]) -> str:
    """Publish a new snapshot only after successful preflight, leaving earlier revisions untouched."""
    from uuid import uuid4

    from clipflow.core.files import write_json_atomic

    payload = ProjectPlan.model_validate(plan).model_dump(mode="json")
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
