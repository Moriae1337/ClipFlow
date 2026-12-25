"""Prepare local clip revisions against a saved project without moving the edit clock."""

from typing import Union

from clipflow.core.contracts.project import ProjectPlan
from clipflow.core.workspace import Workspace
from clipflow.editing.project.project_render import load_project_plan

_FIELDS = {"source_start", "source_end", "speed", "time_map", "interpolation", "effect_stack"}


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
