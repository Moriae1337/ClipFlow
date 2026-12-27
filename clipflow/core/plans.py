"""Read validated project and composition plans without resolving media."""

import json

from clipflow.core.contracts.composition import Composition
from clipflow.core.contracts.project import ProjectPlan
from clipflow.core.workspace import Workspace


def load_project_plan(ws: Workspace, name: str, *, allow_edit_snapshot: bool = False) -> ProjectPlan:
    """Load a project document, optionally accepting a timed edit snapshot for inspection."""
    raw = ws.document(name, ".json", 16).read_bytes()
    if allow_edit_snapshot:
        data = json.loads(raw)
        if isinstance(data, dict) and "edit" not in data and data.get("transition_fps"):
            return ProjectPlan.model_validate(dict(edit=data, fps=data["transition_fps"]))
    return ProjectPlan.model_validate_json(raw)


def load_composition_plan(ws: Workspace, name: str) -> Composition:
    """Load a composition document without resolving its media."""
    return Composition.model_validate_json(ws.document(name, ".composition.json", 8).read_bytes())
