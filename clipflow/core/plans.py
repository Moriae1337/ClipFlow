"""Read validated project plans without resolving media."""

from clipflow.core.contracts.project import ProjectPlan
from clipflow.core.workspace import Workspace


def load_project_plan(ws: Workspace, name: str) -> ProjectPlan:
    """Load a project document."""
    raw = ws.document(name, ".json", 16).read_bytes()
    return ProjectPlan.model_validate_json(raw)
