"""Remember explicit consent for graphics operations across a user's projects."""

import json
import os
from pathlib import Path

from clipflow.core.files import direct, write_json_atomic
from clipflow.core.project_folder import settings_file

WARNING = (
    "For every current and future project in this profile, ClipFlow can run Blender Python and "
    "HyperFrames JavaScript, inspect .blend files, edit copies and start Blender Live without asking again. "
    "This includes imported scenes and Blender Live batches run from the terminal. "
    "Scripts run with your permissions and can access files outside the project and the network. "
    "Blender files can reference external resources. "
    "Only allow this if you trust everyone who can supply scenes."
)


def record_path() -> Path:
    """Keep the grant separate from the editable settings and project files."""
    settings = settings_file()
    if not settings.is_absolute():
        raise ValueError("Graphics trust needs an absolute settings path.")
    record = settings.parent.resolve() / "graphics-trust.json"
    if record == settings.resolve():
        raise ValueError("Use a separate settings file for ClipFlow.")
    return direct(record, "graphics trust")


def _grant(record: Path) -> dict:
    return {
        "scope": "all-projects",
        "home": os.path.normcase(str(Path.home().resolve())),
        "profile": os.path.normcase(str(record.parent)),
    }


def allowed(workspace: Path | None = None) -> bool:
    """Check consent on every request, ignoring missing, damaged or workspace-supplied grants."""
    try:
        record = record_path()
        if workspace is not None and record.is_relative_to(direct(workspace)):
            return False
        return json.loads(record.read_text(encoding="utf-8")) == _grant(record)
    except (OSError, ValueError, RuntimeError):
        return False


def allow() -> None:
    """Persist an explicit user decision from Live or the interactive CLI."""
    record = record_path()
    write_json_atomic(record, _grant(record))


def revoke() -> None:
    """Return all projects to the standard approval checks for future requests."""
    record_path().unlink(missing_ok=True)
