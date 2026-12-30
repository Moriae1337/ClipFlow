"""The folder a user chose for the current project; its files come before the shared library."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional

from clipflow.core.files import direct, write_json_atomic
from clipflow.core.paths import DEFAULTS, asset_directory

KEY = "CLIPFLOW_PROJECT_DIR"
PREFIX = "project:"
REFERENCE = r"project:[0-9a-f]{8}"


def settings_file() -> Path:
    """Locate the settings file. CLIPFLOW_SETTINGS lets tests and portable setups choose another one."""
    override = os.environ.get("CLIPFLOW_SETTINGS")
    return Path(override) if override else Path.home() / ".clipflow" / "settings.json"


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _known() -> Path:
    return settings_file().with_name("project-folders.json")


def current() -> Optional[tuple[str, Path]]:
    """Return the chosen folder as `("project:<id>", path)`, or `None` when unset or missing.

    The settings file is read on every call, so a change applies to a running agent. Each folder keeps
    its id in `project-folders.json`: an older edit finds its files after another folder is chosen.
    """
    value = _read(settings_file()).get(KEY)
    if not isinstance(value, str) or not Path(value).is_absolute():
        return None
    folder = Path(value).resolve()
    if not folder.is_dir():
        return None
    identity = hashlib.sha256(os.path.normcase(str(folder)).encode("utf-8")).hexdigest()[:8]
    known = _read(_known())
    if known.get(identity) != str(folder):
        try:
            write_json_atomic(_known(), {**known, identity: str(folder)})
        except OSError:
            pass  # only older edits need the record
    return PREFIX + identity, folder


def resolve(reference: str) -> tuple[Path, Path]:
    """Return the root and file of `project:<id>/path`.

    A folder that was moved and chosen again still serves its old references.

    Raises:
        ValueError: Unknown folder, or a path that leaves it.
    """
    name, _, relative = reference.partition("/")
    parts = relative.split("/") if relative else []
    if not re.fullmatch(REFERENCE, name) or any(p in {"", ".", ".."} or ":" in p or "\\" in p for p in parts):
        raise ValueError("Invalid project folder reference")
    chosen = current()
    saved = _read(_known()).get(name.removeprefix(PREFIX))
    roots = [Path(saved)] if isinstance(saved, str) else []
    if chosen and chosen[1] not in roots:
        roots.append(chosen[1])
    for root in roots:
        path = root.joinpath(*parts)
        if path.exists():
            return root, direct(path)
    raise ValueError(f"Project folder file not found: {reference}. Check Project folder in the Live player's Settings.")


def local_media(workspace: Path, kind: str) -> tuple[Path, str]:
    """Use a portable workspace path when no project folder is available."""
    chosen = current()
    if chosen:
        return chosen[1], chosen[0]
    prefix = ".clipflow-library/" + DEFAULTS[kind]
    return workspace / prefix, prefix


def save_location(workspace: Path, kind: str, shared: bool = False) -> tuple[Path, str]:
    """Return where a new `sfx` or `overlays` file goes and the prefix of its reference.

    Args:
        shared: Save to the shared library even when a project folder is chosen.
    """
    if not shared:
        return local_media(workspace, kind)
    root = asset_directory(kind)
    if root is None or root.resolve() != root:
        raise ValueError("Set a global folder in the Live player's Settings before sharing.")
    return root, "shared:" + kind
