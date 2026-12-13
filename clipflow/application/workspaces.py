"""Store user-selected project roots separately from project files."""

import json
from pathlib import Path

from clipflow.catalog.cache import catalog_lock
from clipflow.infrastructure.json_io import write_json_atomic


def _registry() -> Path:
    folder = Path.home().resolve() / ".clipflow"
    if folder.resolve() != folder:
        raise ValueError("Use a direct ClipFlow configuration directory")
    return folder / "workspaces.json"


def _read() -> dict:
    file = _registry()
    if file.is_symlink():
        raise ValueError("Workspace registry must be a regular file")
    if not file.exists():
        return {}
    entries = json.loads(file.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or not all(
        isinstance(item, dict)
        and isinstance(item.get("path"), str)
        and Path(item["path"]).is_absolute()
        and isinstance(item.get("identity"), list)
        for item in entries.values()
    ):
        raise ValueError("Invalid workspace registry")
    return entries


def _overlap(a: Path, b: Path) -> bool:
    return a.is_relative_to(b) or b.is_relative_to(a)


def _inspect(path: Path) -> dict:
    root = path.resolve(strict=True)
    if not root.is_dir() or root != path or root == root.parent:
        raise ValueError("Choose a direct project directory below the drive root")
    if Path.home().resolve().is_relative_to(root) or _overlap(root, _registry().parent.resolve()):
        raise ValueError("Choose a narrower project directory outside the registry")
    info = root.stat()
    return {"path": str(root), "identity": [info.st_dev, info.st_ino]}


def registered_workspace(name: str) -> Path:
    """Resolve one registration at startup and reject redirected or replaced roots."""
    entries = _read()
    if name not in entries:
        raise ValueError("Unknown workspace name")
    entry = entries[name]
    root = Path(entry["path"])
    if _inspect(root) != entry:
        raise ValueError("Workspace changed. Register the directory again")
    if any(_overlap(root, Path(other["path"])) for key, other in entries.items() if key != name):
        raise ValueError("Registered workspaces overlap")
    return root


def list_workspaces() -> dict:
    """List names and paths without opening any project."""
    return {name: item["path"] for name, item in _read().items()}


def add_workspace(name: str, path: Path) -> Path:
    """Register an existing directory without changing any running server."""
    if not name.strip() or name != name.strip() or not name.isprintable():
        raise ValueError("Choose a nonempty workspace name without surrounding whitespace")
    root = path.expanduser().absolute()
    entry = _inspect(root)
    with catalog_lock(_registry(), "register"):
        entries = _read()
        if name in entries:
            raise ValueError("Workspace name already registered")
        if any(_overlap(root, Path(other["path"])) for other in entries.values()):
            raise ValueError("Registered workspaces overlap")
        entries[name] = entry
        write_json_atomic(_registry(), entries)
    return root


def remove_workspace(name: str) -> None:
    """Remove only the registration, preserving all project files."""
    with catalog_lock(_registry(), "register"):
        entries = _read()
        if name not in entries:
            raise ValueError("Unknown workspace name")
        del entries[name]
        write_json_atomic(_registry(), entries)
