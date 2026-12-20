"""Read the optional local data root without creating directories."""

import os
from pathlib import Path
from typing import Mapping, Optional

from clipflow.infrastructure.json_io import digest_json


def data_root(environ: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """Return the configured absolute root or None when unset or empty.

    :param environ: Variables to read instead of the process environment.
    """
    value = (os.environ if environ is None else environ).get("CLIPFLOW_DATA_DIR")
    if not value:
        return None
    root = Path(value)
    if not root.is_absolute():
        raise ValueError("CLIPFLOW_DATA_DIR must be an absolute path")
    return root


def workspace_id(workspace: Path) -> str:
    """Identify a resolved workspace by its normalized absolute path."""
    return digest_json(os.path.normcase(str(workspace)))


def library_root() -> Optional[Path]:
    """Resolve the configured common library without creating it."""
    override = os.environ.get("CLIPFLOW_LIBRARY_DIR")
    if override:
        root = Path(override).expanduser()
    else:
        data = data_root()
        if data is None:
            return None
        root = data / "library"
    if not root.is_absolute() or root.resolve() != root:
        raise ValueError("Use an absolute library path without redirected directories or files")
    return root


def configured_catalog(workspace: Path) -> Optional[Path]:
    """Return the exact database allowed by the server's storage settings."""
    root = library_root()
    if root is None:
        return None
    path = root / "workspaces" / workspace_id(workspace) / "catalog.sqlite3"
    if path.resolve() != path:
        raise ValueError("Use an absolute library path without redirected directories or files")
    return path


def cache_root(environ: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """Use an explicit cache directory before the data root's cache folder."""
    override = (os.environ if environ is None else environ).get("CLIPFLOW_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    root = data_root(environ)
    return root / "cache" if root else None
