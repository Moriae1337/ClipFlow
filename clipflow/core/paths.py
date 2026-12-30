"""Locate the shared data folder, models, graphics tools and named assets."""

import os
from pathlib import Path
from typing import Mapping, Optional

from clipflow.core.files import digest_json, direct

LOCAL_CATALOG = ".clipflow-library/catalog.sqlite3"


def data_root(environ: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """Return the configured absolute root or None when unset or empty.

    Args:
        environ: Variables to read instead of the process environment.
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
    return direct(root, "library")


def configured_catalog() -> Optional[Path]:
    """Return the one source database every workspace shares, or `None` without a library."""
    root = library_root()
    return direct(root / "catalog.sqlite3", "library") if root is not None else None


def cache_root(environ: Optional[Mapping[str, str]] = None) -> Optional[Path]:
    """Use an explicit cache directory before the data root's cache folder."""
    override = (os.environ if environ is None else environ).get("CLIPFLOW_CACHE_DIR")
    if override:
        return Path(override).expanduser()
    root = data_root(environ)
    return root / "cache" if root else None


DEFAULTS = {"sfx": "sfxs", "overlays": "overlays", "assets": "assets"}


def asset_directory(kind: str) -> Optional[Path]:
    """The shared `kind` folder inside the data folder, or `None` without one."""
    data = data_root()
    return data / DEFAULTS[kind] if data else None


def _configured_file(name: str) -> Path:
    """Resolve an absolute local file configured by the server."""
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Missing configuration: {name}")

    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path")
    if not path.is_file():
        raise FileNotFoundError(f"Configured file not found: {name}")

    return path.resolve(strict=True)


def hyperframes_paths() -> tuple[Path, Path]:
    """Resolve the configured Node.js and HyperFrames CLI files."""
    node = _configured_file("CLIPFLOW_NODE_EXE")
    cli = _configured_file("CLIPFLOW_HYPERFRAMES_CLI")
    if cli.suffix.lower() not in {".js", ".mjs", ".cjs"}:
        raise ValueError("Expected a HyperFrames CLI script")
    return node, cli


def installed_gsap() -> Optional[Path]:
    """Find the GSAP script that is installed beside HyperFrames."""
    try:
        _, cli = hyperframes_paths()
    except (ValueError, OSError):
        return None
    script = cli.parents[2] / "gsap/dist/gsap.min.js" if len(cli.parents) > 2 else None
    return script if script and script.is_file() else None


def model_directory(override: Optional[str], default: Path, environ: Optional[Mapping[str, str]] = None) -> Path:
    """Prefer the model override, shared store, data root, then the workspace default.

    Args:
        environ: Variables to read instead of the process environment.
    """
    if override is not None:
        return Path(override)
    shared = (os.environ if environ is None else environ).get("CLIPFLOW_MODELS_DIR")
    if shared:
        return Path(shared) / default.name
    root = data_root(environ)
    return root / "models" / default.name if root else default
