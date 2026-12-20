"""Resolve shared library defaults and per-user directory overrides."""

import json
from pathlib import Path
from typing import Optional

from clipflow.infrastructure.data_paths import data_root

DEFAULTS = {"sfx": "sfxs", "fonts": "fonts", "overlays": "overlays", "assets": "assets"}


def settings_path() -> Path:
    """Keep user settings outside the active project."""
    path = Path.home().resolve() / ".clipflow" / "assets.json"
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Use a direct ClipFlow asset settings file")
    return path


def read_settings() -> dict:
    path = settings_path()
    if not path.exists():
        return {}
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or not all(
        key in DEFAULTS and isinstance(value, str) and value and Path(value).is_absolute()
        for key, value in entries.items()
    ):
        raise ValueError("Invalid asset directory settings")
    return entries


def validate_directory(path: Path) -> None:
    """Reject broad roots, redirected paths and the settings directory."""
    config = settings_path().parent
    if (
        path == path.parent
        or not path.is_absolute()
        or path.resolve(strict=True) != path
        or not path.is_dir()
        or config.is_relative_to(path)
        or path.is_relative_to(config)
    ):
        raise ValueError("Choose a direct asset folder below the drive or home root")


def default_directory(kind: str) -> Optional[Path]:
    data = data_root()
    return data / DEFAULTS[kind] if data else None


def asset_directory(kind: str) -> Optional[Path]:
    """Never substitute default assets for an unavailable custom library."""
    custom = read_settings().get(kind)
    if custom is None:
        return default_directory(kind)
    path = Path(custom)
    try:
        validate_directory(path)
    except (OSError, ValueError, RuntimeError):
        raise ValueError(f"Configured {kind} library unavailable. Check clipflow assets list.") from None
    return path
