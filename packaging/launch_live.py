"""Windowed entry point for the desktop ClipFlow Live application."""

import os
import sys
from pathlib import Path

from clipflow.cli import main


def desktop_workspace() -> Path:
    """Use a per-user workspace when Finder or the Linux desktop starts Live."""
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/ClipFlow/Workspace"
    data = Path(os.environ.get("XDG_DATA_HOME", ""))
    if not data.is_absolute():
        data = Path.home() / ".local/share"
    return data / "clipflow/workspace"


def launch() -> int:
    """Start ClipFlow Live without requiring the user to pass a subcommand."""
    args = sys.argv[1:]
    if args and args[0] in {"live", "blender", "download-model", "sfx-worker"}:
        return main(args)
    desktop = not args or (len(args) == 1 and not args[0].startswith("-"))
    if desktop and getattr(sys, "frozen", False) and sys.platform in {"darwin", "linux"}:
        if args:
            args = [str(Path(args[0]).absolute())]
        workspace = desktop_workspace()
        workspace.mkdir(parents=True, exist_ok=True)
        os.chdir(workspace)
    return main(["live", *args])


if __name__ == "__main__":
    raise SystemExit(launch())
