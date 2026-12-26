"""Windowed entry point for the desktop ClipFlow Live application."""

import sys

from clipflow.cli import main


def launch() -> int:
    """Start ClipFlow Live without requiring the user to pass a subcommand."""
    args = sys.argv[1:]
    if not args or args[0].startswith("-") or args[0] not in {"live", "blender", "download-model", "sfx-worker"}:
        args = ["live", *args]
    return main(args)


if __name__ == "__main__":
    raise SystemExit(launch())
