"""Parse CLI arguments and dispatch to the selected command family."""

import argparse
import logging
import sys
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Optional, cast

from clipflow.setup import api_keys, settings


def build_parser() -> argparse.ArgumentParser:
    """Build command line argument parser."""
    parser = argparse.ArgumentParser(
        prog="clipflow",
        description="ClipFlow: Video editing tools for agents.",
    )
    # argparse accepts callable factories; its stub only accepts parser classes.
    subparsers = parser.add_subparsers(
        dest="command",
        help="Available commands",
        metavar="{live,blender}",
        parser_class=cast(
            type[argparse.ArgumentParser], partial(argparse.ArgumentParser, allow_abbrev=False)
        ),
    )

    live = subparsers.add_parser("live", help="Watch local preview renders or publish a finished MP4.")
    live.add_argument("video", nargs="?", type=Path, help="Open a local video as V0.")
    live.add_argument("--project", type=Path, help="Open a ClipFlow workspace and its output/live history.")
    live.add_argument("--folder", type=Path, default=Path("output/live"), help="Dedicated preview directory.")
    live.add_argument("--begin", metavar="TITLE", help="Start a new preview session; alone it also opens the player.")
    live.add_argument("--status", metavar="TEXT", help="Report the current public task without opening a window.")
    live.add_argument("--phrase", metavar="TEXT",
                      help="Short encouraging line after the session title, also with --begin; opens no window.")
    live.add_argument("--publish", type=Path, metavar="MP4", help="Add a finished revision and exit.")
    live.add_argument("--describe", type=Path, metavar="MP4", help="Describe a published version and exit.")
    live.add_argument("--why", help="With --publish or --describe: what changed, where (seconds) and why.")
    live.add_argument("--at", type=float, help="Mark agent activity in seconds on the latest preview.")
    live.add_argument("--note", help="Public edit note for the agent marker.")
    live.add_argument("--point", nargs=2, type=float, metavar="XY", help="Relative image coordinates from 0 to 1.")
    live.add_argument("--check", action="store_true", help="Check what the player needs and exit.")
    # Accepted for old scripts and agent habits; the Qt player is the only one now.
    live.add_argument("--qt", action="store_true", help=argparse.SUPPRESS)

    blender = subparsers.add_parser("blender", help="Review or run a trusted Blender scene.")
    blender.add_argument("action", choices=["preview", "render", "live"])
    blender.add_argument("--request", type=Path, required=True, help="Workspace JSON request.")
    blender.add_argument("--approve-sha256", help="Execute only the reviewed input digest.")

    # Internal commands used by frozen desktop builds instead of `python -m` or `python -c`.
    download = subparsers.add_parser("download-model")
    download.add_argument("profile")
    worker = subparsers.add_parser("sfx-worker")
    worker.add_argument("workspace")
    worker.add_argument("scope")
    worker.add_argument("mode")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    """Parse a command and dispatch to its owning command family.

    Returns:
        Command exit status, or zero after showing help without a command.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    settings.apply()
    api_keys.apply()
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "download-model":
        return import_module("clipflow.setup.models").main([args.profile])
    if args.command == "sfx-worker":
        import_module("clipflow.sound.sfx.worker").main(args.workspace, args.scope, args.mode)
        return 0
    handlers = {
        "live": ("live", "handle_live"),
        "blender": ("blender", "handle_blender"),
    }
    target = handlers.get(args.command)
    if target is None:
        return 0
    family, handler_name = target
    module = import_module(f"clipflow.agent.{family}_command")
    return getattr(module, handler_name)(args)


if __name__ == "__main__":
    sys.exit(main())
