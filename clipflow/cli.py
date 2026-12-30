"""Parse CLI arguments and dispatch to the selected command family."""

import argparse
import io
import json
import logging
import sys
from functools import partial
from importlib import import_module
from pathlib import Path
from typing import Optional, cast

from clipflow.setup import agents, api_keys, settings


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
        metavar="{live,doctor,blender,vfx-trust}",
        parser_class=cast(
            type[argparse.ArgumentParser], partial(argparse.ArgumentParser, allow_abbrev=False)
        ),
    )

    live = subparsers.add_parser("live", help="Watch local preview renders or publish a finished MP4.")
    live.add_argument("video", nargs="?", type=Path, help="Open a local video as V0.")
    live.add_argument("--project", type=Path, help="Open a ClipFlow workspace and its output/live history.")
    live.add_argument("--folder", type=Path, help="Dedicated preview directory.")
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

    doctor = subparsers.add_parser("doctor", help="Check the local MCP server and workspace.")
    doctor.add_argument("--workspace", type=Path, default=Path.cwd())
    doctor.add_argument("--video", help="Check local decoding of workspace video and audio")
    doctor.add_argument("--full", action="store_true", help="Probe local weights, GPU and output access")
    doctor.add_argument("--require-model", action="append", default=[], help="Require a local profile, repeatable")

    blender = subparsers.add_parser("blender", help="Review or run a trusted Blender scene.")
    blender.add_argument("action", choices=["preview", "render"])
    blender.add_argument("--request", type=Path, required=True, help="Workspace JSON request.")
    blender.add_argument("--approve-sha256", help="Execute only the reviewed input digest.")

    vfx = subparsers.add_parser("vfx-trust", help="Manage a Python effect revision for one workspace.")
    vfx.add_argument("action", choices=("allow", "status", "revoke"))
    vfx.add_argument("id")
    vfx.add_argument("--workspace", type=Path, default=Path.cwd())

    # Internal commands used by frozen desktop builds instead of `python -m` or `python -c`.
    setup = subparsers.add_parser("setup-mcp")
    setup.add_argument("--server", type=Path, required=True)
    setup.add_argument("--workspace", type=Path, required=True)
    setup.add_argument("--remove", action="store_true")
    download = subparsers.add_parser("download-model")
    download.add_argument("profile")
    worker = subparsers.add_parser("sfx-worker")
    worker.add_argument("workspace")
    worker.add_argument("scope")
    worker.add_argument("mode")

    subparsers.add_parser("antigravity-hook")

    return parser


async def _diagnose(args: argparse.Namespace) -> dict:
    """Verify MCP discovery and optionally decode local picture and sound."""
    from clipflow.agent import project
    from clipflow.agent.capabilities import get_capabilities, health_report
    from clipflow.core.workspace import Workspace
    from clipflow.sdk import editing_session

    required = args.require_model
    async with editing_session(args.workspace) as session:
        tools = sorted(tool.name for tool in (await session.list_tools()).tools)
        ws = Workspace(args.workspace)
        info = health_report(ws) if args.full or required else get_capabilities(ws)
        info["services"] = api_keys.refresh()
        info["configured_agents"] = {
            "codex": agents.codex_status(settings.KEYS)["connected"],
            "claude": agents.claude_status(ws.root)["connected"],
            "gemini": agents.gemini_status(ws.root)["connected"],
        }
        if defaults := project.summary():
            info["defaults"] = defaults
        result = dict(tools=tools, context=info, client="local stdio", host_approval="untested")
        if args.video:
            import av

            try:
                path = ws.video(args.video, allow_generated=True)
                with av.open(str(path)) as media:
                    streams = media.streams
                    result["media"] = bool(streams.video and streams.audio and next(media.decode(video=0), None))
                if result["media"]:
                    with av.open(str(path)) as media:
                        result["media"] = next(media.decode(audio=0), None) is not None
            except (OSError, ValueError, av.FFmpegError):
                result["media"] = False
        result["missing_models"] = [name for name in required
                                    if info.get("models", {}).get(name, {}).get("status") != "present"]
        result["ok"] = ({"prepare_audio", "edit_visuals", "review_edit", "search_online"} == set(tools)
                        and not result["missing_models"] and result.get("media", True)
                        and all(info["executables"].values()) and info.get("writable", True)
                        and not info.get("warning"))
        return result


def _doctor(args: argparse.Namespace) -> int:
    """Report local MCP failures as JSON for callers and support logs."""
    import asyncio

    try:
        result = asyncio.run(_diagnose(args))
    except Exception as exc:
        while causes := getattr(exc, "exceptions", None):
            exc = causes[0]
        result = dict(ok=False, error=type(exc).__name__, detail=str(exc)[:300])
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def main(argv: Optional[list[str]] = None) -> int:
    """Parse a command and dispatch to its owning command family.

    Returns:
        Command exit status, or zero after showing help without a command.
    """
    # Redirected Windows streams can default to a code page that cannot represent the install path.
    if getattr(sys, "frozen", False) and isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "setup-mcp":
        from clipflow.setup.installer import configure

        return configure(args.server, args.workspace, args.remove)
    if args.command == "antigravity-hook":
        from clipflow.agent import antigravity

        return antigravity.main()
    if args.command == "vfx-trust":
        from clipflow.picture.effects.python.runtime import manage

        return manage(args)
    if args.command == "download-model":
        return import_module("clipflow.setup.models").main([args.profile])
    settings.apply()
    if args.command == "doctor":
        return _doctor(args)
    # The player reads keys on demand in Settings. A slow credential store must not delay playback.
    if args.command != "live":
        api_keys.apply()
    if args.command == "sfx-worker":
        import_module("clipflow.sound.sfx.worker").main(args.workspace, args.scope, args.mode)
        return 0
    if args.command == "live":
        from clipflow.agent.live_command import handle_live

        return handle_live(args)
    if args.command == "blender":
        from clipflow.agent.blender_command import handle_blender

        return handle_blender(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
