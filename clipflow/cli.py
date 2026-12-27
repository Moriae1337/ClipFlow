"""Parse CLI arguments and dispatch to the selected command family."""

import argparse
import json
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
        metavar="{live,doctor,blender,graphics-trust,vfx-trust}",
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

    doctor = subparsers.add_parser("doctor", help="Check the local MCP server and workspace.")
    doctor.add_argument("--workspace", type=Path, default=Path.cwd())
    doctor.add_argument("--video", help="Workspace video with audio and at least one second of media")
    doctor.add_argument("--full", action="store_true", help="Probe local weights, GPU and output access")
    doctor.add_argument("--require-model", action="append", default=[], help="Require a local profile, repeatable")

    blender = subparsers.add_parser("blender", help="Review or run a trusted Blender scene.")
    blender.add_argument("action", choices=["preview", "render", "live"],
                         help="With Graphics trust enabled, live batches run immediately.")
    blender.add_argument("--request", type=Path, required=True, help="Workspace JSON request.")
    blender.add_argument("--approve-sha256", help="Execute only the reviewed input digest.")

    vfx = subparsers.add_parser("vfx-trust", help="Manage a Python effect revision for one workspace.")
    vfx.add_argument("action", choices=("allow", "status", "revoke"))
    vfx.add_argument("id")
    vfx.add_argument("--workspace", type=Path, default=Path.cwd())

    trust = subparsers.add_parser("graphics-trust", help="Manage Graphics trust for all projects.")
    trust.add_argument("action", choices=["status", "allow", "revoke"], nargs="?", default="status")

    # Internal commands used by frozen desktop builds instead of `python -m` or `python -c`.
    download = subparsers.add_parser("download-model")
    download.add_argument("profile")
    worker = subparsers.add_parser("sfx-worker")
    worker.add_argument("workspace")
    worker.add_argument("scope")
    worker.add_argument("mode")

    return parser


async def _diagnose(args: argparse.Namespace) -> dict:
    """Verify discovery, invocation and optional paired media transport through stdio."""
    from clipflow.sdk import editing_session

    required = args.require_model
    async with editing_session(args.workspace) as session:
        tools = sorted(tool.name for tool in (await session.list_tools()).tools)
        context = await session.call_tool("project_context", {"guide_for": "health"} if args.full or required else {})
        if context.isError:
            raise RuntimeError("project_context failed in the local stdio client")
        info = json.loads(context.content[0].text)
        result = dict(tools=tools, context=info, client="local stdio", host_approval="untested")
        if args.video:
            response = await session.call_tool("review_edit", {
                "action": "sync", "options": {"video": args.video, "start": 0, "end": 1, "frames": 2}
            })
            media = {p.type for p in response.content if getattr(p, "data", None)}
            result["media"] = not response.isError and {"image", "audio"} <= media
        result["missing_models"] = [name for name in required
                                    if info.get("models", {}).get(name, {}).get("status") != "present"]
        result["ok"] = ({"project_context", "inspect_scene", "review_edit", "export_edit"} <= set(tools)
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
        while getattr(exc, "exceptions", None):
            exc = exc.exceptions[0]
        result = dict(ok=False, error=type(exc).__name__, detail=str(exc)[:300])
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


def _graphics_trust(args: argparse.Namespace) -> int:
    """Require interactive consent before enabling Graphics trust for all projects."""
    from clipflow.core import graphics_trust

    try:
        if args.action == "allow" and not graphics_trust.allowed():
            if not sys.stdin or not sys.stdin.isatty() or not sys.stdout.isatty():
                print("Enable Graphics trust in ClipFlow Live or an interactive terminal.", file=sys.stderr)
                return 1
            print(graphics_trust.WARNING)
            if input("Type ALLOW ALL to trust graphics in all projects: ") != "ALLOW ALL":
                print("Cancelled.")
                return 1
            graphics_trust.allow()
        elif args.action == "revoke":
            graphics_trust.revoke()
        print("Graphics trust for all projects: " + ("allowed" if graphics_trust.allowed() else "off"))
        return 0
    except (EOFError, OSError, ValueError, RuntimeError) as error:
        print(f"Cannot manage graphics trust: {error}", file=sys.stderr)
        return 1


def main(argv: Optional[list[str]] = None) -> int:
    """Parse a command and dispatch to its owning command family.

    Returns:
        Command exit status, or zero after showing help without a command.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 0
    if args.command == "doctor":
        return _doctor(args)
    if args.command == "graphics-trust":
        return _graphics_trust(args)
    if args.command == "vfx-trust":
        from clipflow.picture.effects.python.runtime import manage

        return manage(args)
    settings.apply()
    # The player reads keys on demand in Settings. A slow credential store must not delay playback.
    if args.command != "live":
        api_keys.apply()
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
