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
        metavar="{setup,live,doctor,vfx-trust}",
        parser_class=cast(
            type[argparse.ArgumentParser], partial(argparse.ArgumentParser, allow_abbrev=False)
        ),
    )

    prepare = subparsers.add_parser("setup", help="Prepare a folder of footage and connect an agent to it.")
    prepare.add_argument("folder", type=Path)
    prepare.add_argument("--agent", required=True, choices=("claude", "codex", "gemini", "antigravity"))
    prepare.add_argument("--data", type=Path, help="Shared folder for models and the Library, ~/ClipFlowData by default")

    live = subparsers.add_parser("live", help="Watch and compare the versions of an edit.")
    live.add_argument("video", nargs="?", type=Path, help="Open a local video as V0.")
    live.add_argument("--project", type=Path, help="Open a ClipFlow workspace and its output/live history.")
    live.add_argument("--folder", type=Path, help="Dedicated preview directory.")
    live.add_argument("--check", action="store_true", help="Check what the player needs and exit.")

    doctor = subparsers.add_parser("doctor", help="Check the local MCP server and workspace.")
    doctor.add_argument("--workspace", type=Path, default=Path.cwd())
    doctor.add_argument("--video", help="Check local decoding of workspace video and audio")
    doctor.add_argument("--full", action="store_true", help="Probe local weights, GPU and output access")
    doctor.add_argument("--require-model", action="append", default=[], help="Require a local profile, repeatable")

    vfx = subparsers.add_parser("vfx-trust", help="Manage a Python effect revision for one workspace.")
    vfx.add_argument("action", choices=("allow", "status", "revoke"))
    vfx.add_argument("id")
    vfx.add_argument("--workspace", type=Path, default=Path.cwd())

    # Internal commands used by frozen desktop builds instead of `python -m` or `python -c`.
    register = subparsers.add_parser("setup-mcp")
    register.add_argument("--server", type=Path, required=True)
    register.add_argument("--workspace", type=Path, required=True)
    register.add_argument("--remove", action="store_true")
    download = subparsers.add_parser("download-model")
    download.add_argument("profile")
    worker = subparsers.add_parser("sfx-worker")
    worker.add_argument("workspace")
    worker.add_argument("scope")

    subparsers.add_parser("antigravity-hook")

    return parser


async def _diagnose(args: argparse.Namespace) -> dict:
    """Verify MCP discovery and optionally decode local picture and sound."""
    from clipflow.agent.capabilities import get_capabilities, health_report
    from clipflow.agent.client import editing_session
    from clipflow.agent.project import saved_quality
    from clipflow.core.workspace import Workspace

    required = args.require_model
    async with editing_session(args.workspace) as session:
        tools = sorted(tool.name for tool in (await session.list_tools()).tools)
        ws = Workspace(args.workspace)
        info = health_report(ws) if args.full or required else get_capabilities(ws)
        info["services"] = api_keys.refresh()
        info["configured_agents"] = agents.connected(ws.root)
        if (quality := saved_quality()) is not None:
            info["defaults"] = dict(crf=quality)
        result: dict = dict(tools=tools, context=info, client="local stdio", host_approval="untested")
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
                        and all(info["executables"].values()) and info.get("writable", True))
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


def _setup(args: argparse.Namespace) -> int:
    """Prepare a video folder step by step and stop at the first problem."""
    import asyncio

    from clipflow.agent import project_setup

    step = "Video folder"
    try:
        root = project_setup.check_folder(args.folder)
        print(f"ok  {step}: {root}", flush=True)
        step = "Shared folder"
        print(f"ok  {step}: {project_setup.shared_folder(args.data) or 'kept your models folder'}", flush=True)
        step = "MCP server"  # Its first start also adds the skills and instructions.
        report = asyncio.run(_diagnose(argparse.Namespace(workspace=root, video=None, full=False, require_model=[])))
        if not report["ok"]:
            missing = [name for name, found in report["context"]["executables"].items() if not found]
            raise ValueError(f"Install {', '.join(missing)} first." if missing else "Run `clipflow doctor` for details.")
        print(f"ok  {step}", flush=True)
        step = "Python for scripts"
        print(f"ok  {step}: saved in {project_setup.remember_python(root, args.agent).name}", flush=True)
        step = "Test video"
        project_setup.render_check(root)
        print(f"ok  {step}", flush=True)
        step = "Connection"
        print(f"ok  {step}: {project_setup.connect(root, args.agent)}", flush=True)
    except Exception as exc:
        while causes := getattr(exc, "exceptions", None):
            exc = causes[0]
        print(f"FAILED  {step}: {exc or type(exc).__name__}", file=sys.stderr)
        return 1
    print("Done. Start a new agent session in the video folder to use ClipFlow.")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    """Parse a command and dispatch to its owning command family.

    Returns:
        Command exit status, or zero after showing help without a command.
    """
    # A redirected Windows stream may use a code page that cannot hold the user's paths.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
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
        from clipflow.picture.effects.custom_runtime import manage

        return manage(args)
    if args.command == "download-model":
        return import_module("clipflow.setup.models").main([args.profile])
    settings.apply()
    if args.command == "doctor":
        return _doctor(args)
    if args.command == "setup":
        return _setup(args)
    # The player reads keys on demand in Settings. A slow credential store must not delay playback.
    if args.command != "live":
        api_keys.refresh()
    if args.command == "sfx-worker":
        import_module("clipflow.sound.search.index").main(args.workspace, args.scope)
        return 0
    if args.command == "live":
        from clipflow.agent.live_launch import handle_live

        return handle_live(args)
    raise ValueError(f"Unknown command: {args.command}")


if __name__ == "__main__":
    sys.exit(main())
