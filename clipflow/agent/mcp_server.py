"""Start the local MCP process and own application-job shutdown."""

import argparse
import logging
import os
import sys
from contextlib import ExitStack
from pathlib import Path

from clipflow.agent.mcp.server import create_server


def isolate_stdin():
    """Return a private reader of the protocol input and point fd 0 at the null device.

    Child processes started without an explicit `stdin` then inherit the null device instead of the
    protocol pipe, so a tool such as FFmpeg cannot read or wait on client messages.
    Whisper's FFmpeg sat idle for 201 s until the client sent its next request.

    Returns:
        A text stream for the protocol input; `restore_stdin` puts it back on fd 0.
    """
    descriptor = sys.stdin.fileno()
    protocol = os.fdopen(os.dup(descriptor), "r", encoding="utf-8", errors="replace")
    null = os.open(os.devnull, os.O_RDONLY)
    try:
        os.dup2(null, descriptor)
    finally:
        os.close(null)
    return protocol


def restore_stdin(protocol) -> None:
    """Put the protocol input from `isolate_stdin` back on fd 0 and close the private reader."""
    os.dup2(protocol.fileno(), sys.stdin.fileno())
    protocol.close()


def run_stdio(server) -> None:
    """Keep both Python and native-library chatter off the MCP protocol pipe."""
    import anyio
    from mcp.server.stdio import stdio_server

    original_stdout = sys.stdout
    original_stdout.flush()
    protocol = os.fdopen(os.dup(original_stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), original_stdout.fileno())
    sys.stdout = sys.stderr
    protocol_in = isolate_stdin()

    async def serve():
        async with stdio_server(stdin=anyio.wrap_file(protocol_in), stdout=anyio.wrap_file(protocol)) as (read, write):
            # FastMCP's default transport uses stdin and stdout; explicit streams isolate them.
            low_level = server._mcp_server
            await low_level.run(read, write, low_level.create_initialization_options())

    try:
        anyio.run(serve)
    finally:
        restore_stdin(protocol_in)
        sys.stdout = original_stdout
        os.dup2(protocol.fileno(), original_stdout.fileno())
        protocol.close()


def main(argv=None) -> int:
    """Start a local MCP server with explicit workspace and optional dependencies."""
    parser = argparse.ArgumentParser(description="Control ClipFlow from a connected AI agent.")
    parser.add_argument("--workspace", type=Path, required=True, help="Root containing allowed source media and outputs.")
    parser.add_argument("--compact", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    from clipflow.setup import api_keys, settings

    settings.apply()  # The agent's own environment still wins over the file.
    api_keys.apply()  # Keys saved in the player, from the system's credential store.
    from clipflow.agent.jobs import EditJobs
    from clipflow.core.workspace import Workspace
    from clipflow.source.catalog.catalog_cache import catalog_lock

    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    try:
        workspace = Workspace(args.workspace)
        workspace.detached_sfx = True
        jobs = EditJobs(workspace)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    with ExitStack() as stack:
        try:
            # Each editor window starts its own server; an older one may still run older code (2026-11-22).
            stack.enter_context(catalog_lock(args.workspace / "output" / "mcp" / "clipflow", "server"))
        except RuntimeError:
            jobs.warning = (
                "Another ClipFlow MCP server is running in this workspace and may run older code; "
                "restart the editor so only one remains."
            )
            logging.warning(jobs.warning)
        # Loading SciPy's BLAS DLL first from a tool's worker thread hung the stdio server on Windows
        # (2026-12-21, after the old pipeline that imported it at startup was removed).
        import scipy.signal  # noqa: F401

        try:
            from clipflow.setup.project_skills import install_skills

            if placed := install_skills(workspace):
                logging.info("Added or updated %d ClipFlow skill files. New agent sessions will read them.", len(placed))
        except (OSError, ValueError):
            logging.exception("Could not add the ClipFlow skills. Editing tools remain available.")
        try:
            server = create_server(jobs)
            try:
                if workspace.cache_path("clap", "index-v1").is_file():
                    from clipflow.sound.sfx.sound_cues import resume_sfx

                    resume_sfx(workspace)
            except Exception:
                logging.exception("Could not restore SFX indexing. Other editing tools remain available.")
            run_stdio(server)
        finally:
            jobs.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
