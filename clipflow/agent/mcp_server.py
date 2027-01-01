"""Serve one workspace over stdio, keeping the protocol pipes away from child processes and native libraries."""

import argparse
import logging
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from threading import Thread
from typing import TYPE_CHECKING, Optional, TextIO

from clipflow.agent.mcp.server import create_server

if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP
if TYPE_CHECKING:
    from clipflow.core.workspace import Workspace


def isolate_stdin() -> TextIO:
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


def restore_stdin(protocol: TextIO) -> None:
    """Put the protocol input from `isolate_stdin` back on fd 0 and close the private reader."""
    os.dup2(protocol.fileno(), sys.stdin.fileno())
    protocol.close()


def run_stdio(server: "FastMCP") -> None:
    """Keep both Python and native-library chatter off the MCP protocol pipe."""
    import anyio
    from mcp.server.stdio import stdio_server

    original_stdout = sys.stdout
    original_stdout.flush()
    protocol = os.fdopen(os.dup(original_stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), original_stdout.fileno())
    sys.stdout = sys.stderr
    protocol_in = isolate_stdin()

    async def serve() -> None:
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


def _warm_sounds(workspace: "Workspace") -> None:
    """Start local sound indexing without delaying the MCP handshake."""
    try:
        from clipflow.sound.search.search import warm_sounds

        warm_sounds(workspace)
    except Exception:
        logging.exception("Could not prepare SFX indexing. Search can retry on demand.")


def main(argv: Optional[list[str]] = None) -> int:
    """Start a local MCP server with explicit workspace and optional dependencies."""
    parser = argparse.ArgumentParser(description="Control ClipFlow from a connected AI agent.")
    parser.add_argument("--workspace", type=Path, required=True, help="Root containing allowed source media and outputs.")
    args = parser.parse_args(argv)
    from clipflow.setup import api_keys, settings

    settings.apply()  # The agent's own environment still wins over the file.
    api_keys.refresh()  # Keys saved in the player, from the system's credential store.
    from clipflow.core.files import file_lock
    from clipflow.core.workspace import Workspace

    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    try:
        workspace = Workspace(args.workspace)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    with ExitStack() as stack:
        try:
            # Each editor window starts its own server; an older one may still run older code (2026-11-22).
            stack.enter_context(file_lock(args.workspace / "output" / "mcp" / "clipflow", "server"))
        except RuntimeError:
            logging.warning(
                "Another ClipFlow MCP server is sharing this workspace. Use distinct output paths "
                "for concurrent edits and restart all clients after upgrading ClipFlow."
            )
        # Loading SciPy's BLAS DLL first from a tool's worker thread hung the stdio server on Windows
        # (2026-12-21, after the old pipeline that imported it at startup was removed).
        import scipy.signal  # noqa: F401

        try:
            from clipflow.setup.agents import install_skills

            if placed := install_skills(workspace):
                logging.info("Added or updated %d ClipFlow skill files. New agent sessions will read them.", len(placed))
        except (OSError, ValueError):
            logging.exception("Could not add the ClipFlow skills. Editing tools remain available.")
        server = create_server(workspace)
        Thread(target=_warm_sounds, args=(workspace,), daemon=True).start()
        run_stdio(server)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
