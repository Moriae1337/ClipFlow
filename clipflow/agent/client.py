"""Connect local diagnostics to the workspace MCP server over stdio."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, TextIO, cast

from clipflow.core.workspace import Workspace

if TYPE_CHECKING:
    from mcp import ClientSession


@contextmanager
def _server_stderr(stream: TextIO | None) -> Iterator[TextIO]:
    """Give the child a file descriptor and replay diagnostics to in-memory streams on exit."""
    if stream is not None:
        try:
            stream.fileno()
        except (AttributeError, OSError, ValueError):
            from shutil import copyfileobj
            from tempfile import TemporaryFile

            with TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as log:
                try:
                    yield cast(TextIO, log)
                finally:
                    log.seek(0)
                    copyfileobj(log, stream)
            return
    # Without a console Python has no stderr. The child then inherits None, which its type hint leaves out.
    yield cast(TextIO, stream)


@asynccontextmanager
async def editing_session(workspace: str | Path, *, timeout: float = 2400) -> AsyncIterator["ClientSession"]:
    """Reuse a local MCP session and its models across calls.

    Args:
        timeout: Maximum seconds per response, including long renders.

    Returns:
        An async context manager yielding an initialized MCP ClientSession.
    """
    import os
    import sys
    from datetime import timedelta

    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    root = Workspace(Path(workspace)).root
    if not isfinite(timeout) or timeout <= 0:
        raise ValueError("Expected a positive timeout in seconds")
    env = {key: value for key, value in os.environ.items()
           if key.startswith("CLIPFLOW_") or key in {
               "HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "TORCH_HOME", "SENTENCE_TRANSFORMERS_HOME",
               "LOCALAPPDATA", "APPDATA", "XDG_CACHE_HOME", "CUDA_VISIBLE_DEVICES",
           }}
    command, module = sys.executable, ["-m", "clipflow.agent.mcp_server"]
    if getattr(sys, "frozen", False):
        # An installed clipflow executable cannot run modules. The server is a separate program beside it.
        command, module = str(Path(command).with_name("clipflow-mcp" + Path(command).suffix)), []
    server = StdioServerParameters(command=command, args=[*module, "--workspace", str(root)], env=env)
    with _server_stderr(sys.stderr) as log:
        async with stdio_client(server, errlog=log) as (reader, writer):
            async with ClientSession(reader, writer, read_timeout_seconds=timedelta(seconds=timeout)) as session:
                await session.initialize()
                yield session
