"""Isolate MCP protocol stdout from Python and native-library chatter."""

import os
import sys


def run_stdio(server) -> None:
    """Keep both Python and native-library chatter off the MCP protocol pipe."""
    import anyio
    from mcp.server.stdio import stdio_server

    original_stdout = sys.stdout
    original_stdout.flush()
    protocol = os.fdopen(os.dup(original_stdout.fileno()), "w", encoding="utf-8", buffering=1)
    os.dup2(sys.stderr.fileno(), original_stdout.fileno())
    sys.stdout = sys.stderr

    async def serve():
        async with stdio_server(stdout=anyio.wrap_file(protocol)) as (read, write):
            # FastMCP's default transport uses stdout; explicit streams isolate native chatter.
            low_level = server._mcp_server
            await low_level.run(read, write, low_level.create_initialization_options())

    try:
        anyio.run(serve)
    finally:
        sys.stdout = original_stdout
        os.dup2(protocol.fileno(), original_stdout.fileno())
        protocol.close()
