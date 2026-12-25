"""Expose the compact server's operation handlers as plain MCP tools for direct tests."""

from clipflow.agent.mcp.instructions import SERVER_INSTRUCTIONS
from clipflow.agent.mcp.routes import register_operations


def create_server(jobs):
    """Bind MCP tools to application operations without starting a transport."""
    from contextlib import asynccontextmanager

    from mcp.server.fastmcp import FastMCP

    from clipflow.picture.blender.session import LiveSession

    class ClipFlowServer(FastMCP):
        async def call_tool(self, name, arguments):
            """Reject retired SFX options before the SDK drops unknown fields."""
            if name == "search_sfx" and {"query", "provider", "method"}.intersection(arguments):
                raise ValueError(
                    "search_sfx only browses folders. Use rank_sfx for local descriptions "
                    "or search_provider_sfx for external searches."
                )
            if name == "rank_sfx" and {"method", "spectral"}.intersection(arguments):
                raise ValueError("Remove method and spectral. rank_sfx always uses hybrid CLAP search.")
            return await super().call_tool(name, arguments)

    live = LiveSession(getattr(jobs, "workspace", None))

    @asynccontextmanager
    async def lifespan(server):
        try:
            yield {}
        finally:
            live.close()

    server = ClipFlowServer("ClipFlow", instructions=SERVER_INSTRUCTIONS, lifespan=lifespan)
    register_operations(server, jobs, live)
    return server
