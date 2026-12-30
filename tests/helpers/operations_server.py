"""Expose the compact server's operation handlers as plain MCP tools for direct tests."""

from clipflow.agent.mcp.advice import SERVER_INSTRUCTIONS
from clipflow.agent.mcp.routes import register_operations


def create_server(workspace):
    """Bind MCP tools to application operations without starting a transport."""
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("ClipFlow", instructions=SERVER_INSTRUCTIONS)
    register_operations(server, workspace)
    return server
