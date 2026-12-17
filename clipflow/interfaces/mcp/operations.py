"""Validate compact editor actions locally without a second MCP server."""

from clipflow.interfaces.mcp.tools import register_operations


class OperationRegistry:
    """Expose only handlers addressed by the compact routes."""

    def __init__(self, names, live):
        from mcp.server.fastmcp.tools import ToolManager

        self.manager = ToolManager()
        self.names = names
        self.live = live
        self.get_context = None

    def tool(self, **settings):
        """Compile the input and result contracts of reachable handlers."""
        def register(fn):
            if settings.get("name", fn.__name__) in self.names:
                self.manager.add_tool(fn, **settings)
            return fn

        return register

    def get(self, name):
        return self.manager.get_tool(name)

    async def call(self, name, arguments):
        """Forward the active request context for approvals and progress."""
        context = self.get_context() if self.get_context else None
        return await self.manager.call_tool(name, arguments, context=context, convert_result=True)

    def close(self):
        self.live.close()


def create_operations(jobs, names):
    """Bind the compact operation set to one workspace."""
    from clipflow.application.mcp.blender_live import LiveSession
    from clipflow.interfaces.mcp.vfx import register_vfx

    live = LiveSession(getattr(jobs, "workspace", None))
    registry = OperationRegistry(names, live)
    register_operations(registry, jobs, live)
    register_vfx(registry, jobs)
    missing = names.difference(tool.name for tool in registry.manager.list_tools())
    if missing:
        raise RuntimeError(f"Missing ClipFlow operations: {sorted(missing)}")
    return registry
