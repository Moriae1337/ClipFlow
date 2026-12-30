"""Build the ClipFlow MCP server from its tools."""

from clipflow.agent.mcp.advice import SERVER_INSTRUCTIONS, Advice, context_window
from clipflow.agent.mcp.hearing import hears
from clipflow.agent.mcp.render_review import RenderReview
from clipflow.agent.mcp.replies import compact_blocks, plain_error, with_sheets
from clipflow.agent.mcp.routes import RoutedActions
from clipflow.agent.mcp.tools.sound import register_sound
from clipflow.agent.mcp.tools.visuals import register_visuals


def create_server(workspace):
    """Bind compact operations to the workspace."""
    from typing import Literal

    from anyio.to_thread import run_sync
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError
    from mcp.types import ToolAnnotations

    from clipflow.agent.mcp.live_events import observe, route_for

    class LiveServer(FastMCP):
        async def call_tool(self, name, arguments):
            return await observe(workspace, self.run_tool, name, arguments, reviews=reviews)

        async def run_tool(self, name, arguments):
            try:
                result = compact_blocks(await super().call_tool(name, arguments))
            except ToolError as error:
                if not str(error).startswith("Error executing tool"):
                    raise
                raise plain_error(name, error) from error
            connection, options = reviews.connection(), arguments.get("options")
            if name == "review_edit" and isinstance(options, dict) and options.get("op") == "event":
                # A client reads only its own fields from a hook reply, so guidance placed here would be lost.
                if options.get("event") == "SessionStart":
                    advice.compacted(connection)
                return result
            route = route_for(name, arguments)
            heard = hears(connection)
            return advice.attach(connection, route, arguments, result, context_window(self), heard)

    # These tools read media and only add new files under the workspace.
    local = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
    actions = RoutedActions(workspace)
    server = LiveServer("ClipFlow", instructions=SERVER_INSTRUCTIONS)

    actions.get_context = server.get_context
    reviews = RenderReview(server)
    advice = Advice()

    register_sound(server, workspace, actions, local)
    register_visuals(server, actions, local)

    @server.tool(structured_output=False, annotations=local)
    async def review_edit(
        action: Literal["workflow"] = "workflow",
        options: dict | None = None,
    ):
        """Live uses op=publish with video and why, feedback for comments, open_live only on request.
        Use remember for preferences. After a standalone preview use op=offer.
        Ask once before saving to Library. Use op=library only after the user chooses."""
        options = options or {}
        result = await run_sync(reviews.workflow, workspace, options)
        if options.get("op") == "event":
            reviews.event(options, result)
        if "sheets" in result:
            return with_sheets(result, "drawing", "the clean frame first, then with the user's drawing")
        return result

    return server
