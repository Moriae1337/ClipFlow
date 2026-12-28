"""Build the ClipFlow MCP server from its tools."""

import os

import anyio

from clipflow.agent.mcp.advice import Advice, context_window, server_instructions
from clipflow.agent.mcp.hearing import hears, measure_sound
from clipflow.agent.mcp.render_review import RenderReview
from clipflow.agent.mcp.replies import compact_blocks, plain_error
from clipflow.agent.mcp.routes import RoutedActions
from clipflow.agent.mcp.tools.delivery import register_delivery
from clipflow.agent.mcp.tools.sound import register_sound
from clipflow.agent.mcp.tools.sources import register_sources
from clipflow.agent.mcp.tools.visuals import register_visuals


def create_server(jobs):
    """Bind compact operations to the workspace's existing job manager."""
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError
    from mcp.types import ToolAnnotations

    from clipflow.agent.mcp.live_events import observe, route_for

    workspace = getattr(jobs, "workspace", None)

    class LiveServer(FastMCP):
        async def call_tool(self, name, arguments):
            # Sound operations choose their own folders. Browsing and status must stay read-only.
            if name != "design_sound" and workspace is not None and workspace.detached_sfx:
                from clipflow.sound.sfx.sound_search import warm_up

                warm_up(workspace)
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
            heard = hears(connection)
            if not heard:
                result = await anyio.to_thread.run_sync(measure_sound, result)
            return advice.attach(connection, route_for(name, arguments), arguments, result, context_window(self), heard)

    # These tools read media and only add new files under the workspace.
    local = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
    actions = RoutedActions(jobs)
    scoped = os.environ.get("CLIPFLOW_SCOPED_INSPECTION") == "1"
    server = LiveServer("ClipFlow", lifespan=actions.lifespan, instructions=server_instructions(scoped))

    actions.get_context = server.get_context
    reviews = RenderReview(server)
    advice = Advice()

    async def render(group, action, options, task_scope):
        turn = reviews.capture()
        result = await actions.call(group, action, options)
        return await reviews.attach(jobs, turn, task_scope, f"{group}.{action}", result)

    register_sources(server, jobs, actions, local, scoped=scoped)
    register_sound(server, jobs, actions, render, local)
    register_visuals(server, jobs, actions, reviews, render, local)
    review_edit = register_delivery(server, jobs, actions, reviews, render, local)
    if scoped:
        from clipflow.agent.mcp.tools.scoped_inspection import register_inspection

        register_inspection(server, jobs, review_edit)
    return server
