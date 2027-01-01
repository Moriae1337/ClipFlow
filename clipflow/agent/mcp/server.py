"""Build the ClipFlow MCP server and its four public tools."""

from typing import Any, Literal, cast

from anyio.to_thread import run_sync
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import ToolAnnotations

from clipflow.agent.mcp import routes
from clipflow.agent.mcp.advice import SERVER_INSTRUCTIONS, Advice, context_window, hears
from clipflow.agent.mcp.live_events import observe, route_for
from clipflow.agent.mcp.replies import Reply, compact_blocks, with_sheets
from clipflow.agent.mcp.workflow import Offers
from clipflow.core.workspace import Workspace
from clipflow.setup import api_keys

# These tools read media and only add new files under the workspace.
LOCAL = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)
ONLINE = LOCAL.model_copy(update={"openWorldHint": True})


class LiveServer(FastMCP):
    """Report every call to Live and add guidance to its reply."""

    def __init__(self, workspace: Workspace) -> None:
        super().__init__("ClipFlow", instructions=SERVER_INSTRUCTIONS)
        self.workspace = workspace
        self.offers = Offers(self)
        self.advice = Advice()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Reply:
        """Run a tool and record the call for Live."""
        return await observe(self.workspace, self.run_tool, name, arguments, offers=self.offers)

    async def run_tool(self, name: str, arguments: dict[str, Any]) -> Reply:
        """Run a tool without recording it, compact its JSON and attach guidance."""
        try:
            result = compact_blocks(cast(Reply, await super().call_tool(name, arguments)))
        except ToolError as error:
            if type(error.__cause__) is KeyError:  # Its text is only the missing key.
                raise ToolError(f"Error executing tool {name}: Missing field or unknown name {error.__cause__}. "
                                "Check the arguments.") from error
            raise
        connection, options = self.offers.connection(), arguments.get("options")
        if name == "review_edit" and isinstance(options, dict) and options.get("op") == "event":
            # A client reads only its own fields from a hook reply, so guidance placed here would be lost.
            if options.get("event") == "SessionStart":
                self.advice.compacted(connection)
            return result
        return self.advice.attach(connection, route_for(name, arguments), arguments, result, context_window(self),
                                  hears(connection))


def create_server(workspace: Workspace) -> LiveServer:
    """Bind the tools to one workspace. Their docstrings are what an agent reads."""
    server = LiveServer(workspace)

    @server.tool(structured_output=False, annotations=LOCAL)
    async def prepare_audio(
        options: dict,
        action: Literal["separate", "search", "lines", "narrate"] = "separate",
    ) -> Any:
        """Separate stems with path and start/end seconds or up to four ranges=[[start,end]].
        Search local SFX by English query. Use narrate for WAV or Windows voices.
        For lines use video, optional start/end and include_details=true for word times."""
        return await routes.call(workspace, "prepare_audio", action, options)

    @server.tool(structured_output=False, annotations=ONLINE)
    async def search_online(action: str, options: dict) -> Any:
        """Online only on request. Send descriptions, never paths or secrets.
        Use search with provider=openverse, freesound or pixabay. For Pixabay use inspect_provider or import_provider.
        compare_enhancement downloads weights with download=true.
        Paid speech uses narrate, elevenlabs_voices. fish_status checks access without synthesis."""
        await run_sync(api_keys.refresh)
        return await routes.call(workspace, "search_online", action, options)

    @server.tool(structured_output=False, annotations=LOCAL)
    async def edit_visuals(action: str, options: dict) -> Any:
        """Find overlays and pictures via catalog (intent, fast=true, images=false).
        Use prepare_video for silent retiming or reframing (width, height, fps, plan.timeline_end,
        clips[].time_map.keyframes and interpolation="rife"). Render the cut in Python with cf.Edit.render.
        Segment after retiming with video, start_frame, duration_frames, seed_frame,
        box=[left,top,right,bottom] in pixels and sheet=true. Use sequence with mask_id for review.
        Try compare_enhancement on a sample, then enhance with video and enhancement."""
        return await routes.call(workspace, "edit_visuals", action, options)

    @server.tool(structured_output=False, annotations=LOCAL)
    async def review_edit(
        action: Literal["workflow"] = "workflow",
        options: dict | None = None,
    ) -> Any:
        """Live uses op=publish with video and why, feedback for comments, open_live only on request.
        Use remember for preferences. Publish checks for Library candidates. Use op=offer for standalone previews.
        After the user chooses, use op=library with offer_id and selection."""
        result = await run_sync(server.offers.workflow, workspace, options or {})
        if "sheets" in result:
            return with_sheets(result, "drawing", "the clean frame first, then with the user's drawing")
        return result

    return server
