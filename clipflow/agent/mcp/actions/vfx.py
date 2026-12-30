"""Search the visual library by intent or placement."""

from typing import Annotated, Literal

from anyio.to_thread import run_sync
from mcp.types import ToolAnnotations
from pydantic import Field, StrictInt

from clipflow.agent.mcp.replies import with_sheets
from clipflow.core.contracts.effects.visual_recipe import Placement

# Answer with lexical matches while the local encoder starts.
LOAD_SECONDS = 0.05


def register_vfx(registry, workspace):
    """Bind the visual library search."""
    local = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)

    @registry.tool(structured_output=False, annotations=local)
    async def visual_catalog(
        intent: Annotated[str, Field(max_length=300)] = "",
        category: str = "",
        page: Annotated[StrictInt, Field(ge=1)] = 1,
        limit: Annotated[StrictInt, Field(ge=1, le=8)] = 6,
        used: Annotated[list[str], Field(max_length=128)] | None = None,
        images: bool = True,
        query: Annotated[str, Field(max_length=300)] | None = None,
        placement: Placement | None = None,
        types: Annotated[list[Literal["vfx", "asset", "overlay"]], Field(min_length=1, max_length=3)] | None = None,
        scope: Literal["builtin", "personal", "project", "shared"] | None = None,
        fast: bool = False,
    ):
        """Rank VFX, assets and overlays by English intent with local BM25 and MiniLM. Empty intent browses.

        Set fast=true for lexical ranking without loading MiniLM.
        Use intent or query. Browse stack effects by default. For blend modes, use
        placement="overlay", category="blend" or a blend: ID. Pass used IDs to
        soften repetition. Python tiles show stored samples only. Other tiles compare bypass and result. images=false skips previews.
        """
        from clipflow.picture.trials.visual_catalog import catalog

        if query is not None and intent.strip():
            raise ValueError("Supply one of intent or query.")
        request = query if query is not None else intent
        result = await run_sync(catalog, workspace, request, category, page, limit, used or (), images,
                                placement, types, scope, fast, LOAD_SECONDS)
        caption = "each tile shows bypass left and example right"
        if any(item["route"] == "python" for item in result["items"]):
            caption = "Demo tiles show stored samples only. Other tiles show bypass left and example right."
        if any(item["engine"] == "media" for item in result["items"]):
            caption = "Media tiles show file samples. Python tiles show demos. Native tiles compare bypass and result."
        return with_sheets(result, "VFX", caption)
