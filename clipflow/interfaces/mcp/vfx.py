"""Bind VFX comparisons inside the compact layer tool."""

from typing import Annotated, Literal

import anyio
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from clipflow.application.mcp.visual_labels import Submission
from clipflow.contracts.scalar_curve import ScalarCurve
from clipflow.contracts.vfx_usage import Placement


class BlendSource(BaseModel):
    """Upper image or video layer. Use the same path with another in-point to blend two shots."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    path: str = Field(min_length=1)
    source_start_seconds: float = Field(default=0.0, ge=0)
    opacity: float | ScalarCurve = 0.5


def register_vfx(registry, jobs):
    from clipflow.interfaces.mcp.tools import with_sheets

    @registry.tool(structured_output=False)
    async def index_assets(
        op: Literal["status", "next", "save"] = "next",
        items: Annotated[list[Submission], Field(min_length=1, max_length=10)] | None = None,
        limit: Annotated[StrictInt, Field(ge=1, le=10)] = 10,
        scope: Literal["project", "shared"] | None = None,
    ):
        """Index visual files by content. Request next, describe the sheets, then save items."""
        from clipflow.application.mcp.visual_index import index_assets as index

        result = await anyio.to_thread.run_sync(index, jobs.workspace, op, items, limit, scope)
        return with_sheets(result, "Asset", "one file per sheet, in items order")

    @registry.tool(structured_output=False)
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
    ):
        """Rank VFX, assets and overlays by English intent with local BM25 and MiniLM. Empty intent browses.

        Query is an alias for intent. Supply one. Optional category such as distortion,
        transition, stack, blend or temporal. Filter by placement for shot, transition or overlay. Pass used IDs to
        soften repetition. Python tiles show stored samples only. Other tiles compare bypass and result. images=false skips previews.
        """
        from clipflow.application.mcp.vfx import catalog

        if query is not None and intent.strip():
            raise ValueError("Supply one of intent or query.")
        result = await anyio.to_thread.run_sync(
            catalog,
            jobs.workspace,
            query if query is not None else intent,
            category,
            page,
            limit,
            used or (),
            images,
            placement,
            types,
            scope,
        )
        caption = "each tile shows bypass left and example right"
        if any(item["route"] == "python" for item in result["items"]):
            caption = "Demo tiles show stored samples only. Other tiles show bypass left and example right."
        if any(item["engine"] == "media" for item in result["items"]):
            caption = "Media tiles show file samples. Python tiles show demos. Native tiles compare bypass and result."
        return with_sheets(result, "VFX", caption)

    @registry.tool(structured_output=False)
    async def audition_visual(
        video: str,
        start_frame: Annotated[StrictInt, Field(ge=0)],
        duration_frames: Annotated[StrictInt, Field(ge=3, le=60)],
        candidates: Annotated[list[str | dict], Field(min_length=1, max_length=3)],
        cut_frame: StrictInt | None = None,
        images: bool = True,
        movie: bool = False,
        overlay: BlendSource | None = None,
        include_draft_settings: bool = False,
    ):
        """Compare VFX IDs, unsaved recipes or inline stacks {"effects":[...]} on a constant-rate video.

        A candidate can be a raw transition object with duration_frames or {"recipe": {...}, "frames": 12}.
        Compare 1-3 candidates. Set cut_frame for joins. Drafts automatically return duplicate_check
        against library samples and preview_max_error against earlier drafts (8-bit RGB).
        Reuse the original draft JSON or request include_draft_settings=true. Nothing is saved.

        For Python use the candidate object from clipflow.sdk.prepare_python_trial on the same frames.
        For blend:screen or blend:overlay supply overlay with image or video path, source_start_seconds
        and opacity. Reuse the selected settings in add. Use zero-based absolute frames.
        Omit cut_frame for shot-compatible IDs to get reusable stack settings.
        Include cut_frame for transitions with enough space around the cut. Transitions shorten to fit.
        Flat edits hold missing handles for preview only. movie=true saves
        a silent vertical MP4. Compare the bypass before applying settings. No edits applied.
        """
        from clipflow.application.mcp.vfx import audition

        result = await anyio.to_thread.run_sync(
            audition,
            jobs.workspace,
            video,
            start_frame,
            duration_frames,
            candidates,
            cut_frame,
            images,
            movie,
            overlay,
            include_draft_settings,
        )
        return with_sheets(result, "VFX", "bypass first, then candidates on identical columns")
