"""Bind VFX comparisons inside the compact layer tool."""

from typing import Annotated

import anyio
from pydantic import Field, StrictInt


def register_vfx(registry, jobs):
    from clipflow.interfaces.mcp.tools import with_sheets

    @registry.tool(structured_output=False)
    async def visual_catalog(
        intent: Annotated[str, Field(max_length=300)] = "",
        category: str = "",
        page: Annotated[StrictInt, Field(ge=1)] = 1,
        limit: Annotated[StrictInt, Field(ge=1, le=8)] = 6,
        used: Annotated[list[str], Field(max_length=128)] | None = None,
        images: bool = True,
        query: Annotated[str, Field(max_length=300)] | None = None,
    ):
        """Browse or rank VFX by English intent with local BM25 and MiniLM. Empty intent browses.

        Query is an alias for intent. Supply one. Optional category such as distortion,
        transition, stack or temporal. Pass used IDs to
        soften repetition. Each tile compares bypass and result. images=false returns IDs only.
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
        )
        return with_sheets(result, "VFX", "each tile shows bypass left and example right")

    @registry.tool(structured_output=False)
    async def audition_visual(
        video: str,
        start_frame: Annotated[StrictInt, Field(ge=0)],
        duration_frames: Annotated[StrictInt, Field(ge=3, le=60)],
        candidates: Annotated[list[str | dict], Field(min_length=1, max_length=3)],
        cut_frame: StrictInt | None = None,
        images: bool = True,
        movie: bool = False,
    ):
        """Compare VFX IDs or inline stacks {"effects":[...]} on a constant-rate video.

        Use zero-based absolute frames. Include cut_frame for transitions with enough space
        around the cut. Transitions shorten to fit. Flat edits hold missing handles for preview only. movie=true saves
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
        )
        return with_sheets(result, "VFX", "bypass first, then candidates on identical columns")
