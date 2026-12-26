"""Bind VFX comparisons inside the compact layer tool."""

from typing import Annotated, Literal

import anyio
from mcp.types import ToolAnnotations
from pydantic import Field, StrictInt

from clipflow.agent.mcp.replies import with_sheets
from clipflow.core.contracts.effects.compositing import BlendMode
from clipflow.core.contracts.effects.visual_recipe import Placement
from clipflow.picture.graphics.labels import Submission
from clipflow.picture.trials.adaptive import Adaptation, host_grants
from clipflow.picture.trials.context import (
    BlendSource,
    publish_trial,
    read_trial,
    search_digest,
    session_key,
    trial_context,
)

# Loading the text encoder takes 17 s alone and longer beside transcription, so an agent gets word matches first.
LOAD_SECONDS = 4


def register_vfx(registry, jobs):
    """Bind the visual library, effect trials and their review."""
    # Retain the in-process fallback for clients without a session binding or writable cache.
    last_trial = None
    grants = host_grants()
    local = ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False)

    @registry.tool(structured_output=False, annotations=local)
    async def save_graphics(
        media: str, slug: str, title: str, description: str, tags: list[str],
        blend_mode: BlendMode = "normal", personal: bool = False,
    ):
        """Save a Blender or HyperFrames title.mov and declared inputs. Use personal only on request."""
        from clipflow.picture.overlays.packages import save_graphics_overlay

        path = await anyio.to_thread.run_sync(lambda: save_graphics_overlay(
            jobs.workspace.root, slug, media=media, title=title, description=description,
            tags=tags, blend_mode=blend_mode, personal=personal,
        ))
        return {"path": path}

    @registry.tool(structured_output=False, annotations=local)
    async def overlay_source(path: str):
        """Copy verified generator code and settings for a catalog path without running it."""
        from clipflow.picture.overlays.packages import checkout_overlay

        return await anyio.to_thread.run_sync(checkout_overlay, jobs.workspace, path)

    @registry.tool(structured_output=False, annotations=local)
    async def index_assets(
        op: Literal["status", "next", "save"] = "next",
        items: Annotated[list[Submission], Field(min_length=1, max_length=10)] | None = None,
        limit: Annotated[StrictInt, Field(ge=1, le=10)] = 10,
        scope: Literal["project", "shared"] | None = None,
    ):
        """Index visual files by content. Request next, describe the sheets, then save items."""
        from clipflow.picture.overlays.index import index_assets as index

        result = await anyio.to_thread.run_sync(index, jobs.workspace, op, items, limit, scope)
        return with_sheets(result, "Asset", "one file per sheet, in items order")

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
        Query is an alias for intent. Supply one. Optional category such as distortion,
        transition, stack, blend or temporal. Filter by placement for shot, transition or overlay. Pass used IDs to
        soften repetition. Python tiles show stored samples only. Other tiles compare bypass and result. images=false skips previews.
        """
        from clipflow.picture.trials.visual_audition import catalog

        nonlocal last_trial
        last_trial = None
        key = session_key()
        if key:
            await anyio.to_thread.run_sync(publish_trial, jobs.workspace, key, None)
        if query is not None and intent.strip():
            raise ValueError("Supply one of intent or query.")
        request = query if query is not None else intent
        result = await anyio.to_thread.run_sync(
            catalog,
            jobs.workspace,
            request,
            category,
            page,
            limit,
            used or (),
            images,
            placement,
            types,
            scope,
            fast,
            LOAD_SECONDS,
        )
        context = trial_context(result)
        search = search_digest(request, category=category, page=page, limit=limit, used=used,
                               placement=placement, types=types, scope=scope)
        if fast or "semantic" in result:
            search = "bm25:" + search
        if key != "" and not await anyio.to_thread.run_sync(publish_trial, jobs.workspace, key, context, search):
            last_trial = (key, context)
        caption = "each tile shows bypass left and example right"
        if any(item["route"] == "python" for item in result["items"]):
            caption = "Demo tiles show stored samples only. Other tiles show bypass left and example right."
        if any(item["engine"] == "media" for item in result["items"]):
            caption = "Media tiles show file samples. Python tiles show demos. Native tiles compare bypass and result."
        return with_sheets(result, "VFX", caption)

    @registry.tool(structured_output=False, annotations=local)
    async def audition_visual(
        video: str,
        start_frame: Annotated[StrictInt, Field(ge=0)],
        duration_frames: Annotated[StrictInt, Field(ge=3, le=60)],
        candidates: Annotated[list[str | dict], Field(
            min_length=1, max_length=3,
            description='Library IDs or stacks such as {"effects":[{"kind":"zoom_blur"}]}.')] | None = None,
        cut_frame: StrictInt | None = None,
        images: bool = True,
        movie: bool = False,
        overlay: BlendSource | None = None,
        include_draft_settings: bool = False,
        combine: bool | None = None,
        adapt: Adaptation | None = None,
        intent: Annotated[str, Field(min_length=1, max_length=300)] | None = None,
    ):
        """Compare VFX IDs, unsaved recipes or inline stacks {"effects":[...]} on a constant-rate video.

        Describe the desired look in intent for up to two built-in shot effects against bypass,
        or give explicit candidates for full control, cuts, overlays and adaptations.
        A candidate can be a raw transition object with duration_frames or {"recipe": {...}, "frames": 12}.
        Compare 1-3 candidates. Set cut_frame for joins. Drafts automatically return duplicate_check
        against library samples and preview_max_error against earlier drafts (8-bit RGB).
        Reuse the original draft JSON or request include_draft_settings=true. Nothing is saved.

        For Python use the candidate object from clipflow.sdk.prepare_python_trial on the same frames.
        A matching effect from the latest catalog can include a layer and combined trial automatically.
        Set combine=false to compare only the requested candidates.
        With combine=true use candidates=[VFX, "blend:screen"] or another blend mode and overlay.path
        to compare bypass, VFX alone, layer alone and both. Copy layer_trials from catalog.
        For blend:screen or blend:overlay supply overlay with image or video path, source_start_seconds
        and opacity. Overlay files align their strongest sample to the middle or overlay.peak_frame
        unless source_start_seconds is given. Reuse the settings in add. Use zero-based absolute frames.
        Omit cut_frame for shot-compatible IDs to get reusable stack settings.
        Include cut_frame for transitions with enough space around the cut. Transitions shorten to fit.
        Flat edits hold missing handles for preview only. movie=true saves
        a silent vertical MP4. Editable titles get a fitted row. Use adapt.parameters for an approved
        scene revision, adapt.scale and adapt.position=[x,y] for normalized placement. No edits applied.
        """
        from clipflow.picture.trials.visual_audition import audition

        if (intent is None) == (candidates is None):
            raise ValueError("Give either intent or candidates")
        if intent is not None:
            if not intent.strip():
                raise ValueError("Describe the shot effect in intent")
            if cut_frame is not None or overlay is not None or adapt is not None or combine:
                raise ValueError("Use explicit candidates for cuts, overlays, adaptations or combinations")
            combine = False

        # Two of two agents gave one bare effect here first. It can only mean a stack of one.
        if candidates is not None:
            candidates = [dict(effects=[item]) if isinstance(item, dict) and "kind" in item
                          and not item.keys() & {"effects", "recipe", "duration_frames"} else item for item in candidates]
        key = session_key()
        context = None
        if combine is None and cut_frame is None and (images or movie):
            if last_trial and last_trial[0] == key:
                context = last_trial[1]
            elif key:
                context = await anyio.to_thread.run_sync(read_trial, jobs.workspace, key)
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
            combine,
            context,
            adapt,
            grants,
            intent,
        )
        caption = "bypass first, then candidates on identical columns"
        if result.get("automatic_layer", {}).get("status") == "compared":
            caption = "Bypass, requested effects, layer, then combination. Compare subject clarity and motion."
        if "adaptation" in result:
            caption = "Bypass first. Last row fits the layer to the shot. Check adaptation.status before reuse."
        return with_sheets(result, "VFX", caption)
