"""MCP handlers for Blender and HyperFrames graphics: scene sources, live sessions and renders."""

import base64
import json
import logging
import os
from contextlib import suppress
from fractions import Fraction
from typing import List, Literal, Optional

from pydantic import BaseModel, StrictBool, StrictInt

from clipflow.core import graphics_trust

logger = logging.getLogger(__name__)


class Approval(BaseModel):
    """Require an explicit boolean for one operation."""

    approve: StrictBool

    @classmethod
    def __get_pydantic_json_schema__(cls, core_schema, handler):
        # Codex rejects form-level annotations before the user can answer.
        schema = handler(core_schema)
        return {key: schema[key] for key in ("type", "properties", "required")}


async def confirm_graphics(ctx, message: str) -> str:
    """Ask the MCP client once and cancel if it cannot collect a decision."""
    try:
        answer = await ctx.elicit(message=message, schema=Approval)
    except Exception as error:  # Each client fails in its own way when it has no form to show.
        logger.info("The client did not ask the user: %s", error)
        return "confirmation_unavailable"
    if answer.action == "cancel":
        return "confirmation_cancelled"
    if answer.action != "accept" or answer.data is None or answer.data.approve is not True:
        return "confirmation_declined"
    return "approved"


# Safety cap for base64 frame images in one graphics reply.
MAX_BATCH_IMAGE_BYTES = 8 * 1024 * 1024


async def _confirm_render(
    ctx, scene: str, revision: int, profile: str, fingerprint: str,
    *, blender: bool = False,
) -> str:
    """Request confirmation before executing scene scripts."""
    message = (
        f"Run Blender Python from {scene!r}/scene.py for {profile}, revision {revision}? "
        f"Input SHA-256 {fingerprint}. This script is not sandboxed and can access files "
        "and the network. Approve only trusted code and assets."
    ) if blender else (
        f"Render trusted HyperFrames scene {scene!r}, "
        f"revision {revision}, profile {profile}? "
        f"Input SHA-256 {fingerprint}. "
        "This executes JavaScript and may access the network. Approve only trusted scenes."
    )
    return await confirm_graphics(ctx, message)


async def _native_scene(ws, ctx, **options) -> dict:
    """Check profile or per-operation consent before opening a Blender file."""
    import anyio

    from clipflow.picture.blender.executable import blender_path
    from clipflow.picture.blender.scenes import execute_scene, prepare_scene, scene_fingerprint

    request = await anyio.to_thread.run_sync(lambda: prepare_scene(ws, **options))
    executable = await anyio.to_thread.run_sync(blender_path)
    fingerprint = await anyio.to_thread.run_sync(scene_fingerprint, ws, request)
    action = "Inspect"
    if "changes" in request:
        action = f"Copy and edit ({len(request['changes'])} changes, {len(request['imports'])} imports)"
    message = (
        f"{action} trusted Blender scene {request['blend']!r}? "
        f"Input SHA-256 {fingerprint}. Blender runs ClipFlow's Python helper with automatic "
        "scripts disabled. Files can reference external resources. Open only trusted inputs."
    )
    trusted = await anyio.to_thread.run_sync(graphics_trust.allowed, ws.root)
    decision = "approved" if trusted else await confirm_graphics(ctx, message)
    if decision != "approved":
        return {"status": "cancelled", "reason": decision}
    return await anyio.to_thread.run_sync(execute_scene, ws, executable, request, fingerprint)


class _Renders:
    """Check profile consent per request alongside the session's template grants."""

    def __init__(self, jobs):
        from clipflow.picture.blender.blender_revisions import BlenderRenderCache
        from clipflow.picture.graphics.graphics_revisions import load_grants

        self.jobs = jobs
        self.grants = load_grants(os.environ.get("CLIPFLOW_TRUSTED_SCENES", "[]"))
        self.cache = BlenderRenderCache()

    async def blender(self, ctx, prepared: dict, use_cache: bool = False) -> dict:
        """Confirm one preview or render before starting Blender."""
        import anyio

        from clipflow.picture.blender.blender_revisions import blender_approval, run_blender_revision
        from clipflow.picture.blender.executable import blender_path

        executable = await anyio.to_thread.run_sync(blender_path)
        fingerprint, trusted = await anyio.to_thread.run_sync(blender_approval, self.jobs.workspace, prepared, self.grants)
        action = "final MOV"
        if "frames" in prepared:
            action = f"preview frames {prepared['frames']} at {prepared['scale_percent']}%"
        trusted = trusted or await anyio.to_thread.run_sync(graphics_trust.allowed, self.jobs.workspace.root)
        decision = "approved" if trusted else await _confirm_render(
            ctx, prepared["scene"], prepared.get("revision", 1), action, fingerprint, blender=True,
        )
        if decision != "approved":
            return {"status": "cancelled", "reason": decision}

        total = len(prepared["frames"]) if "frames" in prepared else prepared["duration_frames"]
        last = -1

        def progress(count):
            nonlocal last
            anyio.from_thread.check_cancelled()
            if count <= last:
                return
            last = count
            with suppress(ValueError):  # Direct in-process tool calls have no transport request context.
                anyio.from_thread.run(ctx.report_progress, min(count, total), total, "Blender PNG frames")

        return await anyio.to_thread.run_sync(
            lambda: run_blender_revision(
                self.jobs.workspace, executable, prepared, approved_fingerprint=fingerprint, trusted=True, progress=progress,
                cache=self.cache if use_cache else None,
            )
        )

    async def revision(self, ctx, prepared: dict, profile: Literal["lossless", "prores"], use_cache: bool) -> dict:
        """Confirm and publish one new or revised graphics scene."""
        import anyio

        from clipflow.core.paths import hyperframes_paths
        from clipflow.picture.graphics.graphics_revisions import (
            graphics_approval,
            render_graphics_revision,
        )

        if prepared.get("engine") == "blender":
            if profile != "lossless":
                raise ValueError("Blender requires the lossless profile")
            return await self.blender(ctx, prepared, use_cache)
        if use_cache:
            raise ValueError("Only Blender renders support use_cache")

        node, cli = await anyio.to_thread.run_sync(hyperframes_paths)
        fingerprint, trusted = await anyio.to_thread.run_sync(
            graphics_approval, self.jobs.workspace, prepared["scene"], prepared["assets"], prepared["parameters"],
            "index.html", self.grants,
        )
        trusted = trusted or await anyio.to_thread.run_sync(graphics_trust.allowed, self.jobs.workspace.root)
        decision = "approved" if trusted else await _confirm_render(
            ctx, prepared["scene"], prepared["revision"], profile, fingerprint,
        )
        if decision != "approved":
            return {"status": "cancelled", "reason": decision}

        result = await anyio.to_thread.run_sync(
            lambda: render_graphics_revision(
                self.jobs.workspace, node=node, cli=cli, profile=profile, trusted=True,
                approved_fingerprint=fingerprint, **prepared,
            )
        )
        return {"status": "rendered", "revision": prepared["revision"], **result}


def _register_scene_files(server, jobs, read, write):
    """Bind inspection and edits of saved graphics scenes."""
    import anyio
    from mcp.server.fastmcp import Context

    from clipflow.picture.blender.scenes import BlenderAsset, BlenderChange

    @server.tool(
        annotations=read,
        meta={
            "clipflow/category": "editing",
            "clipflow/related": ["inspect_overlay", "inspect_composition", "replace_layer_source"],
            "clipflow/examples": [
                {"media": "graphics/title_v1.mov"},
                {"composition": "edit.composition.json", "layer_id": "impact_title"},
                {"plan": "project.json", "layer_id": "impact_title"},
            ],
        },
    )
    async def inspect_graphics_source(
        media: Optional[str] = None,
        composition: Optional[str] = None,
        plan: Optional[str] = None,
        layer_id: Optional[str] = None,
    ) -> dict:
        """Inspect editable graphics by media path or layer ID.

        Supply media alone or one composition or project JSON path with layer_id.
        Nested layers are supported.
        No scripts are executed and no files are modified.
        """
        from clipflow.picture.graphics.sources import inspect_graphics_source as inspect_source

        return await anyio.to_thread.run_sync(inspect_source, jobs.workspace, media, composition, plan, layer_id)

    @server.tool(
        annotations=read.model_copy(update={"openWorldHint": True}),
        meta={
            "clipflow/category": "editing",
            "clipflow/related": ["inspect_graphics_source", "edit_blender_scene", "preview_graphics"],
            "clipflow/examples": [{"blend": "graphics/title.blend", "object_type": "FONT", "limit": 5}],
        },
    )
    async def inspect_blender_scene(
        ctx: Context, blend: Optional[str] = None, media: Optional[str] = None,
        composition: Optional[str] = None, plan: Optional[str] = None, layer_id: Optional[str] = None,
        query: str = "", object_type: str = "", frame: Optional[StrictInt] = None,
        offset: StrictInt = 0, limit: StrictInt = 16,
    ) -> dict:
        """Inspect a trusted .blend, rendered media or plan/composition layer without saving or rendering.

        Search object and material names, filter by Blender type,
        and page 1–32 objects at a time. Includes camera, lights, diagnostics and suggested frames.
        Frame numbers refer to the native scene. Animation flags cover direct object and data animation.
        """
        return await _native_scene(
            jobs.workspace, ctx, blend=blend, media=media, composition=composition, plan=plan, layer_id=layer_id,
            query=query, object_type=object_type, frame=frame, offset=offset, limit=limit,
        )

    @server.tool(
        annotations=write.model_copy(update={"openWorldHint": True}),
        meta={
            "clipflow/category": "editing",
            "clipflow/related": ["inspect_blender_scene", "preview_graphics", "render_graphics"],
            "clipflow/examples": [{"blend": "graphics/title.blend",
                                   "changes": [{"object": "Title", "extrusion": 0.2}]}],
        },
    )
    async def edit_blender_scene(
        ctx: Context, blend: Optional[str] = None, media: Optional[str] = None,
        composition: Optional[str] = None, plan: Optional[str] = None, layer_id: Optional[str] = None,
        changes: Optional[List[BlenderChange]] = None, imports: Optional[List[BlenderAsset]] = None,
    ) -> dict:
        """Save a separate editable Blender draft. The original and edit stay unchanged.

        Supply a .blend, media or a composition/plan plus layer_id. Import workspace models,
        textures or environments, then edit exact object names. Supply frame for animated properties.
        Use the returned preview_args and render_args when available. Review warnings first.
        """
        return await _native_scene(
            jobs.workspace, ctx, blend=blend, media=media, composition=composition, plan=plan, layer_id=layer_id,
            changes=changes or [], imports=imports or [],
        )


def _register_blender_sessions(server, jobs, live, write):
    """Bind the live Blender process shared by the caller's session."""
    import anyio
    from mcp.server.fastmcp import Context

    from clipflow.picture.blender.session import LiveStep

    live_write = write.model_copy(update={"openWorldHint": True})

    @server.tool(annotations=live_write, meta={
        "clipflow/category": "editing",
        "clipflow/related": ["blender_session_step", "close_blender_session"],
        "clipflow/examples": [{"blend": "graphics/orbit.blend"}],
    })
    async def open_blender_session(ctx: Context, blend: str) -> dict:
        """Open one trusted workspace .blend for live edits and silent drafts.

        Use the returned session_id with blender_session_step. Close before switching files.
        """
        from clipflow.picture.blender.scenes import prepare_scene, scene_fingerprint

        ws = jobs.workspace
        request = await anyio.to_thread.run_sync(lambda: prepare_scene(ws, blend=blend))
        digest = await anyio.to_thread.run_sync(scene_fingerprint, ws, request)
        message = (
            f"Open trusted scene {blend!r} (SHA-256 {digest}) for inspection, object edits "
            "to new copies, PNG frames and silent MP4 drafts until closed or idle for 10 minutes? "
            "Automatic scripts disabled. External dependencies are not covered by this digest."
        )
        trusted = await anyio.to_thread.run_sync(graphics_trust.allowed, ws.root)
        decision = "approved" if trusted else await confirm_graphics(ctx, message)
        if decision != "approved":
            return {"status": "cancelled", "reason": decision}
        return await anyio.to_thread.run_sync(
            lambda: live.open(request, digest, anyio.from_thread.check_cancelled, require_trust=trusted)
        )

    @server.tool(annotations=live_write, meta={
        "clipflow/category": "editing",
        "clipflow/related": ["open_blender_session", "close_blender_session", "render_graphics"],
        "clipflow/examples": [
            {"session_id": "from-open", "step": {"action": "draft", "height": 480, "fps": 12}},
            {"session_id": "from-open", "step": {"action": "frame", "frame": 24}},
        ],
    })
    async def blender_session_step(session_id: str, step: LiveStep) -> dict:
        """Inspect, edit, render a frame or make a draft in the same Blender process.

        Edit saves a fresh copy with render_args. Use action=frame with frame for PNG.
        Draft returns a silent MP4, default 480p at up to 12 fps, maximum 360 samples.
        Frame and end_frame are inclusive. Failures in Blender close the session.
        """
        return await anyio.to_thread.run_sync(live.run, session_id, step, anyio.from_thread.check_cancelled)

    @server.tool(annotations=write, meta={
        "clipflow/category": "editing",
        "clipflow/related": ["open_blender_session", "blender_session_step"],
    })
    async def close_blender_session(session_id: str) -> dict:
        """Release the live Blender process and keep its published copies and previews."""
        return await anyio.to_thread.run_sync(live.close, session_id)


def _register_graphics_renders(server, jobs, write):
    """Bind Blender previews and scene renders."""
    import anyio
    from mcp.server.fastmcp import Context
    from mcp.types import ImageContent, TextContent

    renders = _Renders(jobs)

    @server.tool(
        annotations=write.model_copy(update={"openWorldHint": True}),
        structured_output=False,
        meta={
            "clipflow/category": "editing",
            "clipflow/related": ["render_graphics", "inspect_graphics_source", "inspect_blender_scene", "rerender_graphics"],
            "clipflow/examples": [{
                "scene": "graphics/title/scene", "frames": [1, 52, 120],
                "width": 1920, "height": 1080, "duration_frames": 120, "scale_percent": 50,
            }, {
                "composition": "edit.composition.json", "layer_id": "title", "parameters": {"text": "AURORA"},
            }],
        },
    )
    async def preview_graphics(
        ctx: Context, scene: Optional[str] = None, frames: Optional[List[StrictInt]] = None,
        width: Optional[StrictInt] = None, height: Optional[StrictInt] = None,
        duration_frames: Optional[StrictInt] = None, scale_percent: StrictInt = 50, assets: Optional[List[str]] = None,
        parameters: Optional[dict] = None, require_transparency: StrictBool = False,
        include_images: StrictBool = True, media: Optional[str] = None, composition: Optional[str] = None,
        plan: Optional[str] = None, layer_id: Optional[str] = None, use_cache: StrictBool = False,
    ):
        """Preview 1–16 unique one-based Blender frames in request order after approval.

        Supply scene.py's directory, full dimensions, duration and assets, or use saved media
        or a composition/plan with layer_id and just the top-level parameters to change.
        Omit frames for first, middle and last. For markers use inspect_blender_scene suggestions.
        Returns PNG paths and optional inline images. If the script saves a packed scene.blend,
        open the returned blend with open_blender_session. No MOV or edit changes. Use the session cache
        only for deterministic scripts with all inputs declared.
        """
        from clipflow.picture.blender.blender_revisions import prepare_blender_preview

        prepared = await anyio.to_thread.run_sync(
            lambda: prepare_blender_preview(
                jobs.workspace, scene=scene, assets=assets, parameters=parameters, frames=frames,
                width=width, height=height, duration_frames=duration_frames, scale_percent=scale_percent,
                require_transparency=require_transparency, media=media, composition=composition,
                plan=plan, layer_id=layer_id,
            )
        )
        result = await renders.blender(ctx, prepared, use_cache)
        parts: list[TextContent | ImageContent] = []
        if result["status"] == "preview":
            result["inline_frames"] = []
            if include_images:
                remaining = MAX_BATCH_IMAGE_BYTES
                for index, name in zip(result["frames"], result["images"]):
                    path = jobs.workspace.contained(jobs.workspace.root / name)
                    if 4 * ((path.stat().st_size + 2) // 3) > remaining:
                        continue
                    data = base64.b64encode(await anyio.to_thread.run_sync(path.read_bytes)).decode("ascii")
                    remaining -= len(data)
                    result["inline_frames"].append(index)
                    parts.append(TextContent(type="text", text=f"Blender frame {index}"))
                    parts.append(ImageContent(type="image", mimeType="image/png", data=data))
        return [TextContent(type="text", text=json.dumps(result)), *parts]

    @server.tool(
        annotations=write.model_copy(update={"openWorldHint": True}),
        meta={
            "clipflow/category": "editing",
            "clipflow/related": ["preview_graphics", "inspect_graphics_source", "rerender_graphics", "add_overlay"],
            "clipflow/examples": [{
                "scene": "graphics/orbit/scene", "source_id": "orbit", "assets": ["gsap.min.js"],
                "parameters": {"title": "SIGNAL", "ink": "#ffac56", "delay": 0.4},
                "width": 960, "height": 540, "fps_num": 30, "duration_frames": 90,
            }, {
                "engine": "blender", "scene": "graphics/title/scene", "source_id": "title",
                "parameters": {"text": "VLADOS"}, "width": 1920, "height": 1080,
                "fps_num": 24, "duration_frames": 120, "require_transparency": False,
            }],
        },
    )
    async def render_graphics(
        ctx: Context,
        scene: str,
        source_id: str,
        width: StrictInt,
        height: StrictInt,
        fps_num: StrictInt,
        duration_frames: StrictInt,
        fps_den: StrictInt = 1,
        assets: Optional[List[str]] = None,
        parameters: Optional[dict] = None,
        profile: Literal["lossless", "prores"] = "lossless",
        engine: Literal["hyperframes", "blender"] = "hyperframes",
        require_transparency: StrictBool = True,
        use_cache: StrictBool = False,
    ) -> dict:
        """Render a trusted HyperFrames or Blender scene as a new editable MOV revision.

        Supply a workspace directory with index.html or Blender scene.py and list other files relative to it.
        Blender requires lossless, scene.blend and frames/frame_000001.png onward.
        For a full-frame opaque picture set require_transparency=false. Use straight alpha for overlays.
        use_cache reuses a matching verified Blender result in this session for deterministic inputs.
        Pass all editable top-level parameters. The dimensions, rate and frame count must
        match the scene. Profile or template trust permits unattended renders. The edit stays unchanged.
        """
        if not scene.strip() or not source_id.strip():
            raise ValueError("Supply a scene directory and source ID")
        if min(width, height, duration_frames, fps_num, fps_den) < 1:
            raise ValueError("Expected positive dimensions, duration and frame rate")
        fps = Fraction(fps_num, fps_den)
        if not 1 <= fps <= 240:
            raise ValueError("Expected a frame rate from 1 to 240")
        prepared = dict(
            scene=scene, source_id=source_id, revision=1, assets=tuple(assets or ()),
            parameters=parameters or {}, width=width, height=height, fps=fps, duration_frames=duration_frames,
            require_transparency=require_transparency,
        )
        if engine == "blender":
            prepared["engine"] = engine
        return await renders.revision(ctx, prepared, profile, use_cache)

    @server.tool(
        annotations=write.model_copy(update={"openWorldHint": True}),
        meta={
            "clipflow/category": "editing",
            "clipflow/related": ["inspect_graphics_source", "replace_layer_source"],
            "clipflow/examples": [
                {"media": "v001/title.mov", "parameters": {"title": "VECTOR"}},
                {"plan": "project.json", "layer_id": "impact_title", "parameters": {"delay": 0.9}},
            ],
        },
    )
    async def rerender_graphics(
        parameters: dict,
        ctx: Context,
        media: Optional[str] = None,
        composition: Optional[str] = None,
        plan: Optional[str] = None,
        layer_id: Optional[str] = None,
        profile: Literal["lossless", "prores"] = "lossless",
        use_cache: StrictBool = False,
    ) -> dict:
        """Render a HyperFrames or Blender revision with host or client approval.

        Supply media alone or a composition or plan path with layer_id.
        Blender regenerates from the saved scene.py. Manual .blend changes are not replayed.
        Preview parameters with preview_graphics first. Use edit_blender_scene for hand edits.
        use_cache permits reuse of a verified Blender revision for identical deterministic inputs.
        Replace existing top-level parameters. Use replace_layer_source separately
        with the returned media path to update the edit.
        """
        from clipflow.picture.graphics.graphics_revisions import prepare_graphics_rerender

        ws = jobs.workspace
        prepared = await anyio.to_thread.run_sync(
            lambda: prepare_graphics_rerender(
                ws, parameters=parameters, media=media, composition=composition, plan=plan, layer_id=layer_id,
            )
        )
        return await renders.revision(ctx, prepared, profile, use_cache)


def register_graphics(server, jobs, live, read, write):
    """Bind Blender and HyperFrames graphics: scene sources, live sessions and renders."""
    _register_scene_files(server, jobs, read, write)
    _register_blender_sessions(server, jobs, live, write)
    _register_graphics_renders(server, jobs, write)
