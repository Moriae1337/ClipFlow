"""Expose editable animation without requiring a GUI or a media-capable client."""

from typing import Any, Literal, Optional

from clipflow.animation.edit import Change
from clipflow.animation.interchange import Editor, Target, compatibility
from clipflow.animation.model import Animation, catalog
from clipflow.animation.recipes import PRESETS
from clipflow.application.mcp.animation_cut import Placement


def register_animation(server, jobs, read, write):
    import anyio

    from clipflow.application.mcp import animation as api

    @server.tool(annotations=read)
    async def animation_catalog() -> dict[str, Any]:
        """List animation operations, defaults, units and accepted ranges before editing a video."""
        return {"effects": catalog(), "presets": list(PRESETS), "compatibility": compatibility(),
                "scope": "Default full-clip writer mappings. Check the actual plan and host before claiming fidelity.",
                "time": "Output frames [start,end). Curve at = (frame-start)/(end-start).",
                "parameters": "Pass numbers or {keys:[{at:0,value:0},{at:1,value:1}]}. Hold on left key or use "
                              "incoming/outgoing {value,influence} for Bezier. Influence is percent.",
                "mix": "0 bypasses, 1 applies fully. Optional ellipse, rectangle or linear mask.",
                "example": {"video": "clip.mp4", "frames": 30, "effects": [
                    {"id": "hit", "kind": "invert", "start": 15, "end": 16}]}}

    @server.tool(annotations=read)
    async def animation_recipe(frames: int, preset: str = "", path: str = "", start: int = 0,
                               prefix: str = "") -> dict[str, Any]:
        """Fit one catalog preset or saved animation to [start,start+frames) without rendering.

        Use effects in create_animation or animate_cut, or changes in revise_animation. Prefix IDs
        when stacking repeats. Whole single-frame events remain one frame. Curves retain normalized time.
        """
        return await anyio.to_thread.run_sync(api.recipe, jobs.workspace, frames, preset, path, start, prefix)

    @server.tool(annotations=write)
    async def create_animation(plan: Animation) -> dict[str, Any]:
        """Save an editable workspace animation. Use animation_catalog for effect params and units.

        Source trim starts in seconds. Use rate numerator/denominator for output FPS.
        List effects in processing order. Stable IDs allow later revision. No pixels are rendered.
        """
        return await anyio.to_thread.run_sync(api.save_animation, jobs.workspace, plan)

    @server.tool(annotations=read)
    async def inspect_animation(path: str, frames: Optional[list[int]] = None) -> dict[str, Any]:
        """Read the .animation.json plan and sample up to 64 zero-based output frames without decoding."""
        return await anyio.to_thread.run_sync(api.inspect_animation, jobs.workspace, path, frames or [])

    @server.tool(annotations=write)
    async def animate_cut(video: str, edit_plan: str, placements: list[Placement], fps: int = 30) -> dict[str, Any]:
        """Place editable effects over an existing matching CFR preview and EditPlan JSON.

        Use zero-based clips in each placement. Local start/end frames follow playback after retiming.
        Omit end to span the rest of each shot and omit clips for global effects. Shot IDs gain a cN_
        prefix. Checks rate and frame count, not picture identity. Keeps the original cut unchanged.
        """
        return await anyio.to_thread.run_sync(api.animate_cut, jobs.workspace, video, edit_plan, placements, fps)

    @server.tool(annotations=write)
    async def revise_animation(path: str, revision: str, changes: list[Change]) -> dict[str, Any]:
        """Save a fresh revision. Copy revision from inspect_animation. Changes run in order.

        Use op add with id and fields including kind. Update fields.params merges individual
        parameters, replacing a curve in full or resetting with null. Move uses a zero-based
        destination index after removal. Remove takes only op and id. The source stays intact.
        Use op key with key={parameter:"scale",frame:5,value:1.2,ease:"smooth"} for one key.
        Frames are local to the effect and allow its end boundary. Ease applies toward the next
        key. Use mix or mask.center_x as parameter too. Unkey deletes an interior key.
        """
        return await anyio.to_thread.run_sync(api.update_animation, jobs.workspace, path, changes, revision)

    @server.tool(annotations=write)
    async def render_animation(path: str, profile: Literal["prores", "ffv1"]) -> dict[str, Any]:
        """Bake a high-bit-depth SDR output plus a separate editable recipe in a new directory.

        ProRes 422 HQ MOV uses 10-bit YUV. FFV1 MKV uses lossless 16-bit RGB after processing.
        Both convert the first audio track to PCM. Use preview_animation for a smaller MP4.
        """
        return await anyio.to_thread.run_sync(api.preview_animation, jobs.workspace, path, profile)

    @server.tool(annotations=write)
    async def preview_animation(path: str) -> dict[str, Any]:
        """Render workspace .animation.json to a new SDR BT.709 MP4 plus editable snapshot.

        Uses the first video and optional audio, assumes BT.709 for untagged footage.
        Opacity previews over black. Inspect output with inspect_frames and revise by ID.
        """
        return await anyio.to_thread.run_sync(api.preview_animation, jobs.workspace, path)

    @server.tool(annotations=read)
    async def review_animation(path: str, frames: list[int], omit: Optional[list[str]] = None) -> dict[str, Any]:
        """Compare source and processed frames before encoding. No plan changes or output file.

        Choose 1–12 distinct zero-based output frames and up to four enabled effect IDs in omit.
        Each omission is evaluated independently. Positive white_delta_pp means more white pixels
        with that operation, in percentage points. Inspect visual intent before revising.
        """
        return await anyio.to_thread.run_sync(api.review_animation, jobs.workspace, path, frames, omit or [])

    @server.tool(annotations=read)
    async def check_animation(path: str) -> dict[str, Any]:
        """Check frame values and per-effect support for preview, After Effects, Fusion and CapCut.

        Review issues and prefix_options before export. No editor is launched or media baked.
        """
        return await anyio.to_thread.run_sync(api.check_animation, jobs.workspace, path)

    @server.tool(annotations=write)
    async def bake_animation_prefix(path: str, revision: str, target: Editor, through_id: str,
                                    allow_approximation: bool = False) -> dict[str, Any]:
        """Render the requested leading effects over black to a new ProRes file without alpha.

        Copy a prefix option from check_animation. Use only when partial baking is intended.
        Export the returned path for the remaining editable effects. Recover all controls from
        original.path. For Fusion or CapCut use the new base in a matching segment from time zero.
        """
        return await anyio.to_thread.run_sync(api.bake_prefix, jobs.workspace, path, revision, target,
                                              through_id, allow_approximation)

    @server.tool(annotations=write)
    async def export_animation(path: str, target: Target, allow_approximation: bool = False) -> dict[str, Any]:
        """Write editable JSX, Fusion Lua, CapCut layout patch or OpenTimelineIO metadata plus plan.

        Does not execute scripts or bake pixels. Check status before using artifact.
        Run JSX with the source online. For Fusion select a prepared trimmed input.
        Apply the CapCut layout to a matching segment with update_placement.
        Explicitly allow approximations only after reviewing check_animation.
        """
        return await anyio.to_thread.run_sync(api.export_animation, jobs.workspace, path, target, allow_approximation)

    @server.tool(annotations=write)
    async def package_animation(path: str, revision: str, target: Editor, allow_approximation: bool = False,
                                include_video: bool = False, include_source: bool = False,
                                include_layers: bool = False) -> dict[str, Any]:
        """Bundle a reviewed plan, compatibility report and eligible editor files in a new local ZIP.

        Use check_animation first. A static pointwise look can also include a combined SDR .cube
        when approximations are allowed. Set include_video only for a flattened MP4 with audio.
        Set include_source only to copy the ENTIRE input video and any linked EditPlan into the ZIP.
        Set include_layers to render two MP4s with editable last-effect opacity. Earlier stages are baked.
        No upload or editor launch. Inspect delivery and native_status before using the result.
        """
        from clipflow.application.mcp.animation_package import package

        return await anyio.to_thread.run_sync(package, jobs.workspace, path, revision, target,
                                              allow_approximation, include_video, include_source, include_layers)

    @server.tool(annotations=write)
    async def build_capcut_draft(path: str, draft_path: str, segment_id: str,
                                 allow_approximation: bool = False) -> dict[str, Any]:
        """Apply placement to a fresh local copy of an existing CapCut STDraft JSON.

        Choose a root VIDEO or TEXT segment with matching duration, trim and neutral controls.
        Requires the installed CapCut STDraft builder. No upload or publication.
        """
        from clipflow.application.mcp.animation_capcut import build_draft

        return await anyio.to_thread.run_sync(build_draft, jobs.workspace, path, draft_path, segment_id,
                                              allow_approximation)

    @server.tool(annotations=write)
    async def build_ae_project(path: str, allow_approximation: bool = False) -> dict[str, Any]:
        """Launch installed After Effects on Windows to save a new editable .aep from animation JSON.

        Uses a separate headless process and only a blank project. No existing project is opened.
        Review check_animation first. For script-only output use export_animation.
        """
        from clipflow.application.mcp.animation_ae import build_project

        return await anyio.to_thread.run_sync(build_project, jobs.workspace, path, allow_approximation)

    @server.tool(annotations=write)
    async def import_animation(path: str) -> dict[str, Any]:
        """Recover a ClipFlow .otio stack as a fresh editable plan with workspace-local media.

        Supports effect parameter, enable and order edits. Rejects missing metadata and changed cuts.
        """
        return await anyio.to_thread.run_sync(api.import_animation, jobs.workspace, path)
