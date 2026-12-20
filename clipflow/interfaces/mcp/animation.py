"""Expose editable animation without requiring a GUI or a media-capable client."""

from typing import Any, Literal, Optional

from clipflow.animation.edit import Change
from clipflow.animation.interchange import Editor, Target, compatibility
from clipflow.animation.model import Animation, catalog
from clipflow.animation.recipes import PRESETS
from clipflow.application.editing.effect_catalog import unified_catalog
from clipflow.application.editing.recipe_registry import visual_recipe as expand_visual_recipe
from clipflow.application.mcp.animation_cut import Placement
from clipflow.application.mcp.custom_recipes import list_custom, load_custom, save_custom
from clipflow.application.mcp.effect_program import ProgramSource, apply_preset, save, save_preset


def register_animation(server, jobs, read, write):
    import anyio

    from clipflow.application.mcp import animation as api

    @server.tool(annotations=read)
    async def animation_catalog() -> dict[str, Any]:
        """List animation operations, defaults, units and accepted ranges before editing a video."""
        effects, writers = catalog(), compatibility()
        return {"effects": effects, "presets": list(PRESETS), "compatibility": writers,
                "unified": unified_catalog(effects, writers),
                "scope": "Default full-clip writer mappings. Check the actual plan and host before claiming fidelity.",
                "time": "Output frames [start,end). Curve at = (frame-start)/(end-start).",
                "parameters": "Pass numbers or {keys:[{at:0,value:0},{at:1,value:1}]}. Hold on left key or use "
                              "incoming/outgoing {value,influence} for Bezier. Influence is percent.",
                "mix": "0 bypasses, 1 applies fully. Optional ellipse, rectangle or linear mask.",
                "example": {"video": "clip.mp4", "frames": 30, "effects": [
                    {"id": "hit", "kind": "invert", "start": 15, "end": 16}]}}

    @server.tool(annotations=write)
    async def save_visual_recipe(
        name: str, fps: int, transition: Optional[dict] = None, stack: Optional[dict] = None,
        frames: Optional[int] = None, parent: Optional[str] = None, follow_wipe: bool = False,
        recipe: Optional[dict] = None, keep_variant: bool = False,
    ) -> dict[str, Any]:
        """Save a self-contained transition or stack plus frames as a new immutable custom ID.

        Reuse identical local settings unless keep_variant requests a named copy. Check duplicate_check.
        Supply recipe plus frames (at least three). Use outgoing, incoming and post stacks.
        Use mode="over" to combine surface geometry, track_matte, wipe, light_wrap and blend_mode.
        Also accepts a stack with frames or a complete placed transition on its own.
        Omit external maps. Clip, beat, shortage and handle bindings are discarded.
        Set parent to a prior custom ID to record lineage. Copy the returned file under the
        same relative path to reuse in another workspace. Use save_effect_preset for programs.
        """
        return await anyio.to_thread.run_sync(
            save_custom, jobs.workspace, name, fps, transition, stack, frames, parent, follow_wipe, recipe, keep_variant
        )

    @server.tool(annotations=read)
    async def list_visual_recipes() -> dict[str, Any]:
        """List saved custom IDs and parent revisions. Built-ins are in animation_catalog.unified.recipes."""
        return await anyio.to_thread.run_sync(list_custom, jobs.workspace)

    @server.tool(annotations=read)
    async def visual_recipe(
        frames: int,
        recipe_id: str = "",
        revision: str = "",
        after_clip: Optional[int] = None,
        as_stack: bool = False,
        path: str = "",
        start: int = 0,
        prefix: str = "",
    ) -> dict[str, Any]:
        """Expand a saved custom ID or animation_catalog.unified.recipes ID to editable JSON without rendering.

        Supply either recipe_id or a workspace .animation.json path.
        Use start and prefix to place animations and avoid ID conflicts.
        Pass revision to reject stale definitions. For transition IDs supply after_clip and
        at most the authored frame count. One or two frames give a plain cut. Check real
        output handles before setting left_tail and right_head. A moved beat changes needs.
        For stack-compatible recipes set as_stack=true instead of after_clip to reuse the
        effect on one clip or layer. Animation and program IDs return their own formats.
        Check optional timing_warnings on fitted transitions and stacks. motion_lost and
        peak_clipped compare shifted links with zero delay. edge_changed reports a different
        endpoint. sampling_risk flags fast shake or simple sine/noise rates. These are
        zero-based frame samples, not pixel visibility. analysis_incomplete means partial checks.
        """
        if bool(recipe_id) == bool(path):
            raise ValueError("Supply either recipe_id or path.")

        if path:
            if revision or after_clip is not None or as_stack:
                raise ValueError("Unsupported options for animation files.")
            return await animation_recipe(
                frames, path=path, start=start, prefix=prefix
            )

        if start or prefix or recipe_id.startswith("animation:"):
            if not recipe_id.startswith("animation:"):
                raise ValueError("Only animations support start and prefix.")

            result = expand_visual_recipe(
                recipe_id, frames, revision, after_clip=after_clip, as_stack=as_stack
            )
            fitted = await animation_recipe(
                frames, preset=recipe_id.removeprefix("animation:"),
                start=start, prefix=prefix
            )
            if not start and not prefix:
                return {**fitted, **result}

            return {**result, **fitted}

        if recipe_id.startswith("custom:"):
            return await anyio.to_thread.run_sync(
                load_custom, jobs.workspace, recipe_id, frames, revision, after_clip, as_stack
            )
        return expand_visual_recipe(recipe_id, frames, revision, after_clip=after_clip, as_stack=as_stack)

    @server.tool(annotations=read)
    async def animation_recipe(frames: int, preset: str = "", path: str = "", start: int = 0,
                               prefix: str = "") -> dict[str, Any]:
        """Fit one catalog preset or saved animation to [start,start+frames) without rendering.

        Use effects in create_animation or animate_cut, or changes in revise_animation. Prefix IDs
        when stacking repeats. Whole single-frame events remain one frame. Curves retain normalized time.
        """
        return await anyio.to_thread.run_sync(api.recipe, jobs.workspace, frames, preset, path, start, prefix)

    @server.tool(annotations=write)
    async def save_effect_program(
        plan: ProgramSource, path: str = "", revision: str = ""
    ) -> dict[str, Any]:
        """Create or revise a mixed editable .effects.json without rendering.

        Supply video, source_start in seconds and program with frames, rate and ordered steps.
        Steps are timed Animation effects with IDs or stack groups with an effects list.
        Top-level temporal steps take id, kind, start, end, mix, enabled and params from
        animation_catalog.unified.temporal. Time units are output frames within the window.
        Pixel_motion_blur estimates motion from one prior input. Set shutter (0–2 frames),
        limit (0–0.5 short sides), cut_threshold (0–1 luma change) and samples (integer 2–32).
        Echo and trails require delay times copies <= 24. Posterize_time holds frames.
        Strobe_light accepts optional #RRGGBB tint and on <= period. Time_displacement
        uses field linear or luma, sampling earlier frames only. No automatic cut detection.
        Stack windows optionally select an index, start, end, enabled, mix and geometric mask.
        See animation_catalog.unified. For a new immutable revision pass the complete edited
        plan, prior path and revision from inspect_animation.
        Use review_animation or render_animation with profile="preview".
        Final output is opaque over black with first audio if available.
        Native project export is unsupported.
        """
        return await anyio.to_thread.run_sync(save, jobs.workspace, plan, path, revision)

    @server.tool(annotations=write)
    async def save_effect_preset(
        path: str, revision: str, name: str, include_maps: bool = False
    ) -> dict[str, Any]:
        """Save a full .effects.json revision as reusable .preset.json without the source video.

        Set include_maps=True to copy complete PNG or video displacement files alongside JSON.
        Move the entire folder together. Keep the returned revision and use the new JSON path.
        """
        return await anyio.to_thread.run_sync(save_preset, jobs.workspace, path, revision, name, include_maps)


    @server.tool(annotations=write)
    async def apply_effect_preset(
        path: str, revision: str, preset: str, preset_revision: str, start: int, frames: int, prefix: str = ""
    ) -> dict[str, Any]:
        """Append a preset to a destination .effects.json in [start,start+frames).

        For built-ins take preset and preset_revision from each key and value in
        animation_catalog.unified.builtin_presets. Otherwise supply a preset JSON path.
        Supply both revisions. Use a unique prefix for timed IDs on repeated placements.
        Keep map files in place after applying. Single-frame events stay one frame.
        Inspect the new revision to edit each component.
        """
        return await anyio.to_thread.run_sync(
            apply_preset, jobs.workspace, path, revision, preset, preset_revision, start, frames, prefix
        )

    @server.tool(annotations=write)
    async def create_animation(plan: Animation) -> dict[str, Any]:
        """Save an editable workspace animation. Use animation_catalog for effect params and units.

        Source trim starts in seconds. Use rate numerator/denominator for output FPS.
        List effects in processing order. Stable IDs allow later revision. No pixels are rendered.
        """
        return await anyio.to_thread.run_sync(api.save_animation, jobs.workspace, plan)

    @server.tool(annotations=read)
    async def inspect_animation(path: str, frames: Optional[list[int]] = None) -> dict[str, Any]:
        """Read .animation.json or .effects.json and inspect up to 64 zero-based frames.

        Mixed programs return active operation IDs. Use order for revision-local stack IDs."""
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

        For .effects.json, use update, key or unkey on an ID from inspect_animation.
        For stack:i:j set fields.start/end (exclusive end), enabled, mix, mask or fields.params.
        Parameter keys use local frames and direct names like amplitude, mix, mask.center_x.
        Replace whole nested controls with fields.params. Within a stack, move or remove by ID.
        Add to id stack:i with fields holding one stack effect or {"copy_from":"stack:i:j"}.
        IDs refer to originals throughout a batch. Index is the current zero-based insertion
        position after removal. Add defaults to append. Inspect again to edit new copies.
        For top-level changes use save_effect_program.

        For .animation.json use op add with id and fields including kind. Update fields.params merges individual
        parameters, replacing a curve in full or resetting with null. Move uses a zero-based
        destination index after removal. Remove takes only op and id. The source stays intact.
        Use op key with key={parameter:"scale",frame:5,value:1.2,ease:"smooth"} for one key.
        Frames are local to the effect and allow its end boundary. Ease applies toward the next
        key. Use mix or mask.center_x as parameter too. Unkey deletes an interior key.
        """
        return await anyio.to_thread.run_sync(api.update_animation, jobs.workspace, path, changes, revision)

    @server.tool(annotations=write)
    async def render_animation(
        path: str,
        profile: Literal["preview", "prores", "ffv1"],
    ) -> dict[str, Any]:
        """Render an animation or effect program with an editable snapshot.

        Use preview for a compact H.264 MP4 with optional AAC audio.
        Use prores for 10-bit ProRes 422 HQ or ffv1 for lossless
        16-bit RGB after processing. Masters use PCM audio.
        SDR BT.709. Alpha is flattened over black.
        """
        return await anyio.to_thread.run_sync(
            api.preview_animation, jobs.workspace, path, profile
        )

    @server.tool(annotations=write)
    async def preview_animation(path: str) -> dict[str, Any]:
        """Render workspace .animation.json or .effects.json to a new SDR BT.709 MP4 plus editable snapshot.

        Uses the first video and optional audio, assumes BT.709 for untagged footage.
        Opacity previews over black. Inspect frames and revise mixed plans with save_effect_program.
        """
        return await anyio.to_thread.run_sync(api.preview_animation, jobs.workspace, path)

    @server.tool(annotations=read)
    async def review_animation(path: str, frames: list[int], omit: Optional[list[str]] = None) -> dict[str, Any]:
        """Compare source and processed frames before encoding. No plan changes or output file.

        Choose 1–12 distinct zero-based output frames and up to four enabled effect IDs in omit.
        For .effects.json use IDs from inspect_animation, including stack:step:operation.
        Each omission is evaluated independently. Positive white_delta_pp means more white pixels
        with that operation, in percentage points. Inspect visual intent before revising.
        """
        return await anyio.to_thread.run_sync(api.review_animation, jobs.workspace, path, frames, omit or [])

    @server.tool(annotations=read)
    async def check_animation(path: str) -> dict[str, Any]:
        """Check frame values and per-effect support for preview, After Effects, Fusion and CapCut.

        Mixed programs report path validation and local profiles only, without native export.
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
