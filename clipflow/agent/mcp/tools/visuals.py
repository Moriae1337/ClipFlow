"""Motion, graphics and layers."""

from typing import Literal

import anyio

from clipflow.agent.mcp.guides import EFFECT_ACTIONS
from clipflow.agent.mcp.render_review import TaskScope
from clipflow.agent.mcp.replies import compact_report
from clipflow.editing.project.project_effects import project_effects
from clipflow.editing.styles import STYLE_ACTIONS


def register_visuals(server, jobs, actions, reviews, render, local):
    """Bind motion, graphics and layer tools."""
    from mcp.types import ToolAnnotations

    @server.tool(structured_output=False, annotations=local)
    async def explore_motion(options: dict, action: Literal["inspect", "compare", "render"] = "inspect",
                             task_scope: TaskScope | None = None):
        """Inspect video, start, end (source seconds, up to 10 s) for motion and interpolation risks.

        Compare adds audio, optional music_start, speed (default 0.5), interpolation (auto/rife/film/off),
        width, height and fps. Compare one continuous action. Render accepts a custom plan.
        """
        if action == "render":
            return await render("explore_motion", action, options, task_scope)
        if action != "compare":
            return await actions.call("explore_motion", action, options)
        from clipflow.editing.review.compact_candidates import MotionComparison, compare_motion

        request = MotionComparison.model_validate(options)
        return await anyio.to_thread.run_sync(compare_motion, jobs.workspace, request)

    @server.tool(structured_output=False, annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
    async def design_graphics(action: str, options: dict):
        """Create editable graphics. Use catalog for VFX and transitions. Render trusted Blender or HyperFrames scenes.

        Preview samples Blender frames starting at 1. Inspect and revise existing graphics.
        Rendered media must be placed separately. Client approval is required for scene execution.
        """
        return await actions.call("design_graphics", action, options)

    @server.tool(structured_output=False, annotations=local)
    async def compose_layers(action: str, options: dict, task_scope: TaskScope | None = None):
        """Search VFX, assets and overlays together via catalog (intent, optional types list: vfx, asset, overlay).

        Use fast=true for keyword lookup, images=false to skip previews.
        To index new visual assets and overlays, use index_assets (op=next), describe sheets and save until done.
        Set layer_id, start_frame (zero-based), duration_frames and effects.effects. Add overlays via add with path.
        Audition with video, start_frame, duration_frames and candidates. The first matching catalog VFX
        can also appear with a suggested layer.
        Python edits can use EditSources.audition with the same arguments and intent. View sheets[0] as JPEG.
        Use EditSources.overlay(path, start_frame, duration_frames, peak_frame=hit) in a with block to
        blend a library file on BGR frames. Overlay timing aligns to the accent or the window center.
        For examples call project_context(guide_for='compose_layers'). Preview and render the latest composition.
        Use enhancement_models and compare_enhancement to test upscaling before export_edit(action='enhance').
        Use effects_at with plan and seconds, then extract_recipe by layer_id or after_clip.
        If nothing fits, write an effect via pixel_code.
        Only when asked, keep a preset via publish_recipe or an edit style via save_style (reuse: styles, style).
        Save rendered Blender or HyperFrames scenes via save_graphics. Use overlay_source to edit a copy.
        """
        if action in EFFECT_ACTIONS:
            request = EFFECT_ACTIONS[action].model_validate(options)
            return await anyio.to_thread.run_sync(project_effects, jobs.workspace, request)
        if action in STYLE_ACTIONS:
            model, run = STYLE_ACTIONS[action]
            return await anyio.to_thread.run_sync(run, jobs.workspace, model.model_validate(options))
        if action == "pixel_code":
            from clipflow.picture.effects.pixel_lab import check_pixel_code

            return await anyio.to_thread.run_sync(check_pixel_code, options)
        if action == "publish_recipe":
            from clipflow.picture.effects.custom_recipes import publish_visual

            return await anyio.to_thread.run_sync(publish_visual, jobs.workspace, options)
        if (action in ("render", "stack", "encode") and options.get("preview") is None
                and not options.get("transparent")):
            return await render("compose_layers", action, options, task_scope)
        if action in ("catalog", "audition"):
            from clipflow.picture.trials.context import hook_session

            token = hook_session.set(reviews.visual_session())
            try:
                return await actions.call("compose_layers", action, options)
            finally:
                hook_session.reset(token)
        result = await actions.call("compose_layers", action, options)
        return compact_report(result) if action == "color" else result
