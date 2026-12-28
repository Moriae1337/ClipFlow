"""Motion, graphics and layers."""

import json
import logging
from typing import Literal

from anyio.to_thread import run_sync

from clipflow.agent.mcp.guides import EFFECT_ACTIONS
from clipflow.agent.mcp.render_review import TaskScope
from clipflow.agent.mcp.replies import compact_report
from clipflow.editing import components
from clipflow.editing.project.project_effects import BatchAdjustment, apply_batch, project_effects
from clipflow.editing.styles import STYLE_ACTIONS

logger = logging.getLogger(__name__)


async def _mask_sheet(actions, result):
    """Show the saved version even if decoding its review fails."""
    from mcp.types import TextContent

    saved = result if isinstance(result, list) else [TextContent(type="text", text=compact_report(result))]
    try:
        report = json.loads(saved[0].text)
        options = dict(mask_id=report["mask_id"], version=report["version"])
        if prior := report.get("recipe", {}).get("source_version"):
            options["compare_to"] = prior
        parts = await actions.call("compose_layers", "sequence", options)
    except Exception as error:
        logger.warning("No mask sheet: %s", error)
        return [*saved, TextContent(type="text", text="Mask saved. Retry review with sequence.")]
    return [*saved, *parts]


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
        return await run_sync(compare_motion, jobs.workspace, request)

    @server.tool(structured_output=False, annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True))
    async def design_graphics(action: str, options: dict):
        """Create editable graphics. Use catalog for VFX and transitions. Render trusted Blender or HyperFrames scenes.

        Preview samples Blender frames starting at 1. Inspect and revise existing graphics.
        Place rendered media separately. Graphics trust covers scripts, .blend and Blender Live. Templates cover scripts only.
        """
        return await actions.call("design_graphics", action, options)

    @server.tool(structured_output=False, annotations=local)
    async def compose_layers(action: str, options: dict, task_scope: TaskScope | None = None):
        """Audition VFX against bypass (video,start_frame,duration_frames,intent or candidates).

        After retiming, segment (video,start_frame,duration_frames,seed_frame,
        box=[left,top,right,bottom] in pixels) isolates a subject. Use sheet=true on segment, refine or correct.
        Catalog VFX, assets and overlays (intent, optional types). fast=true uses keywords,
        images=false skips previews. For index_assets op=next, describe sheets and save until done.
        Set layer_id, start_frame (zero-based), duration_frames and effects.effects. Overlay via add (path).
        Approved effects use kind=python, id=python:<revision>, params={}.
        Batch adjust: plan, layer_id, effects, target (all_cuts, cuts, clips, beats). Fields via project_context.
        Python: EditSources.audition for JPEGs, EditSources.overlay in a with block for BGR.
        Try pixel_code for custom effects, compare_enhancement before export_edit enhance.
        Use effects_at (plan, seconds) then extract_recipe (layer_id or after_clip).
        Before delivery save reusable motion/color locally via save_component, DSP via mix_audio.save_dsp.
        Only on request publish_recipe, publish_component or save_style (shares dependencies).
        Blender/HyperFrames via save_graphics, edit copies via overlay_source. Guide via project_context.
        """
        if action == "grade" and "ref" in options:
            request = components.Component(ref=options["ref"])
            if not request.ref.startswith("color:"):
                raise ValueError("Expected a color preset.")
            preset = await run_sync(components.open_component, jobs.workspace, request)
            options = {**preset["grade"], **options}
            del options["ref"]
        if action == "adjust" and "plan" in options:
            return await run_sync(apply_batch, jobs.workspace, BatchAdjustment.model_validate(options))
        if action in EFFECT_ACTIONS:
            effect = EFFECT_ACTIONS[action].model_validate(options)
            return await run_sync(project_effects, jobs.workspace, effect)
        if action in STYLE_ACTIONS:
            model, run = STYLE_ACTIONS[action]
            return await run_sync(run, jobs.workspace, model.model_validate(options))
        if action == "pixel_code":
            from clipflow.picture.effects.pixel_lab import check_pixel_code

            return await run_sync(check_pixel_code, options)
        if action == "publish_recipe":
            from clipflow.picture.effects.custom_recipes import publish_visual

            return await run_sync(publish_visual, jobs.workspace, options)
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
        if action in ("segment", "correct", "refine") and "sheet" in options:
            options = dict(options)
            sheet = options.pop("sheet")
            if not isinstance(sheet, bool):
                raise ValueError("Use sheet=true or false")
            if sheet:
                saved = await actions.call("compose_layers", action, options)
                return await _mask_sheet(actions, saved)
        result = await actions.call("compose_layers", action, options)
        return compact_report(result) if action == "color" else result
