"""Motion, graphics and effects."""

import json
import logging

logger = logging.getLogger(__name__)


async def _mask_sheet(actions, result):
    """Show the saved version even if decoding its review fails."""
    from mcp.types import TextContent

    saved = result if isinstance(result, list) else [TextContent(type="text", text=json.dumps(result, separators=(",", ":")))]
    try:
        report = json.loads(saved[0].text)
        options = dict(mask_id=report["mask_id"], version=report["version"])
        if prior := report.get("recipe", {}).get("source_version"):
            options["compare_to"] = prior
        parts = await actions.call("edit_visuals", "sequence", options)
    except Exception as error:
        logger.warning("No mask sheet: %s", error)
        return [*saved, TextContent(type="text", text="Mask saved. Retry review with sequence.")]
    return [*saved, *parts]


def register_visuals(server, actions, local):
    """Bind local picture operations."""

    @server.tool(structured_output=False, annotations=local)
    async def edit_visuals(action: str, options: dict):
        """Find effects via catalog (intent, fast=true, images=false). Render a plan with render
        (width, height, fps, plan.music_path, clips[].time_map.keyframes and interpolation="rife").
        Segment after retiming with video, start_frame, duration_frames, seed_frame,
        box=[left,top,right,bottom] in pixels and sheet=true. Check sequence and correct drift.
        Try compare_enhancement on a sample, then enhance with video and enhancement."""
        if action in ("segment", "correct") and "sheet" in options:
            options = dict(options)
            sheet = options.pop("sheet")
            if not isinstance(sheet, bool):
                raise ValueError("Use sheet=true or false")
            if sheet:
                saved = await actions.call("edit_visuals", action, options)
                return await _mask_sheet(actions, saved)
        return await actions.call("edit_visuals", action, options)
