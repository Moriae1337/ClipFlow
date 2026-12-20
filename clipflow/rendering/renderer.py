"""Render an EditPlan preview on its planned music-relative frame timeline."""

import logging
import os
import subprocess
import tempfile
from typing import Optional

from clipflow.contracts.effect_stack import DisplacementEffect
from clipflow.contracts.plan import EditPlan
from clipflow.rendering.commands import _assemble_preview_command
from clipflow.rendering.commands import build_preview_command as build_preview_command
from clipflow.rendering.mapped_renderer import _mapped_size, _render_mapped_preview, _validate_dialogue
from clipflow.rendering.source_clock import SourceVideoClock
from clipflow.rendering.timeline import _has_effects, _preview_video_parts
from clipflow.tracing import annotate_trace, traced

logger = logging.getLogger(__name__)


def _resolve_seek_timestamps(
    edit_plan: EditPlan, source_clocks: Optional[dict[str, SourceVideoClock]] = None
) -> list[str]:
    """Probe unique source clocks and compute seek timestamps in clip order."""
    if source_clocks is None:
        source_clocks = {}
    seek_timestamps: list[str] = []
    for clip in edit_plan.clips:
        if clip.asset_path not in source_clocks:
            source_clocks[clip.asset_path] = SourceVideoClock.from_source(clip.asset_path)
        clock = source_clocks[clip.asset_path]
        seek_timestamp = clock.seek_timestamp(clip.source_start)
        logger.debug(
            "Source seek: %s | relative=%.9f | video_origin=%.9f | timestamp=%s",
            clip.asset_path,
            clip.source_start,
            float(clock.start_timestamp),
            seek_timestamp,
        )
        seek_timestamps.append(seek_timestamp)
    return seek_timestamps


@traced("render.ffmpeg_preview")
def render_preview(
    edit_plan: EditPlan,
    output_path: str,
    scale_width: int = 1280,
    scale_height: int = 720,
    fps: int = 30,
    *,
    enhancement: Optional[dict] = None,
) -> str:
    """Render a preview with frame-quantized cuts and black timeline gaps.

    :param scale_width: Output width in pixels.
    :param scale_height: Output height in pixels.
    :param fps: Output frame rate in frames per second.
    :returns: Absolute output path.
    :raises ValueError: If dimensions, timeline, timestamps, or output/input paths are invalid.
    :raises RuntimeError: If timestamp probing or rendering fails.
    """
    return _render(edit_plan, output_path, scale_width, scale_height, fps, (), enhancement)


@traced("render.ffmpeg_preview")
def render_reviewed_preview(edit_plan: EditPlan, output_path: str, observations: list) -> str:
    """Render a mapped cut after the application verifies every visible speech interval."""
    if len(observations) != len(edit_plan.clips):
        raise ValueError("Missing speech review for mapped preview")
    offscreen = {i for i, speech in enumerate(observations) if speech == "none"}
    return _render(edit_plan, output_path, 1280, 720, 30, offscreen)


def _render(edit_plan, output_path, scale_width, scale_height, fps, reviewed_clips, enhancement=None):
    """Use the same preview and audio pipeline for both review modes."""
    if enhancement is not None:
        from clipflow.rendering.enhancement import Enhancement, enhance_video

        enhancement = Enhancement.model_validate(enhancement)
    mapped = any(clip.time_map is not None for clip in edit_plan.clips)
    effects = _has_effects(edit_plan)
    video_parts, total_frames = _preview_video_parts(
        edit_plan, scale_width, scale_height, fps, allow_effects=True
    )
    if mapped or effects:
        _validate_dialogue(edit_plan, reviewed_clips)
    destination = os.path.abspath(output_path)
    stacks = [clip.effect_stack for clip in edit_plan.clips if clip.effect_stack]
    stacks.extend(stack for step in edit_plan.transitions for stack in (step.outgoing, step.incoming))
    stacks.extend(step.post for step in edit_plan.transitions if step.post is not None)
    inputs = (
        [clip.asset_path for clip in edit_plan.clips]
        + [step.track_matte.asset_path for step in edit_plan.transitions if step.track_matte is not None and step.track_matte.asset_path]
        + [op.asset_path for stack in stacks for op in stack.effects if isinstance(op, DisplacementEffect) and op.asset_path]
        + [edit_plan.music_path]
        + [overlay.asset_path for overlay in edit_plan.dialogue_overlays]
    )
    if any(
        os.path.normcase(os.path.realpath(path)) == os.path.normcase(os.path.realpath(destination))
        for path in inputs
    ):
        raise ValueError("Preview output must not overwrite an input asset")
    annotate_trace(
        resource_lane="render",
        media_seconds=total_frames / fps,
        clip_count=len(edit_plan.clips),
        frame_count=total_frames,
        fps=fps,
        output=os.path.basename(output_path),
    )

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    clocks: dict[str, SourceVideoClock] = {}
    seek_timestamps = _resolve_seek_timestamps(edit_plan, clocks)
    if effects:
        pipe_size = (scale_width, scale_height)
    else:
        pipe_size = _mapped_size(edit_plan) if mapped else None
    descriptor, temporary = tempfile.mkstemp(
        prefix=".clipflow-preview-", suffix=os.path.splitext(destination)[1] or ".mp4", dir=out_dir
    )
    os.close(descriptor)
    script = temporary + ".filtergraph.txt"
    try:
        cmd = _assemble_preview_command(
            edit_plan, temporary, scale_width, scale_height, fps, video_parts, total_frames, seek_timestamps,
            pipe_size=pipe_size,
        )
        # Windows caps a command line at ~32k characters; a 173-clip song needs a 40k-character graph.
        graph = cmd.index("-filter_complex")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write(cmd[graph + 1])
        cmd[graph : graph + 2] = ["-/filter_complex", script]
        # Inside the stdio MCP server stdin is the protocol pipe; FFmpeg must not read it.
        if effects:
            from clipflow.rendering.effect_preview import render_effect_preview

            result = render_effect_preview(cmd, edit_plan, clocks, scale_width, scale_height, fps)
        elif pipe_size:
            result = _render_mapped_preview(cmd, edit_plan, video_parts, clocks, pipe_size)
        else:
            result = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        diagnostic_lines = [line for line in result.stderr.splitlines() if line.strip()]
        annotate_trace(returncode=result.returncode, diagnostic_lines=len(diagnostic_lines))
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg rendering failed with exit code {result.returncode}:\n{result.stderr}"
            )
        if os.path.getsize(temporary) == 0:
            raise RuntimeError("FFmpeg completed without producing a nonempty preview")
        if diagnostic_lines:
            logger.warning(
                "FFmpeg completed with %d diagnostic lines: %s", len(diagnostic_lines), diagnostic_lines[0]
            )
            logger.debug("FFmpeg diagnostics:\n%s", result.stderr)
        if enhancement is None:
            os.replace(temporary, destination)
        else:
            enhance_video(temporary, destination, enhancement)
    finally:
        for leftover in (temporary, script):
            try:
                os.unlink(leftover)
            except FileNotFoundError:
                pass
            except OSError as error:
                logger.warning("Temporary preview cleanup failed for %s: %s", leftover, error)
    return destination
