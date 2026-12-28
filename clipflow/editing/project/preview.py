"""Render an EditPlan preview on its planned music-relative frame timeline."""

import logging
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Sequence

from clipflow.core import processes
from clipflow.core.contracts.effects.warps import DisplacementEffect
from clipflow.core.contracts.plan import EditPlan
from clipflow.core.contracts.sound.audio_timeline import AudioTimeline
from clipflow.picture.rendering.commands import (
    DRAFT_ENCODER,
    assemble_preview_command,
)
from clipflow.picture.rendering.frame_timeline import SourceVideoClock, has_effects, preview_video_parts
from clipflow.picture.rendering.mapped_renderer import (
    mapped_size,
    render_mapped_preview,
    validate_dialogue,
)
from clipflow.sound.mix.mix_render import write_master
from clipflow.sound.sound_timeline import build_edit_audio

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


def render_preview(
    edit_plan: EditPlan,
    output_path: str,
    scale_width: int = 1280,
    scale_height: int = 720,
    fps: int = 30,
    *,
    enhancement: Optional[dict] = None,
    scene_path: Optional[str] = None,
) -> str:
    """Render a preview with frame-quantized cuts and black timeline gaps.

    Args:
        scale_width: Output width in pixels.
        scale_height: Output height in pixels.
        fps: Output frame rate in frames per second.
        scene_path: Prepared, full-length scene WAV.

    Returns:
        Absolute output path.

    Raises:
        ValueError: If dimensions, timeline, timestamps, or output/input paths are invalid.
        RuntimeError: If timestamp probing or rendering fails.
    """
    return render_picture(edit_plan, output_path, scale_width, scale_height, fps, enhancement=enhancement,
                          audio=build_edit_audio(edit_plan, scene_path))


def render_reviewed_preview(edit_plan: EditPlan, output_path: str, observations: list, *,
                            scale_width: int = 1280, scale_height: int = 720, fps: int = 30,
                            scene_path: Optional[str] = None) -> str:
    """Render a mapped cut after the application verifies every visible speech interval."""
    if len(observations) != len(edit_plan.clips):
        raise ValueError("Missing speech review for mapped preview")
    offscreen = {i for i, speech in enumerate(observations) if speech == "none"}
    return render_picture(edit_plan, output_path, scale_width, scale_height, fps, reviewed_clips=offscreen,
                          audio=build_edit_audio(edit_plan, scene_path))


def _input_paths(edit_plan: EditPlan) -> list[str]:
    """List every file the preview reads, so its output cannot replace one of them."""
    steps = edit_plan.transitions
    stacks = [clip.effect_stack for clip in edit_plan.clips if clip.effect_stack]
    stacks += [stack for step in steps for stack in (step.outgoing, step.incoming, step.post) if stack is not None]
    return [
        *(clip.asset_path for clip in edit_plan.clips),
        *(step.track_matte.asset_path for step in steps if step.track_matte is not None and step.track_matte.asset_path),
        *(op.asset_path for stack in stacks for op in stack.effects if isinstance(op, DisplacementEffect) and op.asset_path),
    ]


def _check_result(result: subprocess.CompletedProcess, output: str) -> None:
    """Raise when FFmpeg failed or wrote nothing; log what else it said."""
    diagnostic_lines = [line for line in result.stderr.splitlines() if line.strip()]
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg rendering failed with exit code {result.returncode}:\n{result.stderr}"
        )
    if os.path.getsize(output) == 0:
        raise RuntimeError("FFmpeg completed without producing a nonempty preview")
    if diagnostic_lines:
        logger.warning(
            "FFmpeg completed with %d diagnostic lines: %s", len(diagnostic_lines), diagnostic_lines[0]
        )
        logger.debug("FFmpeg diagnostics:\n%s", result.stderr)


def _encode_files(cmd: list[str], folder: str) -> subprocess.CompletedProcess:
    """Keep repeated media paths within the Windows command line limit."""
    cwd = None
    if os.name == "nt" and len(subprocess.list2cmdline(cmd).encode("utf-16-le")) >= 2 * 32767:
        # The filter script and output already have absolute paths. Only shorten file inputs.
        cwd = folder
        for index, arg in enumerate(cmd):
            if arg == "-i":
                path = os.path.abspath(cmd[index + 1])
                try:
                    relative = os.path.join(".", os.path.relpath(path, folder))
                except ValueError:  # Different drives.
                    relative = path
                cmd[index + 1] = min(path, relative, key=len)
    return processes.run(cmd, cwd=cwd, stdin=subprocess.DEVNULL, capture_output=True, text=True)


def render_picture(edit_plan: EditPlan, output_path: str, scale_width: int, scale_height: int, fps: int, *,
                   reviewed_clips=(), enhancement=None, encoder: Sequence[str] = DRAFT_ENCODER,
                   audio: Optional[AudioTimeline] = None) -> str:
    """Render silent project pieces or a draft with one resolved stereo master."""
    if enhancement is not None:
        from clipflow.picture.rendering.enhance.enhancement import Enhancement, enhance_video

        enhancement = Enhancement.model_validate(enhancement)
    mapped = any(clip.time_map is not None for clip in edit_plan.clips)
    effects = has_effects(edit_plan)
    video_parts, total_frames = preview_video_parts(
        edit_plan, scale_width, scale_height, fps, allow_effects=True
    )
    if mapped or effects:
        validate_dialogue(edit_plan, reviewed_clips)
    sources = {name: Path(name) for track in audio.tracks for event in track.events
               for name in (event.path, event.stem) if name} if audio else {}
    destination = os.path.abspath(output_path)
    if any(
        os.path.normcase(os.path.realpath(path)) == os.path.normcase(os.path.realpath(destination))
        for path in [*_input_paths(edit_plan), *sources]
    ):
        raise ValueError("Preview output must not overwrite an input asset")

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    clocks: dict[str, SourceVideoClock] = {}
    seek_timestamps = _resolve_seek_timestamps(edit_plan, clocks)
    pipe_size: tuple[int, int] | None
    if effects:
        pipe_size = (scale_width, scale_height)
    else:
        pipe_size = mapped_size(edit_plan) if mapped else None
    descriptor, temporary = tempfile.mkstemp(
        prefix=".clipflow-preview-", suffix=os.path.splitext(destination)[1] or ".mp4", dir=out_dir
    )
    os.close(descriptor)
    script = temporary + ".filtergraph.txt"
    master = temporary + ".wav" if audio else None
    try:
        if audio and master is not None:
            try:
                write_master(audio, sources, Path(master))
            except subprocess.CalledProcessError as error:
                raise RuntimeError(f"Preview audio failed: {error.stderr.decode(errors='replace')[-1500:]}") from error
        cmd = assemble_preview_command(
            edit_plan, temporary, scale_width, scale_height, fps, video_parts, total_frames, seek_timestamps,
            pipe_size=pipe_size, encoder=encoder, master=master,
        )
        # Windows caps a command line at ~32k characters; a 173-clip song needs a 40k-character graph.
        graph = cmd.index("-filter_complex")
        with open(script, "w", encoding="utf-8") as handle:
            handle.write(cmd[graph + 1])
        cmd[graph : graph + 2] = ["-/filter_complex", script]
        # Inside the stdio MCP server stdin is the protocol pipe; FFmpeg must not read it.
        if effects:
            from clipflow.picture.rendering.effect_preview import render_effect_preview

            result = render_effect_preview(cmd, edit_plan, clocks, scale_width, scale_height, fps)
        elif pipe_size:
            result = render_mapped_preview(cmd, edit_plan, video_parts, clocks, pipe_size)
        else:
            result = _encode_files(cmd, out_dir)
        _check_result(result, temporary)
        if enhancement is None:
            os.replace(temporary, destination)
        else:
            enhance_video(temporary, destination, enhancement)
    finally:
        for leftover in (temporary, script, master):
            if not leftover:
                continue
            try:
                os.unlink(leftover)
            except FileNotFoundError:
                pass
            except OSError as error:
                logger.warning("Temporary preview cleanup failed for %s: %s", leftover, error)
    return destination
