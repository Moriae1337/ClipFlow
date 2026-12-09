"""Build preview FFmpeg arguments and filters from prepared source clocks."""

from typing import Mapping

from clipflow.contracts.plan import EditPlan
from clipflow.rendering.source_clock import SourceVideoClock
from clipflow.rendering.timeline import _preview_video_parts, _VideoPart


def build_preview_command(
    edit_plan: EditPlan,
    output_path: str,
    source_clocks: Mapping[str, SourceVideoClock],
    scale_width: int = 1280,
    scale_height: int = 720,
    fps: int = 30,
) -> list[str]:
    """Build the FFmpeg command without probing sources or performing I/O.

    :param source_clocks: Video-origin clocks keyed by source asset path.
    :raises ValueError: If preview bounds or source timestamps are invalid.
    :raises KeyError: If a source asset has no supplied clock.
    """
    video_parts, total_frames = _preview_video_parts(edit_plan, scale_width, scale_height, fps)
    seek_timestamps = [
        source_clocks[clip.asset_path].seek_timestamp(clip.source_start) for clip in edit_plan.clips
    ]
    return _assemble_preview_command(
        edit_plan, output_path, scale_width, scale_height, fps, video_parts, total_frames, seek_timestamps
    )


def _build_source_and_audio_inputs(
    edit_plan: EditPlan,
    seek_timestamps: list[str],
) -> tuple[list[str], int, int]:
    """Assemble FFmpeg input flags for video sources, music, and dialogue.

    :returns: Input arguments, music input index, dialogue start index.
    """
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostats", "-y"]
    for clip, seek_timestamp in zip(edit_plan.clips, seek_timestamps):
        cmd.extend(
            [
                "-seek_timestamp",
                "1",
                "-ss",
                seek_timestamp,
                "-t",
                f"{clip.source_end - clip.source_start:.6f}",
                "-i",
                clip.asset_path,
            ]
        )

    music_idx = len(edit_plan.clips)
    cmd.extend(["-i", edit_plan.music_path])
    dialogue_input_start = music_idx + 1
    for overlay in edit_plan.dialogue_overlays:
        cmd.extend(["-i", overlay.asset_path])
    return cmd, music_idx, dialogue_input_start


def _build_video_filtergraph(
    video_parts: list[_VideoPart],
    scale_width: int,
    scale_height: int,
    fps: int,
    total_frames: int,
) -> list[str]:
    """Construct video filters for black gaps, source transforms, and concatenation."""
    filter_parts: list[str] = []
    video_labels: list[str] = []
    for part_index, part in enumerate(video_parts):
        label = f"v{part_index}"
        video_labels.append(f"[{label}]")
        if part.input_index is None:
            filter_parts.append(
                f"color=c=black:s={scale_width}x{scale_height}:r={fps},"
                f"trim=end_frame={part.frame_count},"
                f"setpts=N/({fps}*TB)[{label}];"
            )
            continue

        # Pad short decodes with the last source frame, then use the exact
        # frame budget from the planned timeline rather than input PTS.
        pad_duration = (part.frame_count + 1) / fps
        filter_parts.append(
            f"[{part.input_index}:v]setpts=PTS-STARTPTS,"
            f"scale={scale_width}:{scale_height}:force_original_aspect_ratio=decrease,"
            f"pad={scale_width}:{scale_height}:(ow-iw)/2:(oh-ih)/2,setsar=1,"
            f"fps={fps}:start_time=0,"
            f"tpad=stop_mode=clone:stop_duration={pad_duration:.6f},"
            f"trim=end_frame={part.frame_count},"
            f"setpts=N/({fps}*TB)[{label}];"
        )

    if len(video_labels) == 1:
        filter_parts.append(f"{video_labels[0]}null[outv];")
    else:
        filter_parts.append(
            f"{''.join(video_labels)}concat=n={len(video_labels)}:v=1:a=0[joined];"
            f"[joined]trim=end_frame={total_frames},"
            f"setpts=N/({fps}*TB)[outv];"
        )
    return filter_parts


MUSIC_DUCK_GAIN = 0.325
MUSIC_DUCK_ATTACK_SECONDS = 0.2
MUSIC_DUCK_RELEASE_SECONDS = 0.5


def _music_duck_filter(edit_plan: EditPlan) -> str:
    """Return a music gain filter that lowers music under every dialogue overlay.

    Gain is 0.325 (about -10 dB) while a line plays, ramping down 0.2 s before it
    and back up over 0.5 s after it; times are edit-relative seconds.
    :returns: A filter with a trailing comma, or an empty string without dialogue.
    """
    if not edit_plan.dialogue_overlays:
        return ""
    attack, release = MUSIC_DUCK_ATTACK_SECONDS, MUSIC_DUCK_RELEASE_SECONDS
    # A line too quiet at the voice gain ceiling ducks the music deeper; without one the command stays as before.
    per_line = any(o.music_duck is not None for o in edit_plan.dialogue_overlays)
    depths = []
    for overlay in edit_plan.dialogue_overlays:
        start = max(0.0, overlay.timeline_start - edit_plan.music_start)
        end = start + overlay.source_end - overlay.source_start
        # Rising ramp before the line and falling ramp after it; min() keeps the plateau.
        ramp = f"min(clip((t{attack - start:+.3f})/{attack},0,1),clip(({end + release:.3f}-t)/{release},0,1))"
        if per_line:
            duck = overlay.music_duck if overlay.music_duck is not None else MUSIC_DUCK_GAIN
            ramp = f"{1 - duck:.3f}*{ramp}"
        depths.append(ramp)
    # FFmpeg's max() is binary, so nest it for several lines.
    depth = depths[0]
    for other in depths[1:]:
        depth = f"max({depth},{other})"
    # Quotes keep the expression's commas from splitting the filter chain.
    if per_line:
        return f"volume='1-{depth}':eval=frame,"
    return f"volume='1-{1 - MUSIC_DUCK_GAIN}*{depth}':eval=frame,"


END_FADE_SECONDS = 0.5  # the edit's sound fades out instead of cutting off on the last frame


def end_fade(total: float) -> tuple[float, float]:
    """Return the start and length of the closing fade of a ``total``-second edit; at most a quarter of it."""
    length = min(END_FADE_SECONDS, total / 4)
    return max(0.0, total - length), length


def _build_audio_filtergraph(
    edit_plan: EditPlan,
    music_idx: int,
    dialogue_input_start: int,
) -> list[str]:
    """Construct audio filters for music windowing, dialogue, mixing and the closing fade."""
    filter_parts: list[str] = []
    m_start = edit_plan.music_start
    m_end = edit_plan.music_end
    fade_start, fade_length = end_fade(m_end - m_start)
    fade = f"afade=t=out:st={fade_start:.3f}:d={fade_length:.3f}"
    filter_parts.append(
        f"[{music_idx}:a]atrim=start={m_start:.6f}:end={m_end:.6f},"
        f"asetpts=PTS-STARTPTS,{_music_duck_filter(edit_plan)}"
        "aresample=44100,aformat=channel_layouts=stereo[music]" + ";"
    )
    audio_labels = ["[music]"]
    for index, overlay in enumerate(edit_plan.dialogue_overlays):
        input_index = dialogue_input_start + index
        duration = overlay.source_end - overlay.source_start
        relative_start = max(0.0, overlay.timeline_start - edit_plan.music_start)
        delay_ms = round(relative_start * 1000)
        fade_out_start = max(0.0, duration - 0.06)
        filter_parts.append(
            f"[{input_index}:a]atrim=start={overlay.source_start:.3f}:end={overlay.source_end:.3f},"
            "asetpts=PTS-STARTPTS,highpass=f=90,lowpass=f=10000,dynaudnorm=f=150:g=9,"
            f"volume={overlay.gain:.3f},afade=t=in:st=0:d=0.035,"
            f"afade=t=out:st={fade_out_start:.3f}:d=0.06,"
            f"adelay={delay_ms}|{delay_ms},aresample=44100,aformat=channel_layouts=stereo[dialogue{index}];"
        )
        audio_labels.append(f"[dialogue{index}]")
    if edit_plan.dialogue_overlays:
        filter_parts.append(
            f"{''.join(audio_labels)}amix=inputs={len(audio_labels)}:duration=first:"
            "dropout_transition=0:normalize=0,"
            "alimiter=limit=0.95:level=false:latency=1," + fade + "[outa]"
        )
    else:
        filter_parts.append(f"[music]{fade}[outa]")
    return filter_parts


def _assemble_preview_command(
    edit_plan: EditPlan,
    output_path: str,
    scale_width: int,
    scale_height: int,
    fps: int,
    video_parts: list[_VideoPart],
    total_frames: int,
    seek_timestamps: list[str],
) -> list[str]:
    """Assemble inputs and filters from a validated timeline and source seeks."""
    cmd, music_idx, dialogue_start = _build_source_and_audio_inputs(edit_plan, seek_timestamps)
    video_filters = _build_video_filtergraph(video_parts, scale_width, scale_height, fps, total_frames)
    audio_filters = _build_audio_filtergraph(edit_plan, music_idx, dialogue_start)
    filtergraph = "".join(video_filters + audio_filters)

    cmd.extend(
        [
            "-filter_complex",
            filtergraph,
            "-map",
            "[outv]",
            "-map",
            "[outa]",
            # concat uses a microsecond time base; declare the encoder cadence
            # so MP4 keeps the final frame instead of inferring its duration.
            "-r",
            str(fps),
            "-frames:v",
            str(total_frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",  # Crucial for Telegram iOS / Android / Desktop compatibility!
            "-preset",
            "fast",
            "-crf",
            "22",
            "-c:a",
            "aac",
            "-ar",
            "44100",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",  # Instant streaming & thumbnail preview in Telegram chats!
            output_path,
        ]
    )

    return cmd
