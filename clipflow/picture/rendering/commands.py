"""Build FFmpeg arguments: preview filters and the encoder of the final picture.

`CLIPFLOW_ENCODER` selects `auto` (NVIDIA's encoder when it works, otherwise x264) or `cpu`.
"""

import os
from functools import lru_cache
from typing import Mapping, Optional, Sequence

from clipflow.core import processes
from clipflow.core.contracts.plan import EditPlan
from clipflow.picture.rendering.frame_decoder import raw_video_input
from clipflow.picture.rendering.frame_timeline import (
    SourceVideoClock,
    VideoPart,
    has_effects,
    preview_video_parts,
)

# Graded or layered projects encode shots twice, so the first loss stays small even in rough drafts.
REENCODED_CRF = 17
# Written into the stream itself, because a raw frame pipe carries no color tags.
BT709_TAGS = ("-bsf:v", "h264_metadata=video_full_range_flag=0:colour_primaries=1:transfer_characteristics=1:"
              "matrix_coefficients=1")
_refused: set = set()


@lru_cache(maxsize=1)
def _nvenc_works() -> bool:
    """Encode a few frames, because FFmpeg lists the encoder even without a suitable card."""
    try:
        return not processes.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=black:s=640x360:r=24", "-frames:v", "4",
             "-c:v", "h264_nvenc", "-preset", "p4", "-f", "null", "-"], capture_output=True, timeout=30,
        ).returncode
    except Exception:  # A missing or stuck driver only means that x264 encodes.
        return False


def final_encoder(crf: int) -> tuple[str, ...]:
    """Return FFmpeg codec arguments for a constant quality."""
    mode = os.environ.get("CLIPFLOW_ENCODER", "auto").strip().lower() or "auto"
    if mode not in ("auto", "cpu"):
        raise ValueError("CLIPFLOW_ENCODER must be auto or cpu.")
    # CQ 0 means automatic quality in NVENC, so a lossless request stays with x264.
    if mode == "auto" and crf and "h264_nvenc" not in _refused and _nvenc_works():
        return ("-c:v", "h264_nvenc", "-preset", "p4", "-tune", "hq", "-rc", "vbr", "-b:v", "0", "-cq", str(crf))
    return ("-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf))


def refuse_hardware() -> None:
    """Use x264 for the rest of the process after the card rejects a real picture."""
    _refused.add("h264_nvenc")


# Codec first, then its options.
DRAFT_ENCODER = ("-c:v", "libx264", "-preset", "fast", "-crf", "22")


def build_preview_command(
    edit_plan: EditPlan,
    output_path: str,
    source_clocks: Mapping[str, SourceVideoClock],
    scale_width: int = 1280,
    scale_height: int = 720,
    fps: int = 30,
    *,
    encoder: Sequence[str] = DRAFT_ENCODER,
) -> list[str]:
    """Build the FFmpeg command without probing sources or performing I/O.

    Args:
        source_clocks: Video-origin clocks keyed by source asset path.

    Raises:
        ValueError: If preview bounds or source timestamps are invalid.
        KeyError: If a source asset has no supplied clock.
    """
    if any(clip.time_map is not None for clip in edit_plan.clips):
        raise ValueError("Time maps require render_preview to supply the frame pipe.")
    video_parts, total_frames = preview_video_parts(edit_plan, scale_width, scale_height, fps)
    seek_timestamps = [
        source_clocks[clip.asset_path].seek_timestamp(clip.source_start) for clip in edit_plan.clips
    ]
    return assemble_preview_command(
        edit_plan, output_path, scale_width, scale_height, fps, video_parts, total_frames, seek_timestamps,
        encoder=encoder,
    )


def _build_source_and_audio_inputs(
    edit_plan: EditPlan,
    seek_timestamps: list[str],
    pipe_input: Optional[list[str]] = None,
) -> tuple[list[str], int, int]:
    """Assemble FFmpeg input flags for video sources, music, and dialogue.

    Returns:
        Input arguments, music input index, dialogue start index.
    """
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostats", "-y"]
    music_idx = 0
    if pipe_input:
        cmd.extend(["-nostdin", *pipe_input])
        music_idx += 1
    for clip, seek_timestamp in zip(edit_plan.clips, seek_timestamps):
        if clip.time_map is not None:
            continue
        music_idx += 1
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

    cmd.extend(["-i", edit_plan.music_path])
    dialogue_input_start = music_idx + 1
    for overlay in edit_plan.dialogue_overlays:
        cmd.extend(["-i", overlay.asset_path])
    return cmd, music_idx, dialogue_input_start


def _playback_filter(speed: float) -> str:
    """Build the timestamp filter for constant-speed playback."""
    if speed == 1.0:
        return "setpts=PTS-STARTPTS"

    return f"settb=AVTB,setpts=(PTS-STARTPTS)/{speed}"


def _mapped_inputs(edit_plan: EditPlan, parts: list[VideoPart]) -> tuple[list[str], dict[int, str]]:
    """Split pipe input zero in timeline order while retaining original clip indices."""
    labels = {}
    ordinary = 1
    for index, clip in enumerate(edit_plan.clips):
        if clip.time_map is None:
            labels[index] = f"[{ordinary}:v]"
            ordinary += 1
    mapped = [(p.input_index, p.frame_count) for p in parts
              if p.input_index is not None and p.input_index not in labels]
    filters = []
    if len(mapped) > 1:
        outputs = "".join(f"[pipe{i}]" for i in range(len(mapped)))
        filters.append(f"[0:v]split={len(mapped)}{outputs};")
    offset = 0
    for i, (index, count) in enumerate(mapped):
        source = f"[pipe{i}]" if len(mapped) > 1 else "[0:v]"
        label = f"[mapped{i}]"
        filters.append(
            f"{source}trim=start_frame={offset}:end_frame={offset + count},"
            f"setpts=PTS-STARTPTS{label};"
        )
        labels[index] = label
        offset += count
    return filters, labels


def _build_video_filtergraph(
    video_parts: list[VideoPart],
    scale_width: int,
    scale_height: int,
    fps: int,
    total_frames: int,
    speeds: list[float],
    inputs: Optional[dict[int, str]] = None,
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
        playback = _playback_filter(speeds[part.input_index])

        source = inputs[part.input_index] if inputs else f"[{part.input_index}:v]"
        filter_parts.append(
            f"{source}{playback},"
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


# A 13-16 dB dip pumping under five close lines sounded artificial; the user wanted
# it barely heard. The music dips 4 dB, and 4 dB more in the voice band, so bass and rhythm stay put.
MUSIC_DUCK_GAIN = 0.631  # about -4 dB
MUSIC_DUCK_ATTACK_SECONDS = 0.4
MUSIC_DUCK_RELEASE_SECONDS = 1.2
MUSIC_DUCK_HOLD_SECONDS = 2.0  # a pause shorter than this keeps the music down instead of pumping
VOICE_BAND_HZ = (300, 4000)


def _duck_spans(edit_plan: EditPlan) -> list[tuple[float, float, float]]:
    """Return edit-relative `(start, end, gain)` dips, joining lines closer than the hold; the deeper gain wins."""
    spans: list[list[float]] = []
    lines = sorted(
        (max(0.0, o.timeline_start - edit_plan.music_start), o.source_end - o.source_start,
         o.music_duck if o.music_duck is not None else MUSIC_DUCK_GAIN)
        for o in edit_plan.dialogue_overlays)
    for start, length, gain in lines:
        end = start + length
        if spans and start - spans[-1][1] < MUSIC_DUCK_HOLD_SECONDS:
            spans[-1][1], spans[-1][2] = max(spans[-1][1], end), min(spans[-1][2], gain)
        else:
            spans.append([start, end, gain])
    return [(a, b, g) for a, b, g in spans]


def _music_duck_filter(edit_plan: EditPlan) -> str:
    """Return music filters that dip the music softly under dialogue, and the voice band once more.

    Each dip eases in over 0.4 s before a line and out over 1.2 s after it on a cosine curve; lines
    closer than 2 s share one dip. Times are edit-relative seconds.

    Returns:
        Filters with a trailing comma, or an empty string without dialogue or with no dip.
    """
    spans = [s for s in _duck_spans(edit_plan) if s[2] < 1.0]
    if not spans:
        return ""
    attack, release = MUSIC_DUCK_ATTACK_SECONDS, MUSIC_DUCK_RELEASE_SECONDS
    depths = []
    for start, end, gain in spans:
        ramp = f"min(clip((t{attack - start:+.3f})/{attack},0,1),clip(({end + release:.3f}-t)/{release},0,1))"
        depths.append(f"{1 - gain:.3f}*(0.5-0.5*cos(PI*{ramp}))")
    # FFmpeg's max() is binary, so nest it for several dips.
    depth = depths[0]
    for other in depths[1:]:
        depth = f"max({depth},{other})"
    low, high = VOICE_BAND_HZ
    # Quotes keep the expression's commas from splitting the filter chain.
    dip = f"volume='1-{depth}':eval=frame"
    return (f"{dip},acrossover=split={low} {high}[duck_low][duck_voice][duck_high];[duck_voice]{dip}[duck_band];"
            "[duck_low][duck_band][duck_high]amix=inputs=3:normalize=0,")


def build_audio_filtergraph(
    edit_plan: EditPlan,
    music_idx: int,
    dialogue_input_start: int,
) -> list[str]:
    """Construct audio filters for music windowing, dialogue and mixing."""
    filter_parts: list[str] = []
    m_start = edit_plan.music_start
    m_end = edit_plan.music_end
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
            "alimiter=limit=0.95:level=false:latency=1[outa]"
        )
    else:
        filter_parts.append("[music]anull[outa]")
    return filter_parts


def assemble_preview_command(
    edit_plan: EditPlan,
    output_path: str,
    scale_width: int,
    scale_height: int,
    fps: int,
    video_parts: list[VideoPart],
    total_frames: int,
    seek_timestamps: list[str],
    pipe_size: Optional[tuple[int, int]] = None,
    *,
    encoder: Sequence[str] = DRAFT_ENCODER,
) -> list[str]:
    """Assemble inputs and filters from a validated timeline and source seeks."""
    pipe_input = raw_video_input(*pipe_size, fps) if pipe_size else None
    if has_effects(edit_plan):
        if not pipe_input:
            raise ValueError("Missing effect frame pipe.")
        cmd, music_idx, dialogue_start = _build_source_and_audio_inputs(edit_plan, [], pipe_input)
        prefix, video_filters = [], ["[0:v]setsar=1[outv];"]
    else:
        cmd, music_idx, dialogue_start = _build_source_and_audio_inputs(edit_plan, seek_timestamps, pipe_input)
        prefix, inputs = _mapped_inputs(edit_plan, video_parts) if pipe_size else ([], None)
        video_filters = _build_video_filtergraph(
            video_parts,
            scale_width,
            scale_height,
            fps,
            total_frames,
            speeds=[clip.speed for clip in edit_plan.clips],
            inputs=inputs,
        )
    audio_filters = build_audio_filtergraph(edit_plan, music_idx, dialogue_start)
    filtergraph = "".join(prefix + video_filters + audio_filters)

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
            *encoder[:2],
            "-pix_fmt",
            "yuv420p",  # Crucial for Telegram iOS / Android / Desktop compatibility!
            *encoder[2:],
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
