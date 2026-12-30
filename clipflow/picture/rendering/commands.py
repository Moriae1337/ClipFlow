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


def _video_inputs(
    edit_plan: EditPlan,
    seek_timestamps: list[str],
    pipe_input: Optional[list[str]] = None,
) -> list[str]:
    """Open picture sources in filter input order."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "warning", "-nostats", "-y"]
    if pipe_input:
        cmd.extend(["-nostdin", *pipe_input])
    for clip, seek_timestamp in zip(edit_plan.clips, seek_timestamps):
        if clip.time_map is not None:
            continue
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

    return cmd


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
    master: Optional[str] = None,
) -> list[str]:
    """Assemble inputs and filters from a validated timeline and source seeks."""
    pipe_input = raw_video_input(*pipe_size, fps) if pipe_size else None
    effects = has_effects(edit_plan)
    if effects:
        if not pipe_input:
            raise ValueError("Missing effect frame pipe.")
        cmd = _video_inputs(edit_plan, [], pipe_input)
        prefix, video_filters = [], ["[0:v]setsar=1[outv];"]
    else:
        cmd = _video_inputs(edit_plan, seek_timestamps, pipe_input)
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
    filtergraph = "".join(prefix + video_filters).removesuffix(";")
    if master:
        audio_index = 1 if effects else int(bool(pipe_size)) + sum(
            clip.time_map is None for clip in edit_plan.clips
        )
        cmd.extend(["-i", master])
    cmd.extend(
        [
            "-filter_complex",
            filtergraph,
            "-map",
            "[outv]",
            *(["-map", f"{audio_index}:a:0"] if master else ["-an"]),
            # concat uses a microsecond time base; declare the encoder cadence
            # so MP4 keeps the final frame instead of inferring its duration.
            "-r",
            str(fps),
            # A frame limit also stops the audio encoder before the master ends.
            *([] if master else ["-frames:v", str(total_frames)]),
            *encoder[:2],
            "-pix_fmt",
            "yuv420p",  # Crucial for Telegram iOS / Android / Desktop compatibility!
            *encoder[2:],
            *(["-c:a", "aac", "-b:a", "320k"] if master else []),
            "-movflags",
            "+faststart",  # Instant streaming & thumbnail preview in Telegram chats!
            output_path,
        ]
    )

    return cmd
