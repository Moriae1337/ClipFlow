"""Render the clips of a plan as one silent video: select frames, crop or fit them and pipe them to FFmpeg."""

import json
from collections.abc import Generator, Sequence
from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import BinaryIO, Optional

import av
import numpy as np
from av.video.reformatter import VideoReformatter

from clipflow.core import processes
from clipflow.core.contracts.plan import EditPlan, Framing, TimelineClip
from clipflow.core.contracts.time_map import TimeKeyframe, TimeMap, reaches_frame
from clipflow.picture.rendering.enhance.interpolation import InterpolationSession
from clipflow.picture.rendering.frame_decoder import DecodedFrame, SourceVideoClock, decode_frames
from clipflow.picture.rendering.stream_info import has_rotation, is_sdr_yuv420p

# Placing clips on whole output frames.

@dataclass(frozen=True)
class VideoPart:
    """A source clip or a black gap occupying an exact number of frames."""

    input_index: Optional[int]
    frame_count: int


def timeline_video_parts(edit_plan: EditPlan, fps: int) -> tuple[list[VideoPart], int]:
    """Quantize timeline timestamps into a contiguous preview frame sequence.

    Args:
        fps: Positive preview frame rate in frames per second.

    Returns:
        Parts in timeline order, including black gaps, and total frame count.

    Raises:
        ValueError: If clips overlap, exceed the timeline window, or cannot fit a frame.
    """
    if fps <= 0:
        raise ValueError("Preview fps must be positive.")
    total_frames = edit_plan.frame_at(edit_plan.timeline_end, fps)
    if total_frames < 1:
        raise ValueError("Timeline window must contain at least one preview frame.")

    parts: list[VideoPart] = []
    cursor_frame = 0
    previous_end = edit_plan.timeline_start
    for input_index, clip in sorted(
        enumerate(edit_plan.clips), key=lambda indexed: indexed[1].timeline_start
    ):
        if clip.timeline_start < edit_plan.timeline_start - 1e-3:
            raise ValueError(
                f"A video clip starts at {clip.timeline_start:g} s, before the timeline window. The edit "
                f"runs from timeline_start {edit_plan.timeline_start:g} to timeline_end {edit_plan.timeline_end:g}."
            )
        if clip.timeline_end > edit_plan.timeline_end + 1e-3:
            raise ValueError("A video clip ends after the selected timeline window.")
        start_frame, end_frame = edit_plan.clip_frames(clip, fps)
        if clip.timeline_start < previous_end - 1e-3 or (cursor_frame > 0 and start_frame < cursor_frame):
            raise ValueError("Overlapping video clips cannot be rendered as one preview track.")

        if start_frame < 0 or end_frame > total_frames:
            raise ValueError("A video clip falls outside the preview frame window.")
        if end_frame <= start_frame:
            raise ValueError("A video clip is shorter than one preview frame.")
        if start_frame > cursor_frame:
            parts.append(VideoPart(None, start_frame - cursor_frame))
        parts.append(VideoPart(input_index, end_frame - start_frame))
        cursor_frame = end_frame
        previous_end = clip.timeline_end

    if cursor_frame < total_frames:
        parts.append(VideoPart(None, total_frames - cursor_frame))
    return parts, total_frames


# Choosing the source frame of every output frame.

_REVERSE_WINDOW = 0.5  # Source seconds held decoded, which bounds memory on large frames.


_Pair = tuple[float, DecodedFrame, Optional[DecodedFrame]]  # Source second, frame on screen and the next one.


def _forward_pairs(path: str, targets: Sequence[float], start: float, end: float,
                   clock: SourceVideoClock) -> Generator[_Pair, None, None]:
    """Yield the frame on screen and the next one for targets that never go back, decoding once."""
    with closing(decode_frames(path, start, end, clock)) as frames:
        current = next(frames, None)
        if current is None:
            raise ValueError("No source frames available.")
        following = next(frames, None)
        for target in targets:
            while following is not None and following.timestamp < end and reaches_frame(target, following.timestamp):
                current = following
                following = next(frames, None)
            yield target, current, following


def _turning_pairs(path: str, targets: Sequence[float], start: float, end: float,
                   clock: SourceVideoClock) -> Generator[_Pair, None, None]:
    """Yield the same pairs for targets that also go back, decoding short windows in the travel direction."""
    low, high = 0.0, -1.0
    held: list[DecodedFrame] = []
    for i, target in enumerate(targets):
        if not low <= target <= high:
            j = i + 1
            while j < len(targets) and targets[j] == target:
                j += 1
            if j < len(targets) and targets[j] > target and target < end:
                low, high = target, min(end, target + _REVERSE_WINDOW)
            else:
                low, high = max(start, min(target, end) - _REVERSE_WINDOW), min(end, target + 1e-6)
            with closing(decode_frames(path, low, high, clock)) as frames:
                held = list(frames)
            if not held:
                raise ValueError("No source frames available.")
        k = 0
        while k + 1 < len(held) and held[k + 1].timestamp < end and reaches_frame(target, held[k + 1].timestamp):
            k += 1
        yield target, held[k], held[k + 1] if k + 1 < len(held) else None


def select_mapped_frames(
    path: str,
    time_map: TimeMap,
    frame_count: int,
    clock: SourceVideoClock,
    *,
    interpolation: str = "off",
    session: Optional[InterpolationSession] = None,
) -> Generator[DecodedFrame, None, None]:
    """Stream the source frame of every output frame for a time map that may hold or reverse.

    Args:
        interpolation: How `session` fills the time between two source frames.
        session: Draws in-between frames and counts its decisions. Without it frames are shown as they are.
    """
    targets = time_map.sample_frames(frame_count)
    start, end = time_map.source_range
    if start == end:
        end = start + 1e-3  # A held frame still needs an interval to decode.
    pairs = _forward_pairs if time_map.forward else _turning_pairs
    with closing(pairs(path, targets, start, end, clock)) as selected:
        for target, current, following in selected:
            if session is None:
                yield current
            else:
                yield session.select(interpolation, current, following, target, start, end)


# Fitting pictures to the output.

def _black(width: int, height: int) -> np.ndarray:
    """Create a limited-range black I420 canvas."""
    canvas = np.full((height * 3 // 2, width), 128, np.uint8)
    canvas[:height] = 16
    return canvas


def _check_source(clip: TimelineClip) -> None:
    """Refuse footage whose raw pictures would come out with wrong colors, shape or timing."""
    entries = "stream=duration,pix_fmt,color_range,color_transfer,sample_aspect_ratio:stream_side_data=rotation"
    probe = processes.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", entries, "-of", "json", clip.asset_path],
        capture_output=True, text=True, timeout=60,
    )
    if probe.returncode:
        raise RuntimeError(f"Could not probe video {clip.asset_path}: {probe.stderr.strip()}")
    streams = json.loads(probe.stdout)["streams"]
    if not streams:
        raise ValueError("Missing source video stream.")
    info = streams[0]
    if not is_sdr_yuv420p(info) or has_rotation(info):
        raise ValueError("Retiming and framing require upright SDR YUV420P video.")
    if clip.framing is None:
        return
    if info.get("color_range") == "pc" or info.get("sample_aspect_ratio", "1:1") not in {"1:1", "N/A", "0:1"}:
        raise ValueError("Framing requires square pixels and limited-range color.")
    duration = float(info.get("duration", "nan"))
    if isfinite(duration) and clip.source_end > duration + 1e-6:
        raise ValueError("A framed clip exceeds the source video.")


def _crop(frame: av.VideoFrame, framing: Framing, width: int, height: int) -> np.ndarray:
    """Cut the framed area out of the decoded picture on the chroma grid."""
    unit = min(frame.width / width, frame.height / height) / framing.zoom
    w, h = (max(2, 2 * round(size * unit / 2)) for size in (width, height))
    x, y = (2 * round(min(max(center * size - part / 2, 0), size - part) / 2)
            for center, size, part in ((framing.x, frame.width, w), (framing.y, frame.height, h)))
    raw = frame.reformat(format="yuv420p").to_ndarray()
    luma, chroma = raw[: frame.height], raw[frame.height :].reshape(2, frame.height // 2, frame.width // 2)
    part = np.empty((h * 3 // 2, w), np.uint8)
    part[:h] = luma[y : y + h, x : x + w]
    part[h:].reshape(2, h // 2, w // 2)[:] = chroma[:, y // 2 : (y + h) // 2, x // 2 : (x + w) // 2]
    return av.VideoFrame.from_ndarray(part, format="yuv420p").reformat(width=width, height=height).to_ndarray()


def _fit(frame: av.VideoFrame, width: int, height: int, scaler: VideoReformatter) -> np.ndarray:
    """Fit to an even I420 canvas, centering on the chroma grid."""
    ratio = min(width / frame.width, height / frame.height)
    w, h = (max(2, 2 * round(size * ratio / 2)) for size in (frame.width, frame.height))
    raw = scaler.reformat(frame, width=w, height=h, format="yuv420p", interpolation="BICUBIC").to_ndarray()
    if (w, h) == (width, height):
        return raw
    x, y = (width - w) // 4 * 2, (height - h) // 4 * 2
    canvas = _black(width, height)
    canvas[y : y + h, x : x + w] = raw[:h]
    uv = canvas[height:].reshape(2, height // 2, width // 2)
    uv[:, y // 2 : (y + h) // 2, x // 2 : (x + w) // 2] = raw[h:].reshape(2, h // 2, w // 2)
    return canvas


def _pictures(clip: TimelineClip, count: int, width: int, height: int,
              session: InterpolationSession) -> Generator[np.ndarray, None, None]:
    """Yield the clip's output pictures, retimed first and then cropped or fitted."""
    scaler = VideoReformatter()  # Setting it up again for every frame doubles the time.
    # Without a map, avoid falling one picture behind at a rounded PTS boundary.
    curve = clip.time_map or TimeMap((TimeKeyframe(0, clip.source_start + 1e-9),
                                      TimeKeyframe(clip.clip_duration, clip.source_end + 1e-9)))
    with closing(select_mapped_frames(
        clip.asset_path, curve, count, SourceVideoClock.from_source(clip.asset_path), interpolation=clip.interpolation,
        session=session if clip.time_map else None,
    )) as frames:
        for item in frames:
            if clip.time_map:
                session.observe(item)
            if clip.framing is None:
                yield _fit(item.frame, width, height, scaler)
            else:
                yield _crop(item.frame, clip.framing, width, height)


def _write(stream: BinaryIO, plan: EditPlan, width: int, height: int, fps: int,
           session: InterpolationSession) -> None:
    """Write the whole edit in timeline order, one live clip reader at a time."""
    cursor = 0
    for part in timeline_video_parts(plan, fps)[0]:
        if part.input_index is None:
            black = _black(width, height).tobytes()
            for _ in range(part.frame_count):
                stream.write(black)
        else:
            clip = plan.clips[part.input_index]
            if clip.time_map:
                session.begin_clip(part.input_index, cursor)
            with closing(_pictures(clip, part.frame_count, width, height, session)) as pictures:
                for picture in pictures:
                    stream.write(picture.tobytes())
        cursor += part.frame_count


def render_clips(plan: EditPlan, output: Path, width: int, height: int, fps: int,
                 session: Optional[InterpolationSession] = None) -> None:
    """Encode the picture of a plan to `output`, which stays absent after a failure.

    Args:
        width: Even output width. `height` must be even too.
        session: Loads each interpolation model once and counts what happened to every retimed frame.

    Raises:
        ValueError: The timeline or a source cannot be rendered.
        RuntimeError: FFmpeg failed.
    """
    timeline_video_parts(plan, fps)
    for clip in {(clip.asset_path, clip.framing, clip.source_end): clip for clip in plan.clips}.values():
        _check_source(clip)
    command = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "yuv420p",
               "-video_size", f"{width}x{height}", "-framerate", str(fps), "-i", "pipe:0", "-vf", "setsar=1",
               "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
               str(output)]
    try:
        with processes.feed(command, "FFmpeg could not encode the clips") as stream:
            _write(stream, plan, width, height, fps, session or InterpolationSession())
    except BaseException:
        output.unlink(missing_ok=True)
        raise
