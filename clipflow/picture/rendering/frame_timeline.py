"""Convert between seconds, source frames and output frames."""

import json
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional

from clipflow.core import processes
from clipflow.core.contracts.plan import EditPlan
from clipflow.core.contracts.retiming import preview_frame
from clipflow.core.files import cached_by_file


@dataclass(frozen=True)
class SourceVideoClock:
    """Origin of the selected video stream in media-clock seconds."""

    start_timestamp: Fraction

    @classmethod
    def from_source(cls, path: str) -> "SourceVideoClock":
        """Probe the first video stream origin timestamp.

        Raises:
            RuntimeError: If the probe exits unsuccessfully.
            ValueError: If the stream has no usable origin timestamp.
        """
        return cls(_origin(path))

    def seek_timestamp(self, source_start: float) -> str:
        """Convert a video-relative seek to media-clock seconds.

        Args:
            source_start: Seconds from the first video frame.

        Returns:
            Absolute media timestamp formatted to nine decimal places.
        """
        timestamp = self.start_timestamp + Fraction(str(source_start))
        return f"{float(timestamp):.9f}"


@cached_by_file
def _origin(path: str) -> Fraction:
    result = processes.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=start_pts,start_time,time_base",
         "-of", "json", path],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"Could not inspect video timestamps for {path}: {result.stderr.strip()}")
    try:
        stream = json.loads(result.stdout)["streams"][0]
        if stream.get("start_pts") is not None and stream.get("time_base"):
            return int(stream["start_pts"]) * Fraction(stream["time_base"])
        return Fraction(stream["start_time"])
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ValueError(f"No usable video start timestamp for {path}") from error


@dataclass(frozen=True)
class VideoPart:
    """A source clip or a black gap occupying an exact number of frames."""

    input_index: Optional[int]
    frame_count: int


def timeline_video_parts(edit_plan: EditPlan, fps: int) -> tuple[list[VideoPart], int]:
    """Quantize music timestamps into a contiguous preview frame sequence.

    Args:
        fps: Positive preview frame rate in frames per second.

    Returns:
        Parts in timeline order, including black gaps, and total frame count.

    Raises:
        ValueError: If clips overlap, exceed the music window, or cannot fit a frame.
    """
    if fps <= 0:
        raise ValueError("Preview fps must be positive.")
    duration = edit_plan.music_end - edit_plan.music_start
    total_frames = preview_frame(edit_plan.music_end, edit_plan.music_start, fps)
    if duration <= 0 or total_frames < 1:
        raise ValueError("Music window must contain at least one preview frame.")

    parts: list[VideoPart] = []
    cursor_frame = 0
    previous_end = edit_plan.music_start
    for input_index, clip in sorted(
        enumerate(edit_plan.clips), key=lambda indexed: indexed[1].timeline_start
    ):
        if clip.timeline_start < edit_plan.music_start - 1e-3:
            raise ValueError(
                f"A video clip starts at {clip.timeline_start:g} s, before the music window. Timeline times are song "
                f"times: the edit runs from music_start {edit_plan.music_start:g} to music_end {edit_plan.music_end:g}."
            )
        if clip.timeline_end > edit_plan.music_end + 1e-3:
            raise ValueError("A video clip ends after the selected music window.")
        if clip.timeline_start < previous_end - 1e-3:
            raise ValueError("Overlapping video clips cannot be rendered as one preview track.")

        start_frame = preview_frame(clip.timeline_start, edit_plan.music_start, fps)
        end_frame = preview_frame(clip.timeline_end, edit_plan.music_start, fps)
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


def has_effects(plan: EditPlan) -> bool:
    """Return whether preview needs the editable effect frame pipe."""
    return bool(plan.transitions) or any(
        clip.framing or (clip.effect_stack and clip.effect_stack.effects) for clip in plan.clips
    )


def preview_video_parts(
    edit_plan: EditPlan,
    scale_width: int,
    scale_height: int,
    fps: int,
    *,
    allow_effects: bool = False,
) -> tuple[list[VideoPart], int]:
    """Validate preview bounds and return the quantized timeline."""
    if not edit_plan.clips:
        raise ValueError("Cannot render preview: EditPlan contains no clips.")
    if scale_width <= 0 or scale_height <= 0:
        raise ValueError("Preview dimensions must be positive.")

    parts = timeline_video_parts(edit_plan, fps)
    if has_effects(edit_plan):
        if not allow_effects:
            raise ValueError("Use render_preview for clip effects or transitions.")
        if edit_plan.transitions and edit_plan.transition_fps != fps:
            raise ValueError("Output fps differs from transition_fps.")
        if scale_width % 2 or scale_height % 2:
            raise ValueError("Effects require even preview dimensions.")
    return parts
