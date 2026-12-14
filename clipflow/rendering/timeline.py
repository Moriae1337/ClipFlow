"""Pure frame quantization and timeline validation for preview rendering."""

from dataclasses import dataclass
from typing import Optional

from clipflow.contracts.plan import EditPlan
from clipflow.contracts.retiming import preview_frame


@dataclass(frozen=True)
class _VideoPart:
    """A source clip or a black gap occupying an exact number of frames."""

    input_index: Optional[int]
    frame_count: int


def _timeline_video_parts(edit_plan: EditPlan, fps: int) -> tuple[list[_VideoPart], int]:
    """Quantize music timestamps into a contiguous preview frame sequence.

    :param fps: Positive preview frame rate in frames per second.
    :returns: Parts in timeline order, including black gaps, and total frame count.
    :raises ValueError: If clips overlap, exceed the music window, or cannot fit a frame.
    """
    if fps <= 0:
        raise ValueError("Preview fps must be positive.")
    duration = edit_plan.music_end - edit_plan.music_start
    total_frames = preview_frame(edit_plan.music_end, edit_plan.music_start, fps)
    if duration <= 0 or total_frames < 1:
        raise ValueError("Music window must contain at least one preview frame.")

    parts: list[_VideoPart] = []
    cursor_frame = 0
    previous_end = edit_plan.music_start
    for input_index, clip in sorted(
        enumerate(edit_plan.clips), key=lambda indexed: indexed[1].timeline_start
    ):
        if clip.timeline_start < edit_plan.music_start - 1e-3:
            raise ValueError("A video clip starts before the selected music window.")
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
            parts.append(_VideoPart(None, start_frame - cursor_frame))
        parts.append(_VideoPart(input_index, end_frame - start_frame))
        cursor_frame = end_frame
        previous_end = clip.timeline_end

    if cursor_frame < total_frames:
        parts.append(_VideoPart(None, total_frames - cursor_frame))
    return parts, total_frames


def _has_effects(plan: EditPlan) -> bool:
    """Return whether preview needs the editable effect frame pipe."""
    return bool(plan.transitions) or any(
        clip.effect_stack and clip.effect_stack.effects for clip in plan.clips
    )


def _preview_video_parts(
    edit_plan: EditPlan,
    scale_width: int,
    scale_height: int,
    fps: int,
    *,
    allow_effects: bool = False,
) -> tuple[list[_VideoPart], int]:
    """Validate preview bounds and return the quantized timeline."""
    if not edit_plan.clips:
        raise ValueError("Cannot render preview: EditPlan contains no clips.")
    if scale_width <= 0 or scale_height <= 0:
        raise ValueError("Preview dimensions must be positive.")

    parts = _timeline_video_parts(edit_plan, fps)
    if _has_effects(edit_plan):
        if not allow_effects:
            raise ValueError("Use render_preview for clip effects or transitions.")
        if edit_plan.transitions and edit_plan.transition_fps != fps:
            raise ValueError("Output fps differs from transition_fps.")
        if scale_width % 2 or scale_height % 2:
            raise ValueError("Effects require even preview dimensions.")
    return parts
