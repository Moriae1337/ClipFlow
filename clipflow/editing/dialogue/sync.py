"""Inspect source-frame timing for explicitly bound, normal-speed dialogue."""

from contextlib import closing
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from clipflow.core.contracts.plan import EditPlan
from clipflow.core.contracts.retiming import preview_frame
from clipflow.core.workspace import Workspace
from clipflow.picture.rendering.frame_decoder import decode_frames
from clipflow.picture.rendering.frame_timeline import SourceVideoClock
from clipflow.picture.rendering.mapped_renderer import has_unit_speed


class DialogueBinding(BaseModel):
    """Associate zero-based clip and overlay indices with a shared video-relative clock."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)
    clip: int = Field(ge=0)
    overlay: int = Field(ge=0)
    stem_origin: float = 0
    earliest: float = Field(default=0, ge=0)
    latest: Optional[float] = Field(default=None, gt=0)
    words: list[list[float]] = Field(default_factory=list)


def _bracket(path, clip, clock):
    """Return adjacent source presentation times, including an exact match once."""
    times = []
    with closing(decode_frames(path, clip.source_start, clip.source_end, clock)) as frames:
        for frame in frames:
            times.append(frame.timestamp)
            if frame.timestamp >= clip.source_start:
                return times
    raise ValueError("Trim starts beyond the last source timestamp.")


def _fit_issues(plan, binding, clip, line, nearest, start, target):
    """Name the reasons why a corrected picture and voice cannot be used."""
    delta = nearest - clip.source_start
    end = target + (line.source_end - line.source_start)
    issues = []
    if nearest < binding.earliest or (binding.latest is not None and clip.source_end + delta > binding.latest):
        issues.append("outside_source_handles")
    if target < plan.music_start - 1e-9 or end > plan.music_end + 1e-9:
        issues.append("outside_music_window")
    if min(clip.timeline_end, end) <= max(start, target):
        issues.append("no_visible_overlap")
    if any(
        not has_unit_speed(other) and min(other.timeline_end, end) > max(other.timeline_start, target) + 1e-9
        for other in plan.clips
    ):
        issues.append("retimed_overlap")
    if any(a < edge < z for a, z in binding.words for edge in (line.source_start, line.source_end)):
        issues.append("cut_word")
    return issues


def _overlaps_another(lines, index):
    """Tell whether one voice plays together with any other."""
    def span(line):
        return line.timeline_start, line.timeline_start + line.source_end - line.source_start

    start, end = span(lines[index])
    return any(
        min(end, other_end) > max(start, other_start) + 1e-9
        for i, (other_start, other_end) in enumerate(map(span, lines)) if i != index
    )


def align_dialogue(
    workspace: Workspace, plan: EditPlan, bindings: list[DialogueBinding], fps: int, apply: bool = False
) -> dict:
    """Inspect or return a corrected copy using explicit source and stem clocks.

    Args:
        apply: Return corrections only when every requested binding is safe.

    Returns:
        Signed timing errors in milliseconds and the replayable plan.
    """
    if not bindings or fps <= 0 or (getattr(plan, "transition_fps", None) and plan.transition_fps != fps):
        raise ValueError("Provide bindings and a positive matching frame rate.")
    corrected = plan.model_copy(deep=True)
    rows = []
    clocks = {}
    used = set()
    for b in bindings:
        if b.overlay in used or b.clip >= len(plan.clips) or b.overlay >= len(plan.dialogue_overlays):
            raise ValueError("Expected valid indices and one anchor per overlay.")
        used.add(b.overlay)
        clip, line = plan.clips[b.clip], plan.dialogue_overlays[b.overlay]
        if clip.time_map is not None or clip.speed != 1:
            raise ValueError("Source sync requires ordinary 1x clips.")
        if any(len(word) != 2 or word[0] < 0 or word[1] <= word[0] for word in b.words):
            raise ValueError("Word intervals must increase on the stem clock.")
        path = str(workspace.video(clip.asset_path))
        if path not in clocks:
            clocks[path] = SourceVideoClock.from_source(path)
        times = _bracket(path, clip, clocks[path])
        requested = clip.source_start
        nearest = min(times, key=lambda t: abs(t - requested))
        delta = nearest - requested
        first = preview_frame(clip.timeline_start, plan.music_start, fps)
        start = plan.music_start + first / fps
        voice = b.stem_origin + line.source_start
        target = start + voice - nearest
        corrected.clips[b.clip].source_start = nearest
        corrected.clips[b.clip].source_end = clip.source_end + delta
        corrected.dialogue_overlays[b.overlay].timeline_start = max(0, target)
        rows.append(
            dict(
                clip=b.clip,
                overlay=b.overlay,
                first_frame=first,
                requested=requested,
                first_at_or_after=times[-1],
                nearest=nearest,
                trim_delta_ms=round(delta * 1000, 4),
                voice_shift_ms=round((target - line.timeline_start) * 1000, 4),
                issues=_fit_issues(plan, b, clip, line, nearest, start, target),
            )
        )
    for row in rows:
        if _overlaps_another(corrected.dialogue_overlays, row["overlay"]):
            row["issues"].append("voice_overlap")
    ok = not any(row["issues"] for row in rows)
    result = corrected if apply and ok else plan
    return dict(ok=ok, applied=apply and ok, bindings=rows, plan=result.model_dump(mode="json"))
