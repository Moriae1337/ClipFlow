"""Join chapter edit plans on one music clock into a single song-length plan."""

from pathlib import Path
from typing import Sequence

from clipflow.contracts.plan import EditPlan

# Same tolerance as TimelineClip source/timeline duration checks.
JOIN_TOLERANCE_SECONDS = 1e-3


def join_edit_plans(plans: Sequence[EditPlan]) -> EditPlan:
    """Concatenate chapter plans ordered by ``music_start``; neighbours must meet without gap or overlap.

    :raises ValueError: Fewer than two plans, different music files, a clip outside its chapter window,
        or a gap or overlap between chapters.
    """
    if len(plans) < 2:
        raise ValueError("Join at least two chapter plans")
    music = {Path(p.music_path).resolve() for p in plans}
    if len(music) != 1:
        raise ValueError("Chapter plans must use the same music file")
    ordered = sorted(plans, key=lambda p: p.music_start)
    for i, plan in enumerate(ordered):
        if any(
            c.timeline_start < plan.music_start - JOIN_TOLERANCE_SECONDS
            or c.timeline_end > plan.music_end + JOIN_TOLERANCE_SECONDS
            for c in plan.clips
        ):
            raise ValueError(f"Chapter {i} has clips outside its {plan.music_start:g}-{plan.music_end:g} s window")
    for i, (a, b) in enumerate(zip(ordered, ordered[1:])):
        if abs(b.music_start - a.music_end) > JOIN_TOLERANCE_SECONDS:
            kind = "gap" if b.music_start > a.music_end else "overlap"
            raise ValueError(f"Chapters {i} and {i + 1} have a {kind}: {a.music_end:g} s then {b.music_start:g} s")
    return EditPlan(
        music_path=ordered[0].music_path,
        music_start=ordered[0].music_start,
        music_end=ordered[-1].music_end,
        clips=[c for p in ordered for c in p.clips],
        dialogue_overlays=[d for p in ordered for d in p.dialogue_overlays],
    )
