"""Join chapter edit plans on one music clock into a single song-length plan."""

from pathlib import Path
from typing import List, Sequence

from clipflow.contracts.plan import EditPlan

# Same tolerance as TimelineClip source/timeline duration checks.
JOIN_TOLERANCE_SECONDS = 1e-3


def voice_join_problems(plans: Sequence[EditPlan]) -> List[str]:
    """Name voice lines that run past their chapter or over another line; empty when clean."""
    problems, ordered = [], sorted(plans, key=lambda p: p.music_start)
    for i, plan in enumerate(ordered):
        for d in plan.dialogue_overlays:
            end = d.timeline_start + d.source_end - d.source_start
            if end > plan.music_end + JOIN_TOLERANCE_SECONDS:
                problems.append(f"Chapter {i}: a line ends at {end:.2f} s, past the chapter end {plan.music_end:g} s")
    lines = sorted((d.timeline_start, d.timeline_start + d.source_end - d.source_start)
                   for p in ordered for d in p.dialogue_overlays)
    for (s1, e1), (s2, _) in zip(lines, lines[1:]):
        if s2 < e1 - JOIN_TOLERANCE_SECONDS:
            problems.append(f"Lines at {s1:.2f} s and {s2:.2f} s overlap")
    return problems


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
    rates = {plan.transition_fps for plan in ordered if plan.transition_fps is not None}
    if len(rates) > 1:
        raise ValueError("Joined chapters must use the same transition_fps.")
    transitions = []
    offset = 0
    for chapter in ordered:
        transitions.extend(
            step.model_copy(update={"after_clip": step.after_clip + offset}) for step in chapter.transitions
        )
        offset += len(chapter.clips)
    return EditPlan(
        music_path=ordered[0].music_path,
        music_start=ordered[0].music_start,
        music_end=ordered[-1].music_end,
        clips=[c for p in ordered for c in p.clips],
        dialogue_overlays=[d for p in ordered for d in p.dialogue_overlays],
        transition_fps=next(iter(rates), None),
        transitions=tuple(transitions),
    )
