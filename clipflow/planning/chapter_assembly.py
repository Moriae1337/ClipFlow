"""Prepare distinct safe-capacity assignments without making editorial model judgments."""

import math
from typing import Any, Optional, cast


def allocate_chapter_durations(weights, minimums, maximums, duration):
    """Fit relative chapter budgets inside measured capacity bounds, retaining all chapters."""
    if (
        not weights
        or len(weights) != len(minimums)
        or len(weights) != len(maximums)
        or not math.isfinite(duration)
        or duration <= 0
        or any(not math.isfinite(v) or v <= 0 for v in weights)
        or any(
            not math.isfinite(a) or not math.isfinite(b) or a < 0 or b < a for a, b in zip(minimums, maximums)
        )
    ):
        raise ValueError("Chapter weights and capacity bounds must be finite and aligned")
    total = sum(weights)
    if not math.isfinite(total) or duration < sum(minimums) - 1e-8 or duration > sum(maximums) + 1e-8:
        raise ValueError("Chapter capacity cannot cover the target duration")
    values = [min(hi, max(lo, duration * (w / total))) for w, lo, hi in zip(weights, minimums, maximums)]
    difference = duration - sum(values)
    if abs(difference) > 1e-9:
        room = [hi - v if difference > 0 else v - lo for v, lo, hi in zip(values, minimums, maximums)]
        available = sum(room)
        if available <= 0:
            raise ValueError("No remaining chapter capacity for the target duration")
        values = [v + difference * r / available for v, r in zip(values, room)]
    return values


def prepare_assembly_proposals(
    options, chapter_indices, chapter_weights, *, duration, min_hold=0.8, max_nodes=20000, max_proposals=3
):
    """Enumerate a bounded set of complete distinct assignments with safe duration capacity.

    :param options: Per-need candidates with stable shot_id and contiguous capacity in seconds.
    :returns: Feasible proposals or an explicit capacity/search-limit status; no final editorial selection.
    """
    if (
        not options
        or len(options) > 64
        or len(options) != len(chapter_indices)
        or not chapter_weights
        or any(type(i) is not int or not 0 <= i < len(chapter_weights) for i in chapter_indices)
        or set(chapter_indices) != set(range(len(chapter_weights)))
        or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (duration, min_hold))
        or any(not math.isfinite(w) or w <= 0 for w in chapter_weights)
        or type(max_nodes) is not int
        or max_nodes < 1
        or type(max_proposals) is not int
        or not 1 <= max_proposals <= 8
    ):
        raise ValueError("Assembly needs aligned chapters, finite durations and positive search limits")
    prepared = []
    capacities: dict[str, float] = {}
    for group in options:
        eligible = []
        seen = set()
        for option in group:
            sid, capacity = option["shot_id"], option["capacity"]
            if (
                not isinstance(sid, str)
                or not sid
                or type(capacity) not in (int, float)
                or not math.isfinite(capacity)
                or capacity < 0
            ):
                raise ValueError("Candidate capacities must be finite and use stable shot IDs")
            if sid in capacities and abs(capacities[sid] - capacity) > 1e-8:
                raise ValueError("The same shot cannot have conflicting measured capacities")
            capacities[sid] = capacity
            if capacity >= min_hold and sid not in seen:
                eligible.append(dict(shot_id=sid, capacity=capacity))
                seen.add(sid)
        prepared.append(eligible)
    order = sorted(range(len(options)), key=lambda i: (len(prepared[i]), i))
    assigned: list[Optional[dict[str, Any]]] = [None] * len(options)
    used = set()
    proposals: list[dict[str, Any]] = []
    visited = 0
    exhausted = False

    def search(depth, capacity):
        nonlocal visited, exhausted
        if len(proposals) >= max_proposals:
            return
        if visited >= max_nodes:
            exhausted = True
            return
        visited += 1
        if depth == len(order):
            if capacity + 1e-8 < duration or len(options) * min_hold > duration + 1e-8:
                return
            # Every position has been assigned at this search depth.
            complete = cast(list[dict[str, Any]], assigned)
            maximums = [
                sum(o["capacity"] for o, c in zip(complete, chapter_indices) if c == i)
                for i in range(len(chapter_weights))
            ]
            minimums = [chapter_indices.count(i) * min_hold for i in range(len(chapter_weights))]
            budgets = allocate_chapter_durations(chapter_weights, minimums, maximums, duration)
            proposals.append(
                dict(
                    shot_ids=[o["shot_id"] for o in complete],
                    capacities=[o["capacity"] for o in complete],
                    chapter_durations=budgets,
                )
            )
            return
        upper = capacity
        for index in order[depth:]:
            possible = [o["capacity"] for o in prepared[index] if o["shot_id"] not in used]
            if not possible:
                return
            upper += max(possible)
        if upper + 1e-8 < duration:
            return
        index = order[depth]
        for option in prepared[index]:
            if option["shot_id"] in used:
                continue
            assigned[index] = option
            used.add(option["shot_id"])
            search(depth + 1, capacity + option["capacity"])
            used.remove(option["shot_id"])
            assigned[index] = None
            if exhausted or len(proposals) >= max_proposals:
                return

    if len(options) * min_hold <= duration + 1e-8:
        search(0, 0)
    return dict(
        status="feasible"
        if proposals
        else "search_budget_exhausted"
        if exhausted
        else "insufficient_capacity",
        proposals=proposals,
        visited_nodes=visited,
        search_budget_exhausted=exhausted,
        proposal_limit_reached=len(proposals) >= max_proposals,
        min_hold=min_hold,
    )
