"""Prepare distinct safe-capacity assignments without making editorial model judgments."""

import math
from bisect import bisect_left, bisect_right
from typing import Any, Optional, cast

import numpy as np
from scipy.optimize import linear_sum_assignment  # SciPy already comes with librosa

from clipflow.contracts.sequence import MAX_SEQUENCE_PARTS
from clipflow.planning.defaults import DEFAULT_MIN_HOLD_SECONDS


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


def _eligible_options(options, chapter_indices, chapter_weights, duration, min_hold, max_nodes, max_proposals):
    """Validate assembly inputs and return per-need distinct options of at least ``min_hold`` seconds."""
    if (
        not options
        or len(options) > MAX_SEQUENCE_PARTS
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
    prepared: list[list[dict[str, Any]]] = []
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
                eligible.append(dict(shot_id=sid, capacity=capacity, score=option.get("score", 0.0)))
                seen.add(sid)
        prepared.append(eligible)
    return prepared


def _proposal(complete, chapter_indices, chapter_weights, duration, min_hold):
    maximums = [
        sum(o["capacity"] for o, c in zip(complete, chapter_indices) if c == i) for i in range(len(chapter_weights))
    ]
    minimums = [chapter_indices.count(i) * min_hold for i in range(len(chapter_weights))]
    budgets = allocate_chapter_durations(chapter_weights, minimums, maximums, duration)
    return dict(
        shot_ids=[o["shot_id"] for o in complete],
        capacities=[o["capacity"] for o in complete],
        chapter_durations=budgets,
    )


def max_distinct_capacity(eligible):
    """Return the largest summed capacity when every need gets its own shot, or None if impossible.

    Solves the assignment problem exactly instead of searching.
    """
    shots = list(dict.fromkeys(o["shot_id"] for group in eligible for o in group))
    if len(shots) < len(eligible):
        return None
    column = {sid: j for j, sid in enumerate(shots)}
    missing = -1e9  # the shot is not a candidate for this need
    matrix = np.full((len(eligible), len(shots)), missing)
    for i, group in enumerate(eligible):
        for o in group:
            matrix[i, column[o["shot_id"]]] = o["capacity"]
    rows, cols = linear_sum_assignment(matrix, maximize=True)
    values = matrix[rows, cols]
    return None if (values <= missing / 2).any() else float(values.sum())


def _short_of_footage(best_distinct, min_hold):
    # Exact: no distinct assignment can fill the duration, so a search would only exhaust its budget.
    return dict(
        status="insufficient_capacity",
        proposals=[],
        visited_nodes=0,
        search_budget_exhausted=False,
        proposal_limit_reached=False,
        min_hold=min_hold,
        max_distinct_capacity=best_distinct,
    )


def prepare_assembly_proposals(
    options, chapter_indices, chapter_weights, *, duration, min_hold=DEFAULT_MIN_HOLD_SECONDS,
    max_nodes=20000, max_proposals=3
):
    """Enumerate a bounded set of complete distinct assignments with safe duration capacity.

    :param options: Per-need candidates with stable shot_id and contiguous capacity in seconds.
    :returns: Feasible proposals or an explicit capacity/search-limit status; no final editorial selection.
    """
    prepared = _eligible_options(
        options, chapter_indices, chapter_weights, duration, min_hold, max_nodes, max_proposals
    )
    best_distinct = max_distinct_capacity(prepared)
    if best_distinct is None or best_distinct + 1e-8 < duration:
        return _short_of_footage(best_distinct, min_hold)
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
            proposals.append(_proposal(complete, chapter_indices, chapter_weights, duration, min_hold))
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
        max_distinct_capacity=best_distinct,
    )


def prepare_timed_assembly_proposals(
    options, chapter_indices, chapter_weights, *, points, duration, min_hold=DEFAULT_MIN_HOLD_SECONDS,
    max_nodes=20000, max_proposals=3
):
    """Enumerate distinct assignments whose every cut can land on a point of one fixed music window.

    Needs are visited in sequence order with the set of reachable cut points; a shot of capacity ``c``
    moves point ``p`` to every point in ``[p + min_hold, p + c]``. Longer shots are tried first.

    :param points: Sorted music-clock cut points, window start and end included.
    :returns: Proposals as ``prepare_assembly_proposals``; status ``timing_infeasible`` when none times.
    """
    prepared = _eligible_options(
        options, chapter_indices, chapter_weights, duration, min_hold, max_nodes, max_proposals
    )
    if (
        len(points) < 2
        or any(not math.isfinite(t) for t in points)
        or any(b <= a for a, b in zip(points, points[1:]))
        or abs(points[-1] - points[0] - duration) > 1e-6
    ):
        raise ValueError("Cut points must increase and span exactly the edit duration")
    best_distinct = max_distinct_capacity(prepared)
    if best_distinct is None or best_distinct + 1e-8 < duration:
        return _short_of_footage(best_distinct, min_hold)
    eligible = [sorted(group, key=lambda o: -o["capacity"]) for group in prepared]
    longest_rest = [0.0] * (len(eligible) + 1)
    for i in range(len(eligible) - 1, -1, -1):
        longest_rest[i] = longest_rest[i + 1] + max((o["capacity"] for o in eligible[i]), default=0)
    end, last = points[-1], len(points) - 1
    assigned: list[dict[str, Any]] = []
    used: set[str] = set()
    proposals: list[dict[str, Any]] = []
    visited = 0
    exhausted = False

    def advance(reach, capacity):
        # Difference array over point indexes: each reachable point opens one interval of next cuts.
        marks = [0] * (len(points) + 1)
        for i in reach:
            marks[bisect_left(points, points[i] + min_hold - 1e-8)] += 1
            marks[bisect_right(points, points[i] + capacity + 1e-8)] -= 1
        following, run = [], 0
        for i in range(len(points)):
            run += marks[i]
            if run > 0:
                following.append(i)
        return following

    def search(depth, reach):
        nonlocal visited, exhausted
        if len(proposals) >= max_proposals:
            return
        if visited >= max_nodes:
            exhausted = True
            return
        visited += 1
        if depth == len(eligible):
            if last in reach and [o["shot_id"] for o in assigned] not in [p["shot_ids"] for p in proposals]:
                proposals.append(_proposal(assigned, chapter_indices, chapter_weights, duration, min_hold))
            return
        remaining = len(eligible) - depth
        if (
            points[reach[-1]] + longest_rest[depth] < end - 1e-8
            or points[reach[0]] + remaining * min_hold > end + 1e-8
        ):
            return
        for option in eligible[depth]:
            if option["shot_id"] in used:
                continue
            following = advance(reach, option["capacity"])
            if not following:
                continue
            assigned.append(option)
            used.add(option["shot_id"])
            search(depth + 1, following)
            used.remove(option["shot_id"])
            assigned.pop()
            if exhausted or len(proposals) >= max_proposals:
                return

    # The table finds the best-scored timed path fast; the search below only adds alternatives.
    path = best_timed_path(eligible, points, min_hold)
    if path is not None and len(set(path)) == len(path):
        chosen = [next(o for o in group if o["shot_id"] == sid) for group, sid in zip(eligible, path)]
        proposals.append(_proposal(chosen, chapter_indices, chapter_weights, duration, min_hold))
    search(0, [0])
    if proposals:
        status = "feasible"
    elif exhausted:
        status = "search_budget_exhausted"
    elif longest_rest[0] + 1e-8 < duration:
        # Even the longest shot for every need cannot fill the window: footage, not music.
        status = "insufficient_capacity"
    else:
        status = "timing_infeasible"
    return dict(
        status=status,
        proposals=proposals,
        visited_nodes=visited,
        search_budget_exhausted=exhausted,
        proposal_limit_reached=len(proposals) >= max_proposals,
        min_hold=min_hold,
        max_distinct_capacity=best_distinct,
    )


def best_timed_path(options, points, min_hold):
    """Pick one shot per need so every cut lands on a point, maximizing the summed score.

    Ignores the distinct-shot rule; the caller checks repeats.

    :param options: Per-need candidates with shot_id, capacity (seconds) and score.
    :param points: Sorted music-clock cut points, window start and end included.
    :returns: Shot IDs in need order, or None when no path reaches the last point.
    """
    # Point index -> (best summed score, back pointer); paths reaching one point are interchangeable.
    best: dict[int, tuple[float, Any]] = {0: (0.0, None)}
    history = []
    for group in options:
        reached: dict[int, tuple[float, Any]] = {}
        for i, (score, _) in best.items():
            for option in group:
                lo = bisect_left(points, points[i] + min_hold - 1e-8)
                hi = bisect_right(points, points[i] + option["capacity"] + 1e-8)
                for j in range(lo, hi):
                    total = score + option["score"]
                    if j not in reached or total > reached[j][0]:
                        reached[j] = (total, (i, option["shot_id"]))
        history.append(reached)
        best = reached
    last = len(points) - 1
    if last not in best:
        return None
    path, j = [], last
    for step in reversed(history):
        i, sid = step[j][1]
        path.append(sid)
        j = i
    return path[::-1]
