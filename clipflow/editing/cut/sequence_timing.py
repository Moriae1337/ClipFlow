"""Fit an ordered visual sequence to measured music events and safe source spans."""

import math
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from clipflow.core.contracts.retiming import DEFAULT_PLANNING_FPS, available_playback_duration

MAX_GROUPS = 8
MAX_SHOTS_PER_GROUP = 8
MAX_SHOTS = MAX_GROUPS * MAX_SHOTS_PER_GROUP
DEFAULT_MIN_HOLD_SECONDS = 0.8
MAX_TIMING_EVENTS = 1000
LOCK_TOLERANCE_SECONDS = 1e-6


def repeat_problem(shots: list[dict], trims: Sequence[Optional[Sequence[float]]]) -> Optional[str]:
    """Require an explicit trim on every repeat and a planning frame between kept parts."""
    uses: dict[str, list] = {}
    for shot, trim in zip(shots, trims, strict=True):
        uses.setdefault(shot["shot_id"], []).append(trim)
    for sid, parts in uses.items():
        if len(parts) < 2:
            continue
        if None in parts:
            return f"shot {sid[:8]} is used {len(parts)} times; give each use its own trim"
        parts.sort()
        if any(b > c - 1 / DEFAULT_PLANNING_FPS for (_, b), (c, _) in zip(parts, parts[1:])):
            return f"shot {sid[:8]} is used twice with overlapping trims; keep different parts of it"
    return None


def music_cut_points(music, start, end, extra=()):
    """Return sorted music-clock cut points: `start`, beats and onsets strictly inside, `end`.

    Args:
        extra: Additional candidate times, such as locked cuts.
    """
    times = {e.time for e in [*music.beats, *music.onsets] if music.best_start <= e.time <= music.best_end}
    return [start, *sorted({t for t in times | set(extra) if start < t < end}), end]


class TimingInfeasible(ValueError):
    """No cut assignment fits; `diagnosis` says why in words an editor can act on."""

    def __init__(self, message: str, diagnosis: str):
        super().__init__(message)
        self.diagnosis = diagnosis


def infeasible_diagnosis(points, capacities, min_hold) -> str:
    """Walk which cut points each shot in order can reach and name where the chain breaks.

    Args:
        points: Music-clock cut points of the window, first and last included.
        capacities: Usable seconds of each shot, in edit order.
    """
    reach, end = {0}, len(points) - 1
    for k, capacity in enumerate(capacities):
        before = reach
        reach = {r for r in range(len(points)) for left in before
                 if min_hold - 1e-8 <= points[r] - points[left] <= capacity + 1e-8}
        if not reach:
            if points[end] - points[min(before)] < min_hold - 1e-8:
                return f"the music ends before clip {k}; remove {len(capacities) - k} shot(s)"
            return (f"clip {k} ({capacity:.2f} s) is shorter than the gap to the next cut on the music; "
                    "use a longer shot there")
    if end in reach:
        return "the shots fit only with chapter or lock limits; try another order"
    if max(reach) < end:
        message = (f"the shots fill {points[max(reach)] - points[0]:.1f} of {points[end] - points[0]:.1f} s on the "
                   f"music's cuts; add about {points[end] - points[max(reach)]:.1f} s of footage")
        # Live 2026-12-10: "add footage" alone grew a cut from 5 to 22 slivers of ~0.65 s; widening the
        # shortest clips adds time without adding cuts.
        short = sorted((c, k) for k, c in enumerate(capacities) if c < SHORT_CLIP_SECONDS)[:5]
        if short:
            message += ("; widen the trims of the shortest clips first (" +
                        ", ".join(f"clip {k}: {c:.2f} s" for c, k in sorted(short, key=lambda s: s[1])) +
                        "), since a new short shot fills little between the music's cuts")
        return message
    return (f"the shots need at least {points[min(reach)] - points[0]:.1f} of {points[end] - points[0]:.1f} s "
            "on the music's cuts; remove a shot")


# A clip shorter than this fills little between the music's cuts; widening it beats adding another one.
SHORT_CLIP_SECONDS = 1.0

CUT_MIN_HOLD_SECONDS = 0.5


def cut_min_hold(value=None) -> float:
    """Resolve the chapter's minimum playback seconds, allowing at least one planning frame."""
    if value is None:
        return CUT_MIN_HOLD_SECONDS
    if type(value) not in (int, float) or not math.isfinite(value) or value < 1 / DEFAULT_PLANNING_FPS:
        raise ValueError(f"min_hold must be at least one frame (1/{DEFAULT_PLANNING_FPS} s)")
    return float(value)


class _Chapters(NamedTuple):
    """Soft time budgets for consecutive groups of shots."""

    of_shot: List[int]  # Chapter index of each shot, in edit order.
    budgets: List[float]

    def ideal_holds(self) -> List[float]:
        """Share each chapter's budget evenly among its shots."""
        return [self.budgets[chapter] / self.of_shot.count(chapter) for chapter in self.of_shot]

    def closings(self) -> Dict[int, Tuple[float, float]]:
        """Map each chapter's last shot to its target seconds from the window start and its budget."""
        return {len(self.of_shot) - 1 - self.of_shot[::-1].index(i): (math.fsum(self.budgets[: i + 1]), budget)
                for i, budget in enumerate(self.budgets)}

    def report(self, boundaries) -> List[dict]:
        """Compare each chapter's requested and actual seconds."""
        rows = []
        for i, budget in enumerate(self.budgets):
            positions = [p for p, chapter in enumerate(self.of_shot) if chapter == i]
            start, end = boundaries[positions[0]], boundaries[positions[-1] + 1]
            rows.append(dict(chapter_index=i, part_indices=positions, start=start, end=end, requested_duration=budget,
                             actual_duration=end - start, deviation=end - start - budget))
        return rows


def _positive(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _valid_lock(lock) -> bool:
    if lock is None:
        return True
    if not isinstance(lock, (tuple, list)) or len(lock) != 2 or all(t is None for t in lock):
        return False
    if any(t is not None and (type(t) not in (int, float) or not math.isfinite(t)) for t in lock):
        return False
    return None in lock or lock[0] < lock[1]


def _check_shot_options(count, locked_spans, holds, speeds):
    """Require one valid lock, hold and speed per shot wherever they are given."""
    if locked_spans is not None and (len(locked_spans) != count or not all(map(_valid_lock, locked_spans))):
        raise ValueError("Locked spans must have one entry per shot and at least one finite endpoint per lock")
    if holds is not None and (len(holds) != count or not all(map(_positive, holds))):
        raise ValueError("Desired holds must give one positive time per shot")
    if speeds is not None and (len(speeds) != count or not all(map(_positive, speeds))):
        raise ValueError("Playback speeds must give one finite positive multiplier per shot")


def _longest_spans(safe_spans, speeds, min_hold, fps):
    """Pick each shot's longest safe source span and measure how long it can play."""
    spans, capacities = [], []
    for choices, speed in zip(safe_spans, speeds):
        if any(len(s) != 2 or any(not math.isfinite(v) for v in s) or s[0] < 0 or s[1] <= s[0] for s in choices):
            raise ValueError("Invalid safe source span")
        span = max(choices, key=lambda s: (s[1] - s[0], -s[0]), default=None)
        capacity = available_playback_duration(*span, speed=speed, fps=fps) if span is not None else 0.0
        if span is None or capacity < min_hold:
            raise ValueError("Source capacity is shorter than the required hold")
        spans.append(span)
        capacities.append(capacity)
    return spans, capacities


def _read_chapters(indices, budgets, shots, duration) -> Optional[_Chapters]:
    """Validate chapter budgets, or return `None` when the sequence has no chapters."""
    if indices is None and budgets is None:
        return None
    if (
        indices is None
        or budgets is None
        or not 1 <= len(budgets) <= MAX_GROUPS
        or len(indices) != shots
        or shots > MAX_SHOTS
        or any(type(i) is not int for i in indices)
        or list(indices) != sorted(indices)
        or set(indices) != set(range(len(budgets)))
        or not all(map(_positive, budgets))
        or abs(math.fsum(budgets) - duration) > 1e-6
    ):
        raise ValueError("Chapter mappings must cover every ordered shot and budgets must sum to duration")
    return _Chapters(list(indices), list(budgets))


def _accents(music) -> Dict[float, float]:
    """Map every beat and onset time to its strongest accent."""
    accents: Dict[float, float] = {}
    for event in [*music.beats, *music.onsets]:
        if music.best_start <= event.time <= music.best_end:
            accents[event.time] = max(accents.get(event.time, 0), event.accent_score)
    return accents


def _every_cut_locked(locked_spans) -> bool:
    """Tell whether locks fix every internal cut, which leaves nothing for the music to decide."""
    return any(locked_spans or ()) and all(
        (left is not None and left[1] is not None) or (right is not None and right[0] is not None)
        for left, right in zip(locked_spans, locked_spans[1:]))


def _keeps_lock(lock, left, right) -> bool:
    """Tell whether a shot from `left` to `right` keeps its locked cuts, even off-beat ones."""
    return lock is None or all(
        wanted is None or abs(at - wanted) <= LOCK_TOLERANCE_SECONDS for at, wanted in zip((left, right), lock))


def _cheapest_cuts(points, capacities, ideals, locks, closings, accents, min_hold):
    """Assign every shot a pair of cut points, shot by shot, keeping the cheapest path to each point.

    A path costs less when holds are near their ideals, chapters end on target and cuts land on accents.

    Returns:
        Cost and boundaries, or `None` when no assignment uses the whole window.
    """
    start = points[0]
    states = {0: (0.0, [start])}
    for slot, (capacity, ideal, lock) in enumerate(zip(capacities, ideals, locks)):
        following: Dict[int, Tuple[float, List[float]]] = {}
        for right in range(1, len(points)):
            for left, (cost, path) in states.items():
                hold = points[right] - points[left]
                if not min_hold - 1e-8 <= hold <= capacity + 1e-8 or not _keeps_lock(lock, points[left], points[right]):
                    continue
                value = cost + ((hold - ideal) / ideal) ** 2 - 0.25 * accents.get(points[right], 0)
                if slot in closings:
                    target, budget = closings[slot]
                    value += ((points[right] - start - target) / budget) ** 2
                candidate = (value, [*path, points[right]])
                if right not in following or candidate < following[right]:
                    following[right] = candidate
        states = following
    return states.get(len(points) - 1)


def _place(span, start, end, speed) -> dict:
    """Place a shot between two cuts, reading its source span from the beginning."""
    hold = end - start
    return dict(source_start=span[0], source_end=span[0] + end - start if speed == 1.0 else span[0] + hold * speed,
                timeline_start=start, timeline_end=end, **({"speed": speed} if speed != 1.0 else {}))


def time_ordered_sequence(
    music,
    safe_spans,
    *,
    duration,
    min_hold=DEFAULT_MIN_HOLD_SECONDS,
    fps=DEFAULT_PLANNING_FPS,
    fixed_start=None,
    chapter_indices=None,
    chapter_durations=None,
    locked_spans=None,
    holds=None,
    speeds=None,
):
    """Choose musical cuts within safe source spans at the requested speeds.

    Args:
        safe_spans: Per-position contiguous ranges in original source seconds.
        chapter_durations: Optional soft chapter budgets summing to the target seconds.
        locked_spans: Per-shot pairs of original song seconds. Use None for an unlocked shot or for one free
            endpoint. A fixed window with every internal cut specified needs no beat grid. Each shot still
            needs its full hold and one frame of source margin.
        holds: Optional per-shot desired hold in seconds, each slot's ideal instead of an even share; soft:
            floors, capacities and beats still decide.
        speeds: Resolved playback multipliers in shot order.

    Returns:
        Placements and boundaries on the original music clock.

    Raises:
        ValueError: Invalid input or no complete feasible timing assignment.
    """
    if not safe_spans or type(fps) is not int or fps <= 0 or not (_positive(duration) and _positive(min_hold)):
        raise ValueError("Timing needs finite positive duration, hold and frame rate")
    count = len(safe_spans)
    _check_shot_options(count, locked_spans, holds, speeds)
    speeds = speeds if speeds is not None else [1.0] * count
    spans, capacities = _longest_spans(safe_spans, speeds, min_hold, fps)
    if sum(capacities) + 1e-8 < duration or duration + 1e-8 < math.fsum([min_hold] * count):
        raise ValueError("Sequence capacity cannot fit the requested duration")
    chapters = _read_chapters(chapter_indices, chapter_durations, count, duration)
    if fixed_start is not None and (
        type(fixed_start) not in (int, float)
        or not math.isfinite(fixed_start)
        or fixed_start < music.best_start
        or fixed_start + duration > music.best_end + 1e-8
    ):
        raise ValueError("Fixed comparison window must stay within the music analysis")

    accents = _accents(music)
    fully_locked = fixed_start is not None and _every_cut_locked(locked_spans)
    if not accents and not fully_locked:
        raise ValueError("No measured music events available for timing")
    if len(accents) > MAX_TIMING_EVENTS and not fully_locked:
        raise ValueError("Timing preview needs a bounded music window")

    ideals = holds or (chapters.ideal_holds() if chapters else [duration / count] * count)
    locks = locked_spans or [None] * count
    closings = chapters.closings() if chapters else {}
    lock_times = [t for lock in locks if lock for t in lock if t is not None]
    best, points = None, None
    for start in [fixed_start] if fixed_start is not None else sorted({music.best_start, *accents}):
        end = start + duration
        if end > music.best_end + 1e-8:
            continue
        points = ([start, *sorted({t for t in lock_times if start < t < end}), end] if fully_locked
                  else music_cut_points(music, start, end, lock_times))
        found = _cheapest_cuts(points, capacities, ideals, locks, closings, accents, min_hold)
        if found is not None and (best is None or found < best):
            best = found
    if best is None:
        message = "No music-event assignment fits every source capacity; revise sequence or duration"
        if points is None:
            raise ValueError(message)
        raise TimingInfeasible(message, infeasible_diagnosis(points, capacities, min_hold))

    score, boundaries = best
    return dict(
        boundaries=boundaries,
        placements=[_place(*shot) for shot in zip(spans, boundaries, boundaries[1:], speeds)],
        score=score,
        capacities=capacities,
        min_hold=min_hold,
        fps=fps,
        policy="ordered-chapter-music-events-v1" if chapters else "ordered-capacity-music-events-v1",
        **({"chapters": chapters.report(boundaries)} if chapters else {}),
    )
