"""Fit an ordered visual sequence to measured music events and safe source spans."""

import math
import statistics
from bisect import bisect_right
from functools import lru_cache

from clipflow.contracts.retiming import DEFAULT_PLANNING_FPS, available_playback_duration
from clipflow.contracts.sequence import MAX_SEQUENCE_CHAPTERS, MAX_SEQUENCE_PARTS
from clipflow.planning.defaults import DEFAULT_MIN_HOLD_SECONDS


MAX_TIMING_EVENTS = 1000
LOCK_TOLERANCE_SECONDS = 1e-6


def music_cut_points(music, start, end, extra=()):
    """Return sorted music-clock cut points: ``start``, beats and onsets strictly inside, ``end``.

    :param extra: Additional candidate times, such as preferred cuts.
    """
    times = {e.time for e in [*music.beats, *music.onsets] if music.best_start <= e.time <= music.best_end}
    return [start, *sorted({t for t in times | set(extra) if start < t < end}), end]


class TimingInfeasible(ValueError):
    """No cut assignment fits; ``diagnosis`` says why in words an editor can act on."""

    def __init__(self, message: str, diagnosis: str):
        super().__init__(message)
        self.diagnosis = diagnosis


def infeasible_diagnosis(points, capacities, min_hold) -> str:
    """Walk which cut points each shot in order can reach and name where the chain breaks.

    :param points: Music-clock cut points of the window, first and last included.
    :param capacities: Usable seconds of each shot, in edit order.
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


def beat_grid(music, start, duration, min_hold=CUT_MIN_HOLD_SECONDS):
    """Return the window's beat length and need counts whose cuts can all land on beats, or None.

    Strides shorter than ``min_hold`` are left out, since timing cannot hold a shot that briefly.
    """
    beats = sorted(b.time for b in music.beats if start <= b.time <= start + duration)
    if len(beats) < 3:
        return None
    beat = statistics.median(b - a for a, b in zip(beats, beats[1:]))
    return dict(
        beat_seconds=round(beat, 2),
        needs_for_cuts_on_beats=[
            dict(every_beats=k, needs=max(1, round(duration / (k * beat)))) for k in (1, 2, 3, 4) if k * beat >= min_hold
        ],
        note="Each need is one shot; a need count near one of these lets every cut land on a beat.",
    )


# Cost of one cut between measured music events: above typical hold deviations, so events win.
OFFBEAT_CUT_PENALTY = 1.0


def offbeat_cut_options(music, start, end, fps=DEFAULT_PLANNING_FPS):
    """Allow cuts on every frame of ``[start, end]``, each between two events paying a penalty.

    :returns: ``preferred_cuts`` and ``avoid_spans`` keyword arguments for ``time_ordered_sequence``.
    """
    events = music_cut_points(music, start, end)
    return dict(
        preferred_cuts={round(start + k / fps, 6): 0.0 for k in range(1, round((end - start) * fps))},
        avoid_spans=[(a, b, OFFBEAT_CUT_PENALTY) for a, b in zip(events, events[1:])],
    )


def time_ordered_sequence(
    music,
    safe_spans,
    *,
    duration,
    min_hold=DEFAULT_MIN_HOLD_SECONDS,
    fps=DEFAULT_PLANNING_FPS,
    pacing_spans=(),
    fixed_start=None,
    chapter_indices=None,
    chapter_durations=None,
    required_times=None,
    avoid_spans=(),
    preferred_cuts=None,
    locked_spans=None,
    final_hold=None,
    holds=None,
    speeds=None,
):
    """Choose musical cuts within safe source spans at the requested speeds.

    :param safe_spans: Per-position contiguous ranges in original source seconds.
    :param pacing_spans: Optional beat-stride intentions covering the music window.
    :param chapter_durations: Optional soft chapter budgets summing to the target seconds.
    :param required_times: Optional per-shot cue anchors on the original music clock.
    :param avoid_spans: Optional (start, end, penalty) music-clock spans where a cut costs extra.
    :param preferred_cuts: Optional music-clock times mapped to a cut bonus; added as candidates.
    :param locked_spans: Per-shot pairs of original song seconds. Use None for an unlocked shot
        or for one free endpoint. A fixed window with every internal cut specified needs no beat grid.
        Each shot still needs its full hold and one frame of source margin.
    :param final_hold: Optional shortest hold of the last shot in seconds, e.g. an ending that needs time to
        land; ignored when the last shot cannot hold that long.
    :param holds: Optional per-shot desired hold in seconds, each slot's ideal instead of an even share;
        soft: floors, capacities and beats still decide.
    :param speeds: Resolved playback multipliers in shot order.
    :returns: Placements and boundaries on the original music clock.
    :raises ValueError: Invalid input or no complete feasible timing assignment.
    """
    if (
        not safe_spans
        or type(fps) is not int
        or fps <= 0
        or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in (duration, min_hold))
    ):
        raise ValueError("Timing needs finite positive duration, hold and frame rate")
    spans = []
    if required_times is not None and (
        len(required_times) != len(safe_spans)
        or any(
            not math.isfinite(t) or not music.best_start <= t < music.best_end
            for group in required_times
            for t in group
        )
    ):
        raise ValueError("Required music times must align with every ordered shot")
    preferred = dict(preferred_cuts or {})
    if any(
        len(span) != 3 or not all(math.isfinite(v) for v in span) or span[1] <= span[0] or span[2] < 0
        for span in avoid_spans
    ) or any(not math.isfinite(t) or not math.isfinite(b) or b < 0 for t, b in preferred.items()):
        raise ValueError("Cut preferences need finite times and nonnegative costs")
    if locked_spans is not None and (
        len(locked_spans) != len(safe_spans)
        or any(
            lock is not None and (
                not isinstance(lock, (tuple, list)) or len(lock) != 2
                or all(t is None for t in lock)
                or any(t is not None and (type(t) not in (int, float) or not math.isfinite(t)) for t in lock)
                or (None not in lock and lock[0] >= lock[1])
            )
            for lock in locked_spans
        )
    ):
        raise ValueError("Locked spans must have one entry per shot and at least one finite endpoint per lock")
    lock_times = [t for lock in locked_spans or () if lock for t in lock if t is not None]
    if holds is not None and (len(holds) != len(safe_spans) or any(
            type(h) not in (int, float) or not math.isfinite(h) or h <= 0 for h in holds)):
        raise ValueError("Desired holds must give one positive time per shot")
    if speeds is None:
        speeds = [1.0] * len(safe_spans)
    elif len(speeds) != len(safe_spans) or any(
        type(speed) not in (int, float)
        or not math.isfinite(speed)
        or speed <= 0
        for speed in speeds
    ):
        raise ValueError(
            "Playback speeds must give one finite positive multiplier per shot"
        )

    @lru_cache(maxsize=None)
    def cut_cost(time):
        return sum(p for a, b, p in avoid_spans if a < time < b) - preferred.get(time, 0.0)

    capacities = []
    for choices, speed in zip(safe_spans, speeds):
        if any(
            len(s) != 2 or any(not math.isfinite(v) for v in s) or s[0] < 0 or s[1] <= s[0] for s in choices
        ):
            raise ValueError("Invalid safe source span")
        span = max(choices, key=lambda s: (s[1] - s[0], -s[0]), default=None)
        capacity = (
            available_playback_duration(*span, speed=speed, fps=fps)
            if span is not None else 0.0
        )

        if span is None or capacity < min_hold:
            raise ValueError("Source capacity is shorter than the required hold")
        spans.append(span)
        capacities.append(capacity)
    floors = [min_hold] * len(spans)
    if final_hold is not None:
        if type(final_hold) not in (int, float) or not math.isfinite(final_hold) or final_hold <= 0:
            raise ValueError("Final hold must be finite and positive")
        # An exact capacity floor rarely meets a beat. Ignore an infeasible closing hold.
        if capacities[-1] + 1e-8 >= final_hold:
            floors[-1] = max(min_hold, final_hold)
    if sum(capacities) + 1e-8 < duration or duration + 1e-8 < math.fsum(floors):
        raise ValueError("Sequence capacity cannot fit the requested duration")
    has_chapters = chapter_indices is not None or chapter_durations is not None
    if has_chapters:
        if (
            chapter_indices is None
            or chapter_durations is None
            or not 1 <= len(chapter_durations) <= MAX_SEQUENCE_CHAPTERS
            or len(chapter_indices) != len(spans)
            or len(spans) > MAX_SEQUENCE_PARTS
            or any(type(i) is not int for i in chapter_indices)
            or list(chapter_indices) != sorted(chapter_indices)
            or set(chapter_indices) != set(range(len(chapter_durations)))
            or any(type(d) not in (int, float) or not math.isfinite(d) or d <= 0 for d in chapter_durations)
            or abs(math.fsum(chapter_durations) - duration) > 1e-6
        ):
            raise ValueError(
                "Chapter mappings must cover every ordered shot and budgets must sum to duration"
            )
        chapter_counts = [chapter_indices.count(i) for i in range(len(chapter_durations))]
        chapter_targets = [math.fsum(chapter_durations[: i + 1]) for i in range(len(chapter_durations))]
    if fixed_start is not None and (
        type(fixed_start) not in (int, float)
        or not math.isfinite(fixed_start)
        or fixed_start < music.best_start
        or fixed_start + duration > music.best_end + 1e-8
    ):
        raise ValueError("Fixed comparison window must stay within the music analysis")
    beats = sorted({b.time for b in music.beats})
    if pacing_spans:
        if (
            abs(pacing_spans[0].start - music.best_start) > 1e-8
            or abs(pacing_spans[-1].end - music.best_end) > 1e-8
            or any(
                not math.isfinite(s.start)
                or not math.isfinite(s.end)
                or s.end <= s.start
                or type(s.beat_stride) is not int
                or s.beat_stride < 1
                for s in pacing_spans
            )
            or any(abs(a.end - b.start) > 1e-8 for a, b in zip(pacing_spans, pacing_spans[1:]))
        ):
            raise ValueError("Pacing spans must cover the music window continuously")
        if len(beats) < 2:
            raise ValueError("Adaptive timing needs at least two distinct measured music beats")

    def phase(time):
        index = max(0, min(len(beats) - 2, bisect_right(beats, time) - 1))
        return index + (time - beats[index]) / (beats[index + 1] - beats[index])

    @lru_cache(maxsize=None)
    def progress(start, end):
        return sum(
            (phase(min(end, s.end)) - phase(max(start, s.start))) / s.beat_stride
            for s in pacing_spans
            if s.start < end and s.end > start
        )

    events: dict[float, float] = {}
    for event in [*music.beats, *music.onsets]:
        if music.best_start <= event.time <= music.best_end:
            events[event.time] = max(events.get(event.time, 0), event.accent_score)
    # Fixed internal boundaries leave no choice for the event grid to resolve.
    fully_locked = fixed_start is not None and bool(lock_times) and all(
        (left is not None and left[1] is not None) or (right is not None and right[0] is not None)
        for left, right in zip(locked_spans, locked_spans[1:])
    )
    if not events and not fully_locked:
        raise ValueError("No measured music events available for timing")
    if len(events) > MAX_TIMING_EVENTS and not fully_locked:
        raise ValueError("Timing preview needs a bounded music window")
    best, last_points = None, None
    for start in [fixed_start] if fixed_start is not None else sorted({music.best_start, *events}):
        end = start + duration
        if end > music.best_end + 1e-8:
            continue
        if fully_locked:
            points = [start, *sorted({t for t in lock_times if start < t < end}), end]
        else:
            points = music_cut_points(music, start, end, [*preferred, *lock_times])
        last_points = points
        states = {0: (0.0, [start])}
        for slot, capacity in enumerate(capacities):
            lock = locked_spans[slot] if locked_spans else None
            ideal = (
                holds[slot]
                if holds is not None
                else chapter_durations[chapter_indices[slot]] / chapter_counts[chapter_indices[slot]]
                if has_chapters
                else duration / len(spans)
            )
            following: dict[int, tuple[float, list[float]]] = {}
            for right in range(1, len(points)):
                for left, (cost, path) in states.items():
                    # A locked shot keeps its exact cuts, even off-beat ones such as a phrase end.
                    if lock is not None and (
                        (lock[0] is not None and abs(points[left] - lock[0]) > LOCK_TOLERANCE_SECONDS)
                        or (lock[1] is not None and abs(points[right] - lock[1]) > LOCK_TOLERANCE_SECONDS)
                    ):
                        continue
                    hold = points[right] - points[left]
                    if required_times is not None and any(
                        not points[left] <= t < points[right] for t in required_times[slot]
                    ):
                        continue
                    if floors[slot] - 1e-8 <= hold <= capacity + 1e-8:
                        deviation = (
                            progress(points[left], points[right]) - 1
                            if pacing_spans and holds is None
                            else (hold - ideal) / ideal
                        )
                        value = (
                            cost
                            + deviation**2
                            - 0.25 * events.get(points[right], 0)
                            + cut_cost(points[right])
                        )
                        if has_chapters and (
                            slot == len(spans) - 1 or chapter_indices[slot + 1] != chapter_indices[slot]
                        ):
                            chapter = chapter_indices[slot]
                            value += (
                                (points[right] - start - chapter_targets[chapter])
                                / chapter_durations[chapter]
                            ) ** 2
                        candidate = (value, [*path, points[right]])
                        if right not in following or candidate < following[right]:
                            following[right] = candidate
            states = following
        result = states.get(len(points) - 1)
        if result is not None and (best is None or result < best):
            best = result
    if best is None:
        message = "No music-event assignment fits every source capacity; revise sequence or duration"
        if last_points is None:
            raise ValueError(message)
        raise TimingInfeasible(message, infeasible_diagnosis(last_points, capacities, min_hold))
    boundaries = best[1]
    placements = [
        dict(
            source_start=span[0],
            source_end=(
                span[0] + b - a
                if speed == 1.0
                else span[0] + (b - a) * speed
            ),
            timeline_start=a,
            timeline_end=b,
            **({"speed": speed} if speed != 1.0 else {}),
        )
        for span, a, b, speed in zip(
            spans, boundaries, boundaries[1:], speeds
        )
    ]
    chapter_report = []
    if has_chapters:
        for i, budget in enumerate(chapter_durations):
            positions = [p for p, c in enumerate(chapter_indices) if c == i]
            start, end = boundaries[positions[0]], boundaries[positions[-1] + 1]
            chapter_report.append(
                dict(
                    chapter_index=i,
                    part_indices=positions,
                    start=start,
                    end=end,
                    requested_duration=budget,
                    actual_duration=end - start,
                    deviation=end - start - budget,
                )
            )
    return dict(
        boundaries=boundaries,
        placements=placements,
        score=best[0],
        capacities=capacities,
        min_hold=min_hold,
        fps=fps,
        policy=("ordered-chapter-adaptive-v1" if pacing_spans else "ordered-chapter-music-events-v1")
        if has_chapters
        else "ordered-capacity-adaptive-v1"
        if pacing_spans
        else "ordered-capacity-music-events-v1",
        **({"chapters": chapter_report} if has_chapters else {}),
        **(
            {
                "pacing_deviations": [
                    dict(desired_cut_units=progress(a, b), deviation=progress(a, b) - 1)
                    for a, b in zip(boundaries, boundaries[1:])
                ]
            }
            if pacing_spans
            else {}
        ),
    )


def place_where_visible(timing: dict, spans: list, visible: list) -> dict:
    """Slide each part's trim inside its safe spans to where verification saw the subject.

    Timeline times and holds stay; only source times move. Sync slots and parts cut into
    several slots stay as they are.
    :param spans: Safe source spans per part index.
    :param visible: ``start``/``middle``/``end``/``throughout`` per part index.
    """
    placements = [dict(p) for p in timing["placements"]]
    # Music-only timing has no voice slots: every clip is its own part.
    slots = timing.get("slots") or [dict(kind="part", part_index=i) for i in range(len(placements))]
    parts = [s.get("part_index") for s in slots if s["kind"] == "part"]
    margin = 1 / timing["fps"]
    for p, slot in zip(placements, slots):
        if slot["kind"] != "part" or parts.count(slot["part_index"]) > 1:
            continue
        where, shot = visible[slot["part_index"]], spans[slot["part_index"]]
        hold = p["source_end"] - p["source_start"]
        room = [(a, b - margin) for a, b in shot if b - margin - a >= hold - 1e-6]
        if where in ("start", "throughout") or not room:
            continue
        if where == "end":
            start = room[-1][1] - hold
        else:
            mid = (shot[0][0] + shot[-1][1]) / 2
            a, b = min(room, key=lambda r: max(r[0] - mid, mid - r[1], 0))
            start = min(max(mid - hold / 2, a), b - hold)
        p["source_start"], p["source_end"] = start, start + hold
    return dict(timing, placements=placements)
