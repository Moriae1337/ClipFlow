"""Fit an ordered visual sequence to measured music events and safe source spans."""

import math
import statistics
from bisect import bisect_right
from functools import lru_cache


def music_cut_points(music, start, end, extra=()):
    """Return sorted music-clock cut points: ``start``, beats and onsets strictly inside, ``end``.

    :param extra: Additional candidate times, such as preferred cuts.
    """
    times = {e.time for e in [*music.beats, *music.onsets] if music.best_start <= e.time <= music.best_end}
    return [start, *sorted({t for t in times | set(extra) if start < t < end}), end]


# Shortest on-screen hold: one beat at fast tempos (~103 BPM is 0.58 s). Shots still need
# 0.8 s of source (MIN_HOLD_SECONDS) to be described and searched; timing may trim them to this.
CUT_MIN_HOLD_SECONDS = 0.5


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


def offbeat_cut_options(music, start, end, fps=30):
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
    min_hold=0.8,
    fps=30,
    pacing_spans=(),
    fixed_start=None,
    chapter_indices=None,
    chapter_durations=None,
    required_times=None,
    avoid_spans=(),
    preferred_cuts=None,
    locked_spans=None,
):
    """Choose musical cuts without reordering shots, crossing source cuts or stretching.

    :param safe_spans: Per-position contiguous ranges in original source seconds.
    :param pacing_spans: Optional beat-stride intentions covering the music window.
    :param chapter_durations: Optional soft chapter budgets summing to the target seconds.
    :param required_times: Optional per-shot cue anchors on the original music clock.
    :param avoid_spans: Optional (start, end, penalty) music-clock spans where a cut costs extra.
    :param preferred_cuts: Optional music-clock times mapped to a cut bonus; added as candidates.
    :param locked_spans: Optional per-shot ``(start, end)`` music-clock times a shot must fill exactly,
        such as a source-synced dialogue clip; its safe span must cover the hold plus one frame.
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
            lock is not None
            and not (math.isfinite(lock[0]) and math.isfinite(lock[1]) and lock[0] < lock[1])
            for lock in locked_spans
        )
    ):
        raise ValueError("Locked spans must map every shot to None or an increasing time pair")
    lock_times = [t for lock in locked_spans or () if lock for t in lock]

    @lru_cache(maxsize=None)
    def cut_cost(time):
        return sum(p for a, b, p in avoid_spans if a < time < b) - preferred.get(time, 0.0)

    for choices in safe_spans:
        if any(
            len(s) != 2 or any(not math.isfinite(v) for v in s) or s[0] < 0 or s[1] <= s[0] for s in choices
        ):
            raise ValueError("Invalid safe source span")
        span = max(choices, key=lambda s: (s[1] - s[0], -s[0]), default=None)
        if span is None or span[1] - span[0] - 1 / fps < min_hold:
            raise ValueError("Source capacity is shorter than the required hold")
        spans.append(span)
    capacities = [b - a - 1 / fps for a, b in spans]
    if sum(capacities) + 1e-8 < duration or duration + 1e-8 < len(spans) * min_hold:
        raise ValueError("Sequence capacity cannot fit the requested duration")
    has_chapters = chapter_indices is not None or chapter_durations is not None
    if has_chapters:
        if (
            chapter_indices is None
            or chapter_durations is None
            or not 1 <= len(chapter_durations) <= 8
            or len(chapter_indices) != len(spans)
            or len(spans) > 64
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
    if not events:
        raise ValueError("No measured music events available for timing")
    if len(events) > 1000:
        raise ValueError("Timing preview needs a bounded music window")
    best = None
    for start in [fixed_start] if fixed_start is not None else sorted({music.best_start, *events}):
        end = start + duration
        if end > music.best_end + 1e-8:
            continue
        points = music_cut_points(music, start, end, [*preferred, *lock_times])
        states = {0: (0.0, [start])}
        for slot, capacity in enumerate(capacities):
            lock = locked_spans[slot] if locked_spans else None
            ideal = (
                chapter_durations[chapter_indices[slot]] / chapter_counts[chapter_indices[slot]]
                if has_chapters
                else duration / len(spans)
            )
            following: dict[int, tuple[float, list[float]]] = {}
            for right in range(1, len(points)):
                for left, (cost, path) in states.items():
                    # A locked shot keeps its exact cuts, even off-beat ones such as a phrase end.
                    if lock is not None and (
                        abs(points[left] - lock[0]) > 1e-6 or abs(points[right] - lock[1]) > 1e-6
                    ):
                        continue
                    hold = points[right] - points[left]
                    if required_times is not None and any(
                        not points[left] <= t < points[right] for t in required_times[slot]
                    ):
                        continue
                    if min_hold - 1e-8 <= hold <= capacity + 1e-8:
                        deviation = (
                            progress(points[left], points[right]) - 1
                            if pacing_spans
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
        raise ValueError("No music-event assignment fits every source capacity; revise sequence or duration")
    boundaries = best[1]
    placements = [
        dict(source_start=span[0], source_end=span[0] + b - a, timeline_start=a, timeline_end=b)
        for span, a, b in zip(spans, boundaries, boundaries[1:])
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
