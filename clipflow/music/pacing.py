"""Resolve model-supplied beat strides against measured musical events."""

import numpy as np

from clipflow.contracts.music import BeatPoint, MusicAnalysis
from clipflow.music.models import PacingSpan


def select_cut_points(
    music: MusicAnalysis,
    spans: tuple[PacingSpan, ...],
    min_cut_duration: float,
    min_final_duration: float,
) -> tuple[BeatPoint, ...]:
    """Select actual beats by stride, retaining exact source-music window edges.

    :raises ValueError: If spans do not cover the window or duration constraints cannot fit.
    """
    start, end = music.best_start, music.best_end
    if (
        not np.isfinite(min_cut_duration)
        or not np.isfinite(min_final_duration)
        or min_cut_duration <= 0
        or min_final_duration <= 0
    ):
        raise ValueError("Cut durations must be positive and finite")
    if end - start + 1e-9 < max(min_cut_duration, min_final_duration):
        raise ValueError("Music window is shorter than the required shot duration")
    if (
        not spans
        or spans[0].start != start
        or spans[-1].end != end
        or any(
            not np.all(np.isfinite((span.start, span.end)))
            or span.end <= span.start
            or not isinstance(span.beat_stride, int)
            or span.beat_stride < 1
            for span in spans
        )
        or any(a.end != b.start for a, b in zip(spans, spans[1:]))
    ):
        raise ValueError("Pacing spans must cover the music window continuously with positive strides")
    by_time = {beat.time: beat for beat in music.beats if start <= beat.time <= end}
    beats = [by_time[time] for time in sorted(by_time) if start < time < end]
    points = [by_time.get(start, BeatPoint(time=start, strength=0))]
    beats_since_cut = 0
    for beat in beats if len(by_time) >= 2 else []:
        span = next(span for span in spans if span.start <= beat.time < span.end)
        beats_since_cut += 1
        if end - beat.time + 1e-9 < max(min_cut_duration, min_final_duration):
            break
        if beats_since_cut >= span.beat_stride and beat.time - points[-1].time + 1e-9 >= min_cut_duration:
            points.append(beat)
            beats_since_cut = 0
    points.append(by_time.get(end, BeatPoint(time=end, strength=0)))
    return tuple(points)
