"""Source-clock anchors, persistent-cut evidence and safe spans."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from clipflow.contracts.media import CandidateSegment
from clipflow.scenes.settings import (
    CUT_SIDE_FRAMES,
    FRAME_TICK_TOLERANCE,
    PIXEL_CHANGE_SCALE,
    SCENE_ANCHOR_MARGIN_SECONDS,
)
from clipflow.scenes.settings import (
    CUT_WINDOW_FRAMES as CUT_WINDOW_FRAMES,
)


def inclusive_frame_bounds(candidate: CandidateSegment, fps: float) -> tuple[int, int]:
    """Calculate first and last frame indices inside the trim, retaining one frame for tiny trims.

    :param candidate: Candidate segment with source bounds.
    :param fps: Video frame rate.
    :returns: Zero-based (first_frame, last_frame) tuple.
    """
    first = max(0, math.ceil(candidate.source_start * fps - FRAME_TICK_TOLERANCE))
    last = max(first, math.ceil(candidate.source_end * fps - FRAME_TICK_TOLERANCE) - 1)
    return first, last


def scene_peak_time(candidate: CandidateSegment) -> float:
    """Return a valid source-clock peak time, falling back to candidate midpoint.

    :param candidate: Candidate segment with optional peak motion time.
    :returns: Video-relative time in seconds.
    """
    peak = candidate.peak_motion_time
    if peak is None or not candidate.source_start <= peak <= candidate.source_end:
        peak = (candidate.source_start + candidate.source_end) / 2.0
    return peak


def scene_anchor_times(candidate: CandidateSegment) -> tuple[float, float, float]:
    """Return start, peak, and end source timestamps for scene cards.

    :param candidate: Candidate segment with source bounds.
    :returns: (start, peak, end) timestamps in video-relative seconds.
    """
    margin = min(SCENE_ANCHOR_MARGIN_SECONDS, candidate.duration / 4.0)
    return candidate.source_start + margin, scene_peak_time(candidate), candidate.source_end - margin


def is_persistent_cut(
    window: Sequence[np.ndarray],
    absdiff: Callable,
    jump_threshold: float,
    change_threshold: float,
    stable_side_threshold: float,
) -> bool:
    """Require a jump and sustained change between two internally stable sides.

    :param window: Sequence of consecutive grayscale frames of length ``CUT_WINDOW_FRAMES``.
    :param absdiff: Function computing absolute frame difference.
    :param jump_threshold: Minimum pixel jump between adjacent transition frames.
    :param change_threshold: Minimum difference between median side frames.
    :param stable_side_threshold: Maximum internal motion permitted on each side.
    :returns: True if a persistent cut is detected.
    """
    before = window[:CUT_SIDE_FRAMES]
    after = window[CUT_SIDE_FRAMES:]
    jump = float(np.mean(absdiff(before[-1], after[0]))) / PIXEL_CHANGE_SCALE
    if jump < jump_threshold:
        return False
    pre = np.median(before, axis=0)
    post = np.median(after, axis=0)
    change = float(np.mean(np.abs(pre - post))) / PIXEL_CHANGE_SCALE
    pre_motion = float(np.mean(absdiff(before[0], before[-1]))) / PIXEL_CHANGE_SCALE
    post_motion = float(np.mean(absdiff(after[0], after[-1]))) / PIXEL_CHANGE_SCALE
    return (
        change >= change_threshold
        and pre_motion <= stable_side_threshold
        and post_motion <= stable_side_threshold
    )


def guarded_source_spans(
    source_start: float,
    source_end: float,
    cuts: Sequence[float],
    guard: float,
) -> list[tuple[float, float]]:
    """Exclude a guard interval on each side of source cuts.

    :param source_start: Video-relative start in seconds.
    :param source_end: Video-relative end in seconds.
    :param cuts: Chronologically ordered video-relative cut times in seconds.
    :param guard: Guard duration on each side in seconds.
    :returns: Nonempty video-relative spans in seconds.
    """
    spans = []
    start = source_start
    for cut in cuts:
        end = max(start, cut - guard)
        if end > start:
            spans.append((start, end))
        start = min(source_end, cut + guard)
    if source_end > start:
        spans.append((start, source_end))
    return spans


def trimmed_source_spans(
    spans: Sequence[tuple[float, float]],
    safe_start: float,
    safe_end: float,
) -> list[tuple[float, float]]:
    """Intersect spans with accepted edge cleanup before checking duration fit.

    :param spans: Video-relative spans in seconds.
    :param safe_start: Cleaned edge start bound in seconds.
    :param safe_end: Cleaned edge end bound in seconds.
    :returns: Trimmed video-relative spans.
    """
    return [(max(start, safe_start), min(end, safe_end)) for start, end in spans]


def calculate_color_similarity(hist1: np.ndarray, hist2: np.ndarray) -> float:
    """Compare HSV histograms using Bhattacharyya distance.

    :param hist1: First normalized HSV histogram.
    :param hist2: Second normalized HSV histogram.
    :returns: Similarity score between 0.0 and 1.0.
    """
    import cv2

    dist = float(
        cv2.compareHist(hist1.astype(np.float32), hist2.astype(np.float32), cv2.HISTCMP_BHATTACHARYYA)
    )
    return min(1.0, max(0.0, 1.0 - dist))
