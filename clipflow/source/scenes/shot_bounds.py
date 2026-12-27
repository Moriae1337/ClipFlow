"""Shot settings, persistent-cut evidence and safe spans on the source clock."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from clipflow.core.contracts.media import CandidateSegment

# Each cut has three square panels. The compact overview uses one wide frame.
# Both sizes also distinguish entries in the decoded card cache.

CUT_CARD_SIZE = (768, 256)
FRAME_CARD_SIZE = (384, 216)
SCENE_CARD_JPEG_QUALITY = 82
FRAME_TICK_TOLERANCE = 1e-6

# Window context belongs to the detector. Only samples inside the window are retained.
DETECTOR_SIZE = (320, 180)
CONTEXT_FRAMES_MIN = 8
CONTEXT_SECONDS = 1
MOTION_STRIDE = 4

# Cut detection and persistent shot boundary thresholds
CUT_SIDE_FRAMES = 3
CUT_WINDOW_FRAMES = 2 * CUT_SIDE_FRAMES
PIXEL_CHANGE_SCALE = 50.0

# Refinement pass thresholds and context sizes
JUMP_THRESHOLD = 0.27
PERSISTENT_CHANGE_THRESHOLD = 0.35
STABLE_SIDE_THRESHOLD = 0.15
SOURCE_FRAME_TOLERANCE = 1e-4
EDGE_CONTEXT_SECONDS = 0.2
EDGE_THUMBNAIL_SIZE = (64, 36)
MOTION_PROXY_SIZE = (160, 120)

# Analysis and candidate segmentation defaults
MIN_CANDIDATE_DURATION: float = 0.3
DEFAULT_ADAPTIVE_THRESHOLD: float = 3.0
SHARPNESS_PROXY_SCALE_FACTOR: float = 200.0
OPTICAL_FLOW_BASE_SPEED: float = 8.0


def inclusive_frame_bounds(candidate: CandidateSegment, fps: float) -> tuple[int, int]:
    """Calculate first and last frame indices inside the trim, retaining one frame for tiny trims.

    Args:
        candidate: Candidate segment with source bounds.
        fps: Video frame rate.

    Returns:
        Zero-based (first_frame, last_frame) tuple.
    """
    first = max(0, math.ceil(candidate.source_start * fps - FRAME_TICK_TOLERANCE))
    last = max(first, math.ceil(candidate.source_end * fps - FRAME_TICK_TOLERANCE) - 1)
    return first, last


def card_times(candidate: CandidateSegment, fps: float, *, middle_only: bool) -> tuple[float, ...]:
    """Choose source times in seconds for an overview frame or a three-panel cut.

    Overviews use the earlier middle frame of the inclusive frame range. Cut reviews
    keep the time midpoint and show both edges, even on clips shorter than four frames.

    The cut decoder rounds these times to the nearest source frame.
    """
    if middle_only:
        first, last = inclusive_frame_bounds(candidate, fps)
        return (((first + last) // 2) / fps,)

    start, end = candidate.source_start, candidate.source_end
    edge = min(1 / fps, (end - start) / 4)
    return start + edge, (start + end) / 2, end - edge


def motion_frames(start: int, end: int) -> range:
    """Return the global motion grid inside a half-open source frame interval.

    Windows can start between samples. Restarting the grid at each window
    would change motion scores when the window size changes.
    """
    first = start + (-start % MOTION_STRIDE)
    return range(first, end, MOTION_STRIDE)


def is_persistent_cut(
    window: Sequence[np.ndarray],
    absdiff: Callable,
    jump_threshold: float,
    change_threshold: float,
    stable_side_threshold: float,
) -> bool:
    """Require a jump and sustained change between two internally stable sides.

    Args:
        window: Sequence of consecutive grayscale frames of length `CUT_WINDOW_FRAMES`.
        absdiff: Function computing absolute frame difference.
        jump_threshold: Minimum pixel jump between adjacent transition frames.
        change_threshold: Minimum difference between median side frames.
        stable_side_threshold: Maximum internal motion permitted on each side.

    Returns:
        True if a persistent cut is detected.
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

    Args:
        source_start: Video-relative start in seconds.
        source_end: Video-relative end in seconds.
        cuts: Chronologically ordered video-relative cut times in seconds.
        guard: Guard duration on each side in seconds.

    Returns:
        Nonempty video-relative spans in seconds.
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

    Args:
        spans: Video-relative spans in seconds.
        safe_start: Cleaned edge start bound in seconds.
        safe_end: Cleaned edge end bound in seconds.

    Returns:
        Trimmed video-relative spans.
    """
    return [(max(start, safe_start), min(end, safe_end)) for start, end in spans]
