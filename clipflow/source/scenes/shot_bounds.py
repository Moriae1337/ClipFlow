"""Shot settings, persistent-cut evidence and safe spans on the source clock."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np

from clipflow.core.contracts.media import CandidateSegment

SOURCE_ANALYSIS_VERSION = "source-v1-content-verified-farneback-160x120-step4"


# Scene-card image defaults shared by decoding and cache identity.
SCENE_CARD_WIDTH = 768
SCENE_CARD_HEIGHT = 256
SCENE_CARD_JPEG_QUALITY = 82


# Frame tolerances and candidate anchors
FRAME_TICK_TOLERANCE = 1e-6
SCENE_ANCHOR_MARGIN_SECONDS = 0.12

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


def scene_peak_time(candidate: CandidateSegment) -> float:
    """Return a valid source-clock peak time, falling back to candidate midpoint.

    Args:
        candidate: Candidate segment with optional peak motion time.

    Returns:
        Video-relative time in seconds.
    """
    peak = candidate.peak_motion_time
    if peak is None or not candidate.source_start <= peak <= candidate.source_end:
        peak = (candidate.source_start + candidate.source_end) / 2.0
    return peak


def scene_anchor_times(candidate: CandidateSegment) -> tuple[float, float, float]:
    """Return start, peak, and end source timestamps for scene cards.

    Args:
        candidate: Candidate segment with source bounds.

    Returns:
        (start, peak, end) timestamps in video-relative seconds.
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
