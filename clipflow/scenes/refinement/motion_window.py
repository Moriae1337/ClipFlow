"""Local, duration-constrained source-window selection from optical flow."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Optional

import numpy as np

from clipflow.scenes.models import MotionProfile as MotionProfile
from clipflow.scenes.models import WindowMotionProfile


@dataclass(frozen=True)
class _PreparedSpan:
    """Precomputed motion flux and context metrics within a single continuous span."""

    start: float
    end: float
    times: np.ndarray
    activity: np.ndarray
    sharpness: np.ndarray
    envelope: np.ndarray
    step: float


def _prepare_span(profile: WindowMotionProfile, start: float, end: float) -> Optional[_PreparedSpan]:
    """Compute smoothed directional flux envelope and sampling metrics for a span."""
    mask = (profile.times >= start) & (profile.times < end)
    times = profile.times[mask]
    histograms = profile.histograms[mask]
    activity = profile.activity[mask]
    sharpness = profile.sharpness[mask]
    if len(times) < 4 or np.percentile(activity, 90) < 1.0:
        return None
    flux = np.maximum(np.diff(histograms, axis=0), 0).sum(axis=1)
    step = float(np.median(np.diff(times)))
    kernel = min(len(flux), max(1, round(0.1 / step)))
    envelope = np.convolve(flux, np.ones(kernel) / kernel, mode="same")
    return _PreparedSpan(start, end, times, activity, sharpness, envelope, step)


def _score_span_peaks(span: _PreparedSpan, duration: float, scale: float) -> list[tuple[float, float]]:
    """Score candidate window offsets centered on salient motion flux peaks."""
    proposals: list[tuple[float, float]] = []
    event_times = span.times[1:]
    quality_scale = max(float(np.percentile(span.sharpness, 75)), 1.0)
    activity_scale = max(float(np.percentile(span.activity, 90)), 1.0)
    peaks = [
        index
        for index in range(1, len(span.envelope) - 1)
        if span.envelope[index] >= 0.2 * scale
        and span.envelope[index] > span.envelope[index - 1]
        and span.envelope[index] >= span.envelope[index + 1]
        # Need context on both sides; suppress decode/shot boundary spikes.
        and span.start + 2 * span.step <= event_times[index] <= span.end - span.step
    ]
    for index in peaks:
        event = float(event_times[index])
        for fraction in (0.45, 0.55, 0.65):
            window_start = float(np.clip(event - duration * fraction, span.start, span.end - duration))
            window_end = window_start + duration
            inside = (span.times >= window_start) & (span.times < window_end)
            if not np.any(inside):
                continue
            position = (event - window_start) / duration
            if not 0.15 <= position <= 0.85:
                continue
            quality = float(np.mean(np.clip(span.sharpness[inside] / quality_scale, 0, 1)))
            motion = float(np.mean(np.clip(span.activity[inside] / activity_scale, 0, 1)))
            # Favor a salient event with visible context, rather than a fast blur.
            score = (
                span.envelope[index] / scale * (0.8 + 0.2 * quality)
                + 0.1 * motion
                + 0.05 * (1 - abs(position - 0.55))
            )
            proposals.append((float(score), window_start))
    return proposals


class TemporalWindowSelector:
    """Compare event-centered windows inside valid spans of the chosen scene.

    Directional flow changes estimate visual accents, not semantic completion.
    Relative sharpness is a soft preference, never a hard rejection of motion blur.
    """

    def select(
        self,
        profile: WindowMotionProfile,
        spans: Sequence[tuple[float, float]],
        duration: float,
        preferred_start: float,
        preserve_end: bool = False,
    ) -> Optional[tuple[float, float]]:
        """Choose a fixed-duration window within a stable source span.

        :param profile: Flow profile covering the candidate scene.
        :param spans: Safe video-relative start/end pairs in seconds.
        :param duration: Required duration in seconds.
        :param preferred_start: Preferred video-relative start in seconds.
        :param preserve_end: Use the latest viable span end instead of motion scoring.
        :returns: Video-relative bounds, or ``None`` if no span fits.
        :raises ValueError: If duration is nonpositive or nonfinite.
        """
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Source-window duration must be positive and finite.")
        viable = [(start, end) for start, end in spans if end - start >= duration]
        if not viable:
            return None
        if preserve_end:
            end = max(end for _, end in viable)
            return end - duration, end

        fallback_start = min(
            (float(np.clip(preferred_start, start, end - duration)) for start, end in viable),
            key=lambda start: abs(start - preferred_start),
        )
        fallback = fallback_start, fallback_start + duration
        if len(profile.times) < 4:
            return fallback

        # Process each stable span separately; a source cut is not a visual accent.
        prepared: list[_PreparedSpan] = []
        for start, end in viable:
            span = _prepare_span(profile, start, end)
            if span is not None:
                prepared.append(span)

        # Normalize against the whole candidate, not each span independently:
        # a tiny event in a quiet span must not tie a strong event elsewhere.
        scale = max((float(span.envelope.max()) for span in prepared), default=0.0)
        if scale < 0.5:
            return fallback

        proposals: list[tuple[float, float]] = []
        for span in prepared:
            proposals.extend(_score_span_peaks(span, duration, scale))

        if not proposals:
            return fallback
        _, chosen_start = max(proposals, key=lambda item: (item[0], -abs(item[1] - preferred_start)))
        return chosen_start, chosen_start + duration
