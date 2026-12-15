"""Measure track peaks without changing the audio bus."""

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from clipflow.contracts.scalar_curve import ScalarCurve
from clipflow.rendering.sfx import RATE


class TimingWindow(BaseModel):
    """Select a half-open preview interval on one audible track."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    track: str
    start_s: float = Field(ge=0)
    end_s: float = Field(gt=0)

    @property
    def bounds(self):
        return round(self.start_s * RATE), round(self.end_s * RATE)


def timing_window(plan, request):
    """Validate preview seconds before decoding any media."""
    window = TimingWindow.model_validate(request)
    if not any(t.name == window.track and not t.muted for t in plan.tracks):
        raise ValueError("Timing requires an existing unmuted track.")
    start, end = window.bounds
    if window.end_s > plan.duration or start >= end:
        raise ValueError("Timing needs at least one sample within the timeline.")
    return window


def active_mix(mix):
    """Ignore zero curves while accounting for nonzero Bézier handles."""
    if isinstance(mix, ScalarCurve):
        return any(p.value for k in mix.keys for p in (k, k.incoming, k.outgoing) if p is not None)
    return mix > 0


def window_peak(bus, timing):
    """Count tied stereo frames once per frame and report the first maximum."""
    start, end = timing.bounds
    levels = np.abs(bus[start:end]).max(axis=1)
    i = int(levels.argmax())
    peak = float(levels[i])
    return dict(sample=start + i if peak else None, amplitude=peak,
                ties=int(np.count_nonzero(levels == peak)) if peak else 0)


def compare_peaks(before, after, track, reports, timing):
    """Compare bus maxima without attributing a peak to an individual event."""
    start, end = timing.bounds
    indices = [row["event"] for row in reports if row["track"] == track.name
               and row["first_sample"] < end and row["end_exclusive"] > start]
    reasons = []
    if not indices:
        reasons.append("no_event_in_window")
    if len(indices) > 1:
        reasons.append("multiple_events")
    if any(0 < track.events[i].blend < 1 for i in indices):
        reasons.append("blended_stem")
    for stage, peak in (("before", before), ("after", after)):
        if peak["sample"] is None:
            reasons.append(stage + "_silent")
        elif peak["ties"] > 1:
            reasons.append(stage + "_tied_peaks")
    delta = None if reasons else after["sample"] - before["sample"]
    return dict(track=track.name, first_sample=start, end_exclusive=end,
                timeline_anchor_stage="before_track_effects", before=before, after=after,
                delta_samples=delta, delta_ms=None if delta is None else delta * 1000 / RATE,
                uncertainty=reasons)
