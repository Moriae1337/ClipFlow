"""Measure a mix and explain clipping, masking and quiet voices."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from clipflow.core import processes
from clipflow.core.contracts.scalar_curve import ScalarCurve
from clipflow.sound.mix.accents import RATE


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


# Decoding from the file start took 1.3 s per excerpt at 17 min. The lead-in settles the decoder and the
# resampler, and a whole second is a whole sample at every source rate.
_LEAD_SECONDS = 3
_SEEK_FROM_SECONDS = 60  # short renders decode from the start in about 0.1 s


def decode_window(path: Path, first: int, stop: int, *, allow_missing=False):
    """Return stereo float samples and timing evidence on the 48 kHz file clock."""
    raw = processes.check_output(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,sample_rate,channels,start_time,duration:format=start_time,duration",
         "-of", "json", str(path)], timeout=30, stderr=subprocess.PIPE,
    )
    data = json.loads(raw)
    if not data["streams"]:
        raise ValueError("Missing audio stream.")
    stream = data["streams"][0]
    container = data["format"]
    origin = float(container.get("start_time", 0))
    offset = float(stream.get("start_time", origin)) - origin
    duration = float(stream["duration"]) if "duration" in stream else None
    if duration is None and "duration" not in container:
        raise ValueError("Unknown playback duration.")
    limit = offset + duration if duration is not None else float(container["duration"])
    end = min(stop, round(limit * RATE))
    if end <= first and not allow_missing:
        raise ValueError("Window starts past the audio end.")
    # Preserve delayed streams and exclude codec padding beyond the declared end.
    lead = max(0, first // RATE - _LEAD_SECONDS)
    seek, filters, skipped = [], f"aresample={RATE}:first_pts=0", 0
    if lead >= _SEEK_FROM_SECONDS and origin == 0:
        seek, skipped = ["-ss", str(lead - 1), "-copyts"], lead * RATE
        filters = f"atrim=start={lead},asetpts=PTS-{lead}/TB,{filters}"
    filters += f",atrim=start_sample={first - skipped}:end_sample={end - skipped}"
    payload = b"" if end <= first else processes.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", *seek, "-i", str(path), "-map", "0:a:0",
         "-af", filters, "-ac", "2", "-f", "f32le", "-"], timeout=90, stderr=subprocess.PIPE,
    )
    pcm = np.frombuffer(payload, dtype="<f4").reshape(-1, 2)
    if (not len(pcm) and end > first) or not np.isfinite(pcm).all():
        raise ValueError("Empty or invalid audio excerpt.")
    info = dict(codec=stream["codec_name"], sample_rate=int(stream["sample_rate"]),
                channels=int(stream["channels"]), stream_start_s=offset, duration_s=duration, end_s=limit,
                start_assumed="start_time" not in stream, end_from_container=duration is None,
                leading_padding_samples=max(0, min(len(pcm), round(offset * RATE) - first)),
                short_decode=len(pcm) < end - first, truncated=first + len(pcm) < stop)
    return pcm, info


def _db(value):
    return 20 * math.log10(value) if value > 0 else None


def levels(pcm, first):
    """Report sample peaks separately from the full-file true peak."""
    if not len(pcm):
        return dict(samples=0, peak_dbfs=None, rms_dbfs=None, peak_s=None, uncertainty=["missing"])
    magnitude = np.max(np.abs(pcm), axis=1)
    peak = float(magnitude.max())
    reasons = []
    if not peak:
        reasons.append("silent")
    elif np.count_nonzero(magnitude == peak) > 1:
        reasons.append("tied_peaks")
    rms = math.sqrt(float(np.mean(np.square(pcm, dtype=np.float64))))
    return dict(samples=len(pcm), peak_dbfs=_db(peak), rms_dbfs=_db(rms),
                peak_s=None if reasons else (first + int(magnitude.argmax())) / RATE, uncertainty=reasons)


def quiet_intervals(pcm, first, threshold):
    """Find runs where both channels are quiet in 10 ms blocks, including a partial final block."""
    if not len(pcm):
        return []
    starts = np.arange(0, len(pcm), RATE // 100)
    bounds = np.append(starts, len(pcm))
    power = np.add.reduceat(np.square(pcm, dtype=np.float64), starts, axis=0)
    mask = power.max(axis=1) / np.diff(bounds) <= 10 ** (threshold / 10)
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)
    return ((bounds[edges] + first) / RATE).tolist()


def compare_windows(target, reference):
    """Estimate a shared waveform lag within 250 ms. Positive means the target is later."""
    from scipy.signal import correlate

    n = min(len(target), len(reference))
    reasons = []
    if len(target) != len(reference):
        reasons.append("unequal_coverage")
    if n < RATE // 100:
        reasons.append("too_short")
    result = dict(delta_ms=None, similarity=None, uncertainty=reasons)
    if reasons:
        return result
    x, y = target.astype(float), reference.astype(float)
    x -= x.mean(axis=0)
    y -= y.mean(axis=0)
    scale = math.sqrt(float(np.sum(x*x) * np.sum(y*y)))
    if scale < 1e-12:
        reasons.append("silent_or_constant")
        return result
    radius = min(n // 2, RATE // 4)
    middle = slice(n - 1 - radius, n + radius)
    scores = sum(correlate(x[:, i], y[:, i], method="fft")[middle] for i in range(2)) / scale
    best = int(scores.argmax())
    result["similarity"] = float(np.clip(scores[best], -1, 1))
    if scores[best] < .7:
        reasons.append("weak_match")
    elif best in (0, len(scores) - 1):
        reasons.append("search_boundary")
    elif np.any((np.abs(np.arange(len(scores)) - best) > RATE // 1000) & (scores >= scores[best] * .95)):
        reasons.append("ambiguous_match")
    else:
        result["delta_ms"] = (best - radius) * 1000 / RATE
    return result
