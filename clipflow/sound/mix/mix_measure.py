"""Measure a mix and explain clipping, masking and quiet voices."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np

from clipflow.core import processes
from clipflow.sound.mix.pcm import RATE

# Allow the decoder and resampler to settle after seeking.
_LEAD_SECONDS = 3
_SEEK_FROM_SECONDS = 60


def decode_window(path: Path, first: int, stop: int):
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
    if end <= first:
        raise ValueError("Window starts past the audio end.")
    # Preserve delayed streams and exclude codec padding beyond the declared end.
    lead = max(0, first // RATE - _LEAD_SECONDS)
    seek, filters, skipped = [], f"aresample={RATE}:first_pts=0", 0
    if lead >= _SEEK_FROM_SECONDS and origin == 0:
        seek, skipped = ["-ss", str(lead - 1), "-copyts"], lead * RATE
        filters = f"atrim=start={lead},asetpts=PTS-{lead}/TB,{filters}"
    filters += f",atrim=start_sample={first - skipped}:end_sample={end - skipped}"
    payload = processes.check_output(
        ["ffmpeg", "-nostdin", "-v", "error", "-xerror", *seek, "-i", str(path), "-map", "0:a:0",
         "-af", filters, "-ac", "2", "-f", "f32le", "-"], timeout=90, stderr=subprocess.PIPE,
    )
    pcm = np.frombuffer(payload, dtype="<f4").reshape(-1, 2)
    if not len(pcm) or not np.isfinite(pcm).all():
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


def true_runs(mask: np.ndarray) -> np.ndarray:
    """Return half-open index pairs for contiguous runs in a boolean mask."""
    return np.flatnonzero(np.diff(mask, prepend=False, append=False)).reshape(-1, 2)


def quiet_intervals(pcm, first, threshold):
    """Find runs where both channels are quiet in 10 ms blocks, including a partial final block."""
    if not len(pcm):
        return []
    starts = np.arange(0, len(pcm), RATE // 100)
    bounds = np.append(starts, len(pcm))
    power = np.add.reduceat(np.square(pcm, dtype=np.float64), starts, axis=0)
    mask = power.max(axis=1) / np.diff(bounds) <= 10 ** (threshold / 10)
    return ((bounds[true_runs(mask)] + first) / RATE).tolist()
