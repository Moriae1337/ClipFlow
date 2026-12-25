"""Place local sound accents on a short finished video without re-encoding frames."""

from pathlib import Path
from typing import Optional

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from clipflow.core import processes

RATE = 48000


class SoundCue(BaseModel):
    """Align the loudest 10 ms of a local excerpt to video time in seconds."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    path: str
    at: float = Field(ge=0)
    offset: float = Field(default=0, ge=0)
    duration: float = Field(default=3, gt=0, le=15)
    peak_db: float = Field(default=-18, ge=-60, le=-3)
    duck_db: float = Field(default=0, ge=-18, le=0)
    pan: float = Field(default=0, ge=-1, le=1)
    reverse: bool = False


def decode_excerpt(path: Path, offset: float, seconds: float) -> np.ndarray:
    """Decode a bounded stereo excerpt as floating-point PCM."""
    result = processes.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-ss", str(offset), "-i", str(path),
         "-map", "0:a:0", "-t", str(seconds), "-ar", str(RATE), "-ac", "2", "-f", "f32le", "-"],
        capture_output=True, check=True, timeout=90,
    )
    pcm = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2)
    if not len(pcm) or not np.isfinite(pcm).all():
        raise ValueError("Empty or invalid audio excerpt")
    return pcm


def _place(cue: SoundCue, pcm: np.ndarray, size: int):
    """Apply fades and balance before locating the strongest energy window."""
    clip = (pcm[::-1] if cue.reverse else pcm).copy()
    clip *= [1 - max(0, cue.pan), 1 + min(0, cue.pan)]
    edge = min(len(clip) // 3, RATE // 16)
    if edge:
        ramp = np.linspace(0, 1, edge)[:, None]
        clip[:edge] *= ramp
        clip[-edge:] *= ramp[::-1]
    peak = float(np.max(np.abs(clip)))
    if peak < 1e-5:
        raise ValueError("Sound excerpt is silent")
    clip *= 10 ** (cue.peak_db / 20) / peak
    energy = np.cumsum(np.r_[0, np.sum(clip ** 2, axis=1)], dtype=np.float64)
    window = min(len(clip), RATE // 100)
    anchor = int(np.argmax(energy[window:] - energy[:-window])) + window // 2
    start = round(cue.at * RATE) - anchor
    left, right = max(0, start), min(size, start + len(clip))
    piece = clip[left - start:right - start]
    info = {**cue.model_dump(), "start": left / RATE, "end": right / RATE,
            "anchor_in_excerpt": anchor / RATE, "trimmed": len(piece) != len(clip)}
    return left, right, piece, info


def mix_sfx(video: Path, sounds: list[tuple[SoundCue, Path]], seconds: float, output: Optional[Path]) -> dict:
    """Measure aligned cues, optionally writing a new stereo MP4 with copied video."""
    size = round(seconds * RATE)
    if not 1 <= len(sounds) <= 16 or not 0 < seconds <= 180:
        raise ValueError("Use 1-16 cues on a video up to 180 seconds")
    if any(round(cue.at * RATE) >= size for cue, _ in sounds):
        raise ValueError("Sound accent outside video")
    placements = [_place(cue, decode_excerpt(path, cue.offset, cue.duration), size) for cue, path in sounds]
    report = {"cues": [p[3] for p in placements], "duration_seconds": seconds}
    if output is None:
        return report

    base = decode_excerpt(video, 0, seconds)[:size]
    mixed = np.zeros((size, 2), dtype="<f4")
    mixed[:len(base)] = base
    gain = np.ones(size, dtype=np.float32)
    for left, right, _, info in placements:
        if info["duck_db"]:
            length = right - left
            edge = min(RATE // 12, length // 3)
            ramp = np.interp(np.arange(length), [0, edge, length - edge, length], [0, 1, 1, 0])
            gain[left:right] = np.minimum(gain[left:right], 10 ** (ramp * info["duck_db"] / 20))
    mixed *= gain[:, None]
    for left, right, piece, _ in placements:
        mixed[left:right] += piece
    processes.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-n", "-i", str(video),
         "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", "pipe:0",
         "-map", "0:V:0", "-map", "1:a:0", "-c:v", "copy",
         "-af", "alimiter=limit=0.84:level=0:latency=1", "-c:a", "aac", "-b:a", "320k",
         "-movflags", "+faststart", str(output)],
        input=mixed.tobytes(), capture_output=True, check=True, timeout=120,
    )
    return report
