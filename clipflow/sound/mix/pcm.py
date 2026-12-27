"""Decode and align stereo samples on the mix clock."""

from pathlib import Path

import numpy as np

from clipflow.core import processes

RATE = 48000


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


def energy_anchor(pcm: np.ndarray) -> int:
    """Return the center sample of the earliest loudest 10 ms window."""
    energy = np.cumsum(np.r_[0, np.sum(pcm * pcm, axis=1)], dtype=np.float64)
    width = min(len(pcm), RATE // 100)
    return int(np.argmax(energy[width:] - energy[:-width])) + width // 2
