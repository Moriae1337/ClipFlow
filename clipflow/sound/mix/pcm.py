"""Decode and align stereo samples on the mix clock."""

from io import BytesIO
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


def wav_bytes(pcm: np.ndarray) -> bytes:
    """Encode frame-major samples as a 48 kHz PCM16 WAV without normalization."""
    import soundfile as sf

    with BytesIO() as buffer:
        sf.write(buffer, pcm, RATE, format="WAV", subtype="PCM_16")
        return buffer.getvalue()


def energy_anchor(pcm: np.ndarray) -> int:
    """Return the center sample of the earliest loudest 10 ms window."""
    energy = np.cumsum(np.r_[0, np.sum(pcm * pcm, axis=1)], dtype=np.float64)
    width = min(len(pcm), RATE // 100)
    return int(np.argmax(energy[width:] - energy[:-width])) + width // 2


def run_filter(audio: np.ndarray, graph: str, *, directory: str | None = None):
    """Send stereo float PCM through a single FFmpeg graph at the mix rate."""
    return processes.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "f32le", "-ar", str(RATE), "-ac", "2",
         "-i", "pipe:0", "-af", graph, "-f", "f32le", "pipe:1"],
        input=audio.astype("<f4", copy=False).tobytes(), capture_output=True, timeout=300, cwd=directory,
    )
