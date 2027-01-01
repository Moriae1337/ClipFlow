"""Decode, encode and transform stereo samples: 48 kHz for editing, 44.1 kHz for the models."""

from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np

from clipflow.core import processes

RATE = 48000
AUDIO_SAMPLE_RATE = 44100  # What the speech and separation models take.

Normalization = Literal["window", "frame"]


def decode_excerpt(path: Path, offset: float, seconds: float, rate: int = RATE) -> np.ndarray:
    """Decode part of the first audio track as float32 stereo samples, shaped (frames, 2).

    Args:
        path: Sound or video file.
        offset: Start in source seconds.
        seconds: Longest excerpt to decode; the end of the file may come first.
        rate: Sample rate of the result.

    Raises:
        ValueError: There is no sound in this range, or it has invalid samples.
        subprocess.CalledProcessError: FFmpeg could not read the file.
        subprocess.TimeoutExpired: Decoding took over 90 seconds.
    """
    result = processes.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-ss", str(offset), "-i", str(path),
         "-map", "0:a:0", "-t", str(seconds), "-ar", str(rate), "-ac", "2", "-f", "f32le", "-"],
        capture_output=True, check=True, timeout=90,
    )
    pcm = np.frombuffer(result.stdout, dtype="<f4").reshape(-1, 2)
    if not len(pcm) or not np.isfinite(pcm).all():
        raise ValueError("Empty or invalid audio excerpt")
    return pcm


def wav_bytes(pcm: np.ndarray) -> bytes:
    """Encode samples shaped (frames, channels) as a 48 kHz PCM16 WAV without normalizing them."""
    import soundfile as sf

    with BytesIO() as buffer:
        sf.write(buffer, pcm, RATE, format="WAV", subtype="PCM_16")
        return buffer.getvalue()


def _window(n_fft: int, normalization: Normalization) -> tuple[np.ndarray, float]:
    """Match the periodic Hann window and the model's training normalization."""
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    if normalization == "window":
        return window, float(np.sqrt(np.sum(window * window)))
    return window, np.sqrt(float(n_fft))


def stft(
    wave: np.ndarray, n_fft: int, hop: int, *, pad_mode: Literal["constant", "reflect"], normalization: Normalization,
) -> np.ndarray:
    """Transform samples shaped (channels, samples) into a spectrum (channels, bins, frames)."""
    window, scale = _window(n_fft, normalization)
    pad = n_fft // 2
    padded = np.pad(wave, ((0, 0), (pad, pad)), mode=pad_mode)
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=1)[:, ::hop]
    spec = np.fft.rfft(frames * window, axis=-1) / scale
    return np.transpose(spec, (0, 2, 1))


def inverse_stft(
    spec: np.ndarray, n_fft: int, hop: int, length: int, *, normalization: Normalization, left_pad: int = 0,
) -> np.ndarray:
    """Rebuild samples from a spectrum of `stft`.

    Args:
        spec: Spectrum shaped (channels, bins, frames).
        n_fft: Window length in samples.
        hop: Step between windows in samples.
        length: Samples to return.
        normalization: The one used by `stft`.
        left_pad: Samples to drop at the start besides the centering of the first window.
    """
    window, scale = _window(n_fft, normalization)
    frames = np.fft.irfft(np.transpose(spec, (0, 2, 1)) * scale, n=n_fft, axis=-1).astype(np.float32)
    frames *= window
    n_frames = frames.shape[1]
    out_len = n_fft + (n_frames - 1) * hop
    out = np.zeros((frames.shape[0], out_len), dtype=np.float32)
    weights = np.zeros(out_len, dtype=np.float32)
    squared = window * window
    for t in range(n_frames):
        start = t * hop
        out[:, start : start + n_fft] += frames[:, t]
        weights[start : start + n_fft] += squared
    trim = n_fft // 2 + left_pad
    return out[:, trim : trim + length] / np.maximum(weights[trim : trim + length], 1e-11)
