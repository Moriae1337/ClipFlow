"""Centered short-time Fourier transforms for exported audio models."""

from typing import Literal

import numpy as np

Normalization = Literal["window", "frame"]


def _window(n_fft: int, normalization: Normalization) -> tuple[np.ndarray, float]:
    """Match the periodic Hann window and the model's training normalization."""
    window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
    if normalization == "window":
        return window, float(np.sqrt(np.sum(window * window)))
    return window, np.sqrt(float(n_fft))


def transform(
    wave: np.ndarray, n_fft: int, hop: int, *, pad_mode: Literal["constant", "reflect"], normalization: Normalization,
) -> np.ndarray:
    """Transform channel-first samples into channels, frequency bins and frames."""
    window, scale = _window(n_fft, normalization)
    pad = n_fft // 2
    padded = np.pad(wave, ((0, 0), (pad, pad)), mode=pad_mode)
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=1)[:, ::hop]
    spec = np.fft.rfft(frames * window, axis=-1) / scale
    return np.transpose(spec, (0, 2, 1))


def inverse(
    spec: np.ndarray, n_fft: int, hop: int, length: int, *, normalization: Normalization, left_pad: int = 0,
) -> np.ndarray:
    """Rebuild channel-first samples, removing centering and any extra `left_pad` samples."""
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
