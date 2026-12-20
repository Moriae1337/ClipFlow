"""Render a reviewed Python sound generator and describe its time-frequency shape."""

from io import BytesIO

import numpy as np
import soundfile as sf

from clipflow.contracts.custom_sfx import SoundControls
from clipflow.rendering.sfx import RATE


def render_pcm(render, controls: SoundControls) -> np.ndarray:
    """Return 48 kHz PCM16 with a peak ceiling and a one-millisecond edge fade."""
    raw = np.asarray(render(sample_rate=RATE, seed=controls.seed, **controls.parameters))
    if raw.ndim not in (1, 2) or raw.ndim == 2 and raw.shape[1] not in (1, 2):
        raise ValueError("Return mono or stereo samples in frame-major order.")
    if not 480 <= len(raw) <= 480000 or raw.dtype.kind != "f" or not np.isfinite(raw).all():
        raise ValueError("Return 0.01 to 10 seconds of finite floating-point audio.")
    samples = raw.astype(np.float64, copy=True).reshape(len(raw), -1)
    samples[:48] *= np.linspace(0, 1, 48)[:, None]
    samples[-48:] *= np.linspace(1, 0, 48)[:, None]
    peak = np.abs(samples).max()
    if not np.isfinite(peak) or peak < 1e-12:
        raise ValueError("Generator returned silence or invalid samples.")
    return np.rint(samples / peak * np.floor(32768 * 10 ** (controls.peak_db / 20))).astype("<i2")


def fingerprint(pcm: np.ndarray) -> list[float]:
    """Summarize eight time slices and twelve frequency bands for advisory comparisons."""
    features = []
    for block in np.array_split(pcm, 8):
        windows = np.pad(block, ((0, -len(block) % 2048), (0, 0))).reshape(-1, 2048, pcm.shape[1])
        power = (abs(np.fft.rfft(windows, axis=1)) ** 2).sum(axis=(0, 2))
        features.extend(np.add.reduceat(power, [0, 2, 4, 7, 11, 19, 32, 54, 92, 156, 267, 456]))
    vector = np.sqrt(features)
    return (vector / np.linalg.norm(vector)).round(7).tolist()


def wav_bytes(pcm: np.ndarray) -> bytes:
    """Encode a canonical recording for exact replay and duplicate checks."""
    buffer = BytesIO()
    sf.write(buffer, pcm, RATE, format="WAV", subtype="PCM_16")
    return buffer.getvalue()
