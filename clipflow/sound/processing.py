"""Process floating-point audio shaped (frames, channels) without changing the input.

Results are float32 with the original length and channel count. Pad with silence
before applying delay or reverb to keep the tail. No automatic normalization.
"""

from math import isfinite

import numpy as np

from clipflow.sound.audio import RATE


def _audio(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return float32 samples after checking their shape and rate."""
    x = np.asarray(samples, dtype=np.float32)
    if sample_rate <= 0 or x.ndim != 2 or not x.size:
        raise ValueError("Expected nonempty (frames, channels) audio and a positive sample rate.")
    return x


def _filter(samples: np.ndarray, sample_rate: int, cutoff_hz: float, mode: str) -> np.ndarray:
    """Apply a 12 dB per octave Butterworth filter; `mode` is `high` or `low`."""
    from scipy import signal

    x = _audio(samples, sample_rate)
    sections = signal.butter(2, cutoff_hz, mode, fs=sample_rate, output="sos")
    return signal.sosfilt(sections, x, axis=0).astype(np.float32)


def highpass(samples: np.ndarray, sample_rate: int = RATE, *, cutoff_hz: float = 90) -> np.ndarray:
    """Cut low rumble below the cutoff in Hz."""
    return _filter(samples, sample_rate, cutoff_hz, "high")


def lowpass(samples: np.ndarray, sample_rate: int = RATE, *, cutoff_hz: float = 1200) -> np.ndarray:
    """Soften treble above the cutoff in Hz for a muffled sound."""
    return _filter(samples, sample_rate, cutoff_hz, "low")


def compressor(samples: np.ndarray, sample_rate: int = RATE, *, threshold_db: float = -18,
               ratio: float = 4, release_ms: float = 80) -> np.ndarray:
    """Reduce peaks above a dBFS threshold with the same gain on every channel."""
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import lfilter

    x = _audio(samples, sample_rate)
    if not (isfinite(threshold_db) and 1 <= ratio <= 100 and 0 < release_ms <= 5000):
        raise ValueError("Use a finite threshold, ratio 1-100 and release up to 5000 ms.")
    # Look ahead 3 ms for a smooth attack. Recover 20 dB per release interval.
    ahead = round(sample_rate * 0.003)
    width = 2 * ahead + 1
    peaks = maximum_filter1d(np.abs(x).max(axis=1), width, mode="constant")
    reduction = np.maximum(20 * np.log10(np.maximum(peaks, 1e-10)) - threshold_db, 0) * (1 - 1 / ratio)
    ramp = np.arange(len(x)) * (20000 / (sample_rate * release_ms))
    envelope = np.maximum.accumulate(reduction + ramp) - ramp
    smooth = np.exp(-1 / max(1, ahead / 3))
    gain = lfilter([1 - smooth], [1, -smooth], envelope, zi=[smooth * envelope[0]])[0]
    return x * np.power(10, -gain[:, None] / 20).astype(np.float32)


def delay(samples: np.ndarray, sample_rate: int = RATE, *, seconds: float = 0.22,
          repeats: int = 3, mix: float = 0.4) -> np.ndarray:
    """Add evenly spaced echoes, each half as loud as the previous one."""
    x = _audio(samples, sample_rate)
    if not (0 < seconds and isfinite(seconds) and 0 <= mix <= 1 and isinstance(repeats, int) and 1 <= repeats <= 64):
        raise ValueError("Use positive seconds, 1-64 repeats and a mix from 0 to 1.")
    step = max(1, round(seconds * sample_rate))
    result = x.copy()
    for offset in range(step, min(len(x), step * (repeats + 1)), step):
        result[offset:] += x[:-offset] * mix
        mix *= 0.5
    return result


def reverb(samples: np.ndarray, sample_rate: int = RATE, *, decay: float = 0.8,
           mix: float = 0.3, seed: int = 0) -> np.ndarray:
    """Add diffuse room reflections with a 60 dB decay time in seconds."""
    from scipy.signal import oaconvolve

    x = _audio(samples, sample_rate)
    if not (0 < decay <= 30 and 0 <= mix <= 1):
        raise ValueError("Use a decay up to 30 seconds and a mix from 0 to 1.")
    start = max(1, round(0.012 * sample_rate))
    if len(x) <= start or not mix:
        return x.copy()
    length = min(len(x) - start, max(1, round(decay * sample_rate)))
    impulse = np.random.default_rng(seed).standard_normal(length)
    impulse *= np.exp(-np.log(1000) * np.arange(length) / (decay * sample_rate))
    impulse *= mix / np.sqrt(np.sum(impulse ** 2))
    result = x.copy()
    result[start:] += oaconvolve(x[:-start], impulse.astype(np.float32)[:, None], axes=0)[:len(x) - start]
    return result


EXAMPLES = {
    "highpass": dict(cutoff_hz=400),
    "lowpass": dict(cutoff_hz=600),
    "compressor": dict(threshold_db=-24),
    "delay": dict(mix=0.55),
    "reverb": dict(mix=0.5),
}
