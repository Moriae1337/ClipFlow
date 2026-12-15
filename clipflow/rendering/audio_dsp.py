"""Evaluate a fixed-size graph on bounded PCM buffers without file access."""

from time import monotonic

import numpy as np

from clipflow.contracts.audio_dsp import AudioDSP

MAX_SECONDS = 3
MAX_RATE = 48000


def _levels(signal: np.ndarray) -> dict:
    return dict(peak=float(np.max(np.abs(signal))), rms=float(np.sqrt(np.mean(signal * signal))))


def process_pcm(pcm: bytes, channels: int, rate: int, recipe: AudioDSP) -> tuple[bytes, dict]:
    """Process little-endian signed PCM16, preserving channel count and frame count."""
    if channels not in (1, 2) or not 8000 <= rate <= MAX_RATE:
        raise ValueError("Expected mono or stereo at 8000 to 48000 Hz.")
    frames, remainder = divmod(len(pcm), 2 * channels)
    if remainder or not 0 < frames <= MAX_SECONDS * rate:
        raise ValueError("Expected complete PCM frames up to three seconds.")
    deadline = monotonic() + 2
    signals = [np.frombuffer(pcm, dtype="<i2").reshape(-1, channels) / 32768.0]
    peaks = []
    for index, node in enumerate(recipe.nodes, 1):
        x = signals[node.source]
        if node.op == "add":
            y = x + signals[node.other]
        elif node.op == "multiply":
            y = x * signals[node.other]
        elif node.op == "scale":
            y = x * node.factor
        elif node.op == "abs":
            y = np.abs(x)
        elif node.op == "delay":
            y = np.zeros_like(x)
            y[node.frames :] = x[: -node.frames]
        elif node.op == "mean":
            # A fixed denominator includes zero padding before the first frame.
            y = np.cumsum(x, axis=0)
            y[node.frames :] -= y[: -node.frames].copy()
            y /= node.frames
        else:
            raise ValueError("Unsupported DSP operation.")
        peak = float(np.max(np.abs(y)))
        if not np.isfinite(peak) or peak > 64:
            raise ValueError(f"Node {index} exceeds the finite signal limit of 64.")
        peaks.append(peak)
        signals.append(y)
        if monotonic() > deadline:
            raise TimeoutError("DSP exceeded two seconds.")

    # Attenuate both channels together, leaving quiet signals untouched.
    gain = 0.95 / peak if peak > 0.95 else 1.0
    output = np.rint(y * gain * 32768).astype("<i2")
    return output.tobytes(), dict(
        frames=frames,
        channels=channels,
        sample_rate=rate,
        node_peaks=peaks,
        input_levels=_levels(signals[0]),
        output_levels=_levels(output / 32768.0),
        gain=gain,
    )
