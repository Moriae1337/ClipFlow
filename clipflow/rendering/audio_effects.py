"""Process a stereo track in playback order before track gain."""

import numpy as np
from scipy import signal

from clipflow.contracts.audio_effects import LowPass
from clipflow.rendering.sfx import RATE


def lowpass(audio: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Filter a continuous stereo buffer without resetting at event boundaries."""
    sections = signal.butter(2, cutoff_hz, "low", fs=RATE, output="sos")
    return signal.sosfilt(sections, audio, axis=0).astype(np.float32)


def apply_effects(audio: np.ndarray, effects: list[LowPass]) -> np.ndarray:
    """Return the original buffer on bypass and a separate buffer otherwise."""
    for effect in effects:
        if not effect.enabled or effect.mix == 0:
            continue
        processed = lowpass(audio, effect.cutoff_hz)
        if effect.mix < 1:
            processed -= audio
            processed *= effect.mix
            processed += audio
        audio = processed
    return audio
