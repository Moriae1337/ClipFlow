"""Separation port for source sound effects."""
from typing import Protocol

import numpy as np


class EffectsSeparator(Protocol):
    """Pull the effects layer (no speech, no music) out of source audio."""

    sample_rate: int

    def effects(self, audio: np.ndarray) -> np.ndarray:
        """Return the effects of stereo ``(samples, 2)`` audio at ``sample_rate``, same shape."""
        ...
