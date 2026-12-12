"""Playback timing calculations shared by editing and rendering."""

from math import isfinite


def playback_duration(
    source_duration: float,
    speed: float = 1.0,
) -> float:
    """Return playback duration in seconds at a constant speed.

    :raises ValueError: If duration or speed is not finite and positive.
    """
    if not isfinite(source_duration) or source_duration <= 0:
        raise ValueError("Source duration must be finite and positive.")

    if not isfinite(speed) or speed <= 0:
        raise ValueError("Playback speed must be finite and positive.")

    return source_duration / speed
