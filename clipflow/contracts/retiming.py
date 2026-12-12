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


def available_playback_duration(
    source_start: float,
    source_end: float,
    speed: float = 1.0,
    fps: int = 30,
) -> float:
    """Return usable playback seconds after reserving one source-time frame.

    :param fps: Planning frame rate used for the source boundary margin.
    :returns: Zero when the source interval cannot cover the margin.
    :raises ValueError: If the frame rate or speed is invalid.
    """
    if fps <= 0:
        raise ValueError("Planning fps must be positive.")

    if not isfinite(speed) or speed <= 0:
        raise ValueError("Playback speed must be finite and positive.")

    usable = source_end - source_start - 1 / fps

    if usable <= 0:
        return 0.0

    return playback_duration(usable, speed)
