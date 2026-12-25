"""Playback timing calculations shared by editing and rendering."""

from math import isfinite
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

DEFAULT_PLANNING_FPS = 30


def preview_frame(song_time: float, origin: float, fps: int) -> int:
    """Return the zero-based preview frame for a song time and origin in seconds."""
    return round((song_time - origin) * fps)


def playback_duration(
    source_duration: float,
    speed: float = 1.0,
) -> float:
    """Return playback duration in seconds at a constant speed.

    Raises:
        ValueError: If duration or speed is not finite and positive.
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
    fps: int = DEFAULT_PLANNING_FPS,
) -> float:
    """Return usable playback seconds after reserving one source-time frame.

    Args:
        fps: Planning frame rate used for the source boundary margin.

    Returns:
        Zero when the source interval cannot cover the margin.

    Raises:
        ValueError: If the frame rate or speed is invalid.
    """
    if fps <= 0:
        raise ValueError("Planning fps must be positive.")

    if not isfinite(speed) or speed <= 0:
        raise ValueError("Playback speed must be finite and positive.")

    usable = source_end - source_start - 1 / fps

    if usable <= 0:
        return 0.0

    return playback_duration(usable, speed)


class Ramp(BaseModel):
    """Optional motion accent for visible action. Entry and exit multiply mean speed."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    entry: float = Field(gt=0)
    exit: float = Field(gt=0)
    speed: Optional[float] = Field(default=None, gt=0, le=1)
    interpolation: Literal["auto", "off", "rife", "film"] = "auto"


class IndexedRamp(Ramp):
    """A curve for a zero-based clip in the requested sequence."""

    speed: Optional[float] = Field(default=None, gt=0)
    clip: int = Field(ge=0)


class ClipSpeed(BaseModel):
    """Constant speed for one zero-based clip."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    clip: int = Field(ge=0)
    speed: float = Field(gt=0)
