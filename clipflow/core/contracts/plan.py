"""Edit plan schemas."""

from math import isfinite
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core.contracts.time_map import TimeKeyframe, TimeMap


def without_removed(data: Any, *names: str) -> Any:
    """Return saved plan data without empty fields that ClipFlow no longer renders.

    Raises:
        ValueError: If one of the fields still describes a change to the picture.
    """
    if not isinstance(data, dict):
        return data
    for name in names:
        value = data.get(name)
        if value.get("effects") if isinstance(value, dict) else value:
            raise ValueError(f"ClipFlow no longer renders {name}. Draw it in a script with clipflow.fx "
                             "and clipflow.Edit.render, then delete the field.")
    return {name: value for name, value in data.items() if name not in names}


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


class Framing(BaseModel):
    """Fill the output frame with a crop taken from the source at full resolution.

    x and y are the crop center as fractions of the source picture, kept inside it. zoom above 1 crops tighter.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    x: float = Field(default=0.5, ge=0, le=1)
    y: float = Field(default=0.5, ge=0, le=1)
    zoom: float = Field(default=1.0, ge=1, le=20)


class TimelineClip(BaseModel):
    """Place a source interval on the timeline, in seconds."""

    model_config = ConfigDict(extra="forbid")

    asset_path: str = Field(..., description="File path to the raw video media file")
    source_start: float = Field(..., ge=0.0, description="In-point in original video file in seconds")
    source_end: float = Field(..., gt=0.0, description="Out-point in original video file in seconds")
    timeline_start: float = Field(
        ..., ge=0.0, description="Placement start in seconds on the timeline"
    )
    timeline_end: float = Field(
        ..., gt=0.0, description="Placement end in seconds on the timeline"
    )
    speed: float = Field(
        default=1.0,
        gt=0.0,
        allow_inf_nan=False,
        description="Constant playback speed multiplier",
    )
    time_map: Optional[TimeMap] = Field(
        default=None,
        description="Optional clip-local playback time mapping",
    )
    interpolation: Literal["off", "rife", "film", "auto"] = "off"
    framing: Optional[Framing] = Field(
        default=None,
        description="Crop that fills the output frame. Null fits the whole picture inside it.",
    )

    @model_validator(mode="before")
    @classmethod
    def drop_removed_fields(cls, data: Any) -> Any:
        """Accept plans saved before the effect format was removed."""
        return without_removed(data, "effect_stack")

    @property
    def clip_duration(self) -> float:
        """Return timeline duration in seconds."""
        return self.timeline_end - self.timeline_start

    @model_validator(mode="after")
    def validate_clip_timestamps(self) -> "TimelineClip":
        """Require increasing intervals with speed-adjusted playback duration.

        Raises:
            ValueError: For reversed ranges or a duration mismatch over 1 ms.
        """
        if self.source_end <= self.source_start:
            raise ValueError(
                f"source_end ({self.source_end}s) must be greater than source_start ({self.source_start}s)"
            )
        if self.timeline_end <= self.timeline_start:
            raise ValueError(
                f"timeline_end ({self.timeline_end}s) must be greater than timeline_start ({self.timeline_start}s)"
            )

        if self.time_map is not None:
            if self.speed != 1.0:
                raise ValueError("Cannot combine time_map with constant speed.")

            self.time_map.check_bounds(self.source_start, self.source_end, self.clip_duration)
            return self

        if self.interpolation != "off" and self.speed == 1.0:
            raise ValueError("Interpolation requires a time_map or a constant speed other than 1.")
        source_dur = self.source_end - self.source_start
        timeline_dur = self.clip_duration
        expected_dur = playback_duration(source_dur, self.speed)

        if abs(expected_dur - timeline_dur) > 1e-3:
            if self.speed == 1.0:
                raise ValueError(
                    f"Source duration ({source_dur:.3f}s) does not match "
                    f"timeline duration ({timeline_dur:.3f}s)"
                )

            raise ValueError(
                f"Playback duration ({expected_dur:.3f}s at {self.speed:g}x) "
                f"does not match timeline duration ({timeline_dur:.3f}s)"
            )
        if self.interpolation != "off":
            # Only mapped clips are interpolated, so keep one constant-speed form with a straight map.
            self.time_map = TimeMap((
                TimeKeyframe(0.0, self.source_start), TimeKeyframe(timeline_dur, self.source_end)
            ))
            self.speed = 1.0
        return self


class EditPlan(BaseModel):
    """Picture placements in timeline seconds. Frame zero is timeline_start."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    timeline_start: float = Field(default=0.0, ge=0)
    timeline_end: float = Field(gt=0)
    clips: list[TimelineClip] = Field(
        default_factory=list, description="Ordered list of visual clips placed on the timeline"
    )

    @model_validator(mode="before")
    @classmethod
    def drop_removed_fields(cls, data: Any) -> Any:
        """Accept plans saved before transitions were removed and explain where music goes."""
        if isinstance(data, dict) and "music_path" in data:
            raise ValueError("ClipFlow no longer reads music_path. Set timeline_start and timeline_end, and put the "
                             "song in the project's audio tracks or mix it in a script.")
        data = without_removed(data, "transitions")
        if isinstance(data, dict):
            data.pop("transition_fps", None)
        return data

    @model_validator(mode="after")
    def validate_window(self) -> "EditPlan":
        """Require a nonempty timeline window."""
        if self.timeline_end <= self.timeline_start:
            raise ValueError("timeline_end must be greater than timeline_start")
        return self

    def frame_at(self, seconds: float, fps: int) -> int:
        """Round an absolute timeline position to a frame relative to the edit in-point."""
        position = (seconds - self.timeline_start) * fps
        if not isfinite(position):
            raise ValueError("Timeline timing must be finite.")
        return round(position)

    def clip_frames(self, clip: TimelineClip, fps: int) -> tuple[int, int]:
        """Return the half-open output span, rounding each boundary independently."""
        return self.frame_at(clip.timeline_start, fps), self.frame_at(clip.timeline_end, fps)
