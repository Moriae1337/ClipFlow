"""
Edit plan schemas.
"""

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, model_serializer, model_validator

from clipflow.contracts.retiming import playback_duration
from clipflow.contracts.time_map import TimeMap


class TimelineClip(BaseModel):
    """
    Timeline clip placement instruction.

    :ivar asset_path: Path to source video.
    :ivar source_start: Source in-point in seconds.
    :ivar source_end: Source out-point in seconds.
    :ivar timeline_start: In-point on the original music file's time axis.
    :ivar timeline_end: Out-point on the original music file's time axis.
    """

    asset_path: str = Field(..., description="File path to the raw video media file")
    source_start: float = Field(..., ge=0.0, description="In-point in original video file in seconds")
    source_end: float = Field(..., gt=0.0, description="Out-point in original video file in seconds")
    timeline_start: float = Field(
        ..., ge=0.0, description="Placement start in seconds on the original music file's time axis"
    )
    timeline_end: float = Field(
        ..., gt=0.0, description="Placement end in seconds on the original music file's time axis"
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

    @model_serializer(mode="wrap")
    def serialize_clip(self, handler):
        """Preserve the serialized shape of constant-speed clips."""
        data = handler(self)
        if self.time_map is None:
            data.pop("time_map", None)
        if self.interpolation == "off":
            data.pop("interpolation", None)
        return data

    @property
    def clip_duration(self) -> float:
        """Return timeline duration in seconds on the original music axis."""
        return self.timeline_end - self.timeline_start

    @model_validator(mode="after")
    def validate_clip_timestamps(self) -> "TimelineClip":
        """Require increasing intervals with speed-adjusted playback duration.

        :raises ValueError: For reversed ranges or a duration mismatch over 1 ms.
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

            first = self.time_map.keyframes[0]
            last = self.time_map.keyframes[-1]
            if (
                abs(first.at) > 1e-3
                or abs(last.at - self.clip_duration) > 1e-3
                or abs(first.source - self.source_start) > 1e-3
                or abs(last.source - self.source_end) > 1e-3
            ):
                raise ValueError("Time map must match clip boundaries.")
            return self

        if self.interpolation != "off":
            raise ValueError("Interpolation requires a time_map.")
        source_dur = self.source_end - self.source_start
        timeline_dur = self.timeline_end - self.timeline_start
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
        return self


class DialogueOverlay(BaseModel):
    """An isolated source-voice excerpt placed over the music bed."""

    # Source bounds address the prepared stem; timeline_start uses the music clock.
    asset_path: str = Field(..., description="Path to the isolated voice stem")
    source_start: float = Field(..., ge=0.0, description="Phrase in-point in the isolated source stem")
    source_end: float = Field(..., gt=0.0, description="Phrase out-point in the isolated source stem")
    timeline_start: float = Field(
        ..., ge=0.0, description="Phrase start in seconds on the original music file's time axis"
    )
    gain: float = Field(default=1.0, gt=0.0, le=4.0, description="Linear gain applied to the isolated voice")
    music_duck: Optional[float] = Field(
        default=None, gt=0.0, le=1.0, description="Music gain under this line; null uses the default duck"
    )

    @model_validator(mode="after")
    def validate_dialogue_timestamps(self) -> "DialogueOverlay":
        """Require increasing source bounds for the prepared voice stem.

        :raises ValueError: If the source end is not later than its start.
        """
        if self.source_end <= self.source_start:
            raise ValueError("source_end must be greater than source_start")
        return self


class EditPlan(BaseModel):
    """
    Main EditPlan artifact.

    :ivar music_path: Path to music track.
    :ivar music_start: Music in-point in seconds.
    :ivar music_end: Music out-point in seconds.
    :ivar clips: Ordered timeline clips.
    """

    music_path: str = Field(..., description="File path to the selected music track")
    music_start: float = Field(default=0.0, ge=0.0, description="In-point of the music track in seconds")
    music_end: float = Field(..., gt=0.0, description="Out-point of the music track in seconds")
    clips: List[TimelineClip] = Field(
        default_factory=list, description="Ordered list of visual clips placed on the timeline"
    )
    dialogue_overlays: List[DialogueOverlay] = Field(
        default_factory=list, description="Isolated dialogue phrases mixed over music"
    )

    @property
    def total_visual_duration(self) -> float:
        """Sum visual clip durations in seconds; gaps are excluded."""
        return sum(clip.clip_duration for clip in self.clips)
