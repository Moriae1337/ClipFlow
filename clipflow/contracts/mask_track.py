"""Describe reusable frame masks independently of their producer."""

from typing import Literal, Mapping

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt


class MaskTrack(BaseModel):
    """Describe a reusable mask sequence on the output frame grid."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    asset_path: str = Field(min_length=1)
    source_id: str = Field(min_length=1)

    width: StrictInt = Field(gt=0)
    height: StrictInt = Field(gt=0)

    start_frame: StrictInt = Field(ge=0)
    frame_count: StrictInt = Field(gt=0)

    fps_num: StrictInt = Field(gt=0)
    fps_den: StrictInt = Field(default=1, gt=0)

    channel: Literal["alpha", "luma"] = "alpha"

    def frame_at(self, frame: int) -> int:
        """Return the zero-based mask frame for an output frame.

        :raises ValueError: If the frame lies outside the track's half-open interval.
        """
        index = frame - self.start_frame
        if not 0 <= index < self.frame_count:
            raise ValueError("Frame outside mask interval.")
        return index


class MaskReference(BaseModel):
    """Reference a reusable mask track from an effect."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    track_id: str = Field(min_length=1)
    invert: StrictBool = False

    def resolve(self, tracks: Mapping[str, MaskTrack]) -> MaskTrack:
        """Resolve the referenced track without loading media."""
        track = tracks.get(self.track_id)
        if track is None or track.id != self.track_id:
            raise ValueError(f"Unknown mask track: {self.track_id}")
        return track
