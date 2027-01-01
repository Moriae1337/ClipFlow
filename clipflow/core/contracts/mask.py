"""Tracked mask frames and the project mask registry."""

from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictInt,
    model_validator,
)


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

        Raises:
            ValueError: If the frame is not an integer in the track's half-open interval.
        """
        if type(frame) is not int:
            raise ValueError("Expected an integer output frame.")
        index = frame - self.start_frame
        if not 0 <= index < self.frame_count:
            raise ValueError("Frame outside mask interval.")
        return index


class ProjectMask(BaseModel):
    """Bind a project ID to one track and its generator settings."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    id: str = Field(min_length=1, pattern=r"\S")
    track: MaskTrack
    generator: str = Field(min_length=1, pattern=r"\S")
    recipe: dict[str, JsonValue] = Field(default_factory=dict)


class MaskRegistry(BaseModel):
    """Snapshot the named masks for one project."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[2] = 2
    masks: tuple[ProjectMask, ...] = ()

    @model_validator(mode="after")
    def check_names(self) -> MaskRegistry:
        """Reject two masks with the same ID."""
        if len({mask.id for mask in self.masks}) != len(self.masks):
            raise ValueError("Duplicate mask ID.")
        return self

    def get(self, mask_id: str) -> ProjectMask:
        """Return one mask, or raise `ValueError` for an unknown ID."""
        for mask in self.masks:
            if mask.id == mask_id:
                return mask
        raise ValueError(f"Unknown project mask: {mask_id}")
