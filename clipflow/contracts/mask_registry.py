"""Describe named masks separately from immutable track assets."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StrictInt, model_validator

from clipflow.contracts.mask_track import MaskTrack


class MaskVersion(BaseModel):
    """Keep a numbered track and its generator settings."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    version: StrictInt = Field(ge=1)
    track: MaskTrack
    generator: str = Field(min_length=1, pattern=r"\S")
    recipe: dict[str, JsonValue] = Field(default_factory=dict)


class ProjectMask(BaseModel):
    """Bind a stable project name to one active version."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, pattern=r"\S")
    active_version: StrictInt = Field(ge=1)
    versions: tuple[MaskVersion, ...]

    @model_validator(mode="after")
    def check_versions(self) -> ProjectMask:
        numbers = {entry.version for entry in self.versions}
        if len(numbers) != len(self.versions):
            raise ValueError("Duplicate mask version.")
        if self.active_version not in numbers:
            raise ValueError("Unknown active mask version.")
        return self

    def resolve(self, version: int | None = None) -> MaskTrack:
        """Resolve a pinned version or follow the active selection."""
        number = self.active_version if version is None else version
        for entry in self.versions:
            if type(number) is int and entry.version == number:
                return entry.track
        raise ValueError(f"Unknown mask version: {self.id} / {number}")


class MaskRegistry(BaseModel):
    """Snapshot the named masks for one project."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Literal[1] = 1
    masks: tuple[ProjectMask, ...] = ()

    @model_validator(mode="after")
    def check_names(self) -> MaskRegistry:
        if len({mask.id for mask in self.masks}) != len(self.masks):
            raise ValueError("Duplicate mask ID.")
        return self

    def get(self, mask_id: str) -> ProjectMask:
        for mask in self.masks:
            if mask.id == mask_id:
                return mask
        raise ValueError(f"Unknown project mask: {mask_id}")
