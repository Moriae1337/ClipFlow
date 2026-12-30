"""Shape masks, tracked mask frames and the project mask registry."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import cos, hypot, isfinite, radians, sin
from typing import Literal, Mapping

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    StrictBool,
    StrictInt,
    field_validator,
    model_validator,
)

from clipflow.core.contracts.effects.effect_sampling import Animated, check_canvas, nonnegative_keys, resolve

Shape = Literal["ellipse", "rectangle", "linear"]


@dataclass(frozen=True)
class MaskSample:
    """Resolve the coverage of a rotated shape with a soft boundary in pixels."""

    shape: Shape
    x_px: float
    y_px: float
    width_px: float
    height_px: float
    angle_deg: float
    feather_px: float
    invert: bool

    def rotation(self) -> tuple[float, float]:
        """Return cosine and sine with exact quarter turns to keep hard edges aligned."""
        angle = self.angle_deg % 360
        if angle % 90 == 0:
            return ((1, 0), (0, 1), (-1, 0), (0, -1))[int(angle // 90)]
        theta = radians(angle)
        return cos(theta), sin(theta)

    def coverage(self, x_px: float, y_px: float) -> float:
        """Return an alpha multiplier at a pixel center.

        The linear mask covers local x ≤ 0. Ellipse feather uses the smaller radius.
        Zero-area closed shapes are empty before inversion.
        """
        if not isfinite(x_px) or not isfinite(y_px):
            raise ValueError("Mask coordinates must be finite.")
        dx, dy = x_px - self.x_px, y_px - self.y_px
        c, s = self.rotation()
        x = c * dx + s * dy
        y = -s * dx + c * dy
        a, b = self.width_px / 2, self.height_px / 2
        if self.shape == "linear":
            distance = -x
        elif not a or not b:
            return float(self.invert)
        elif self.shape == "ellipse":
            distance = (1 - hypot(x / a, y / b)) * min(a, b)
        else:
            distance = min(a - abs(x), b - abs(y))
        if self.feather_px:
            t = min(1.0, max(0.0, 0.5 + distance / self.feather_px))
            alpha = t * t * (3 - 2 * t)
        else:
            alpha = float(distance >= 0)
        return 1 - alpha if self.invert else alpha


class Mask(BaseModel):
    """Multiply coverage with an animated ellipse, rectangle or half-plane.

    Center and size use fractions of the corresponding canvas axes. Positive angles
    turn clockwise. Feather spans a fraction of the shorter side across the boundary.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    shape: Shape
    center_x: Animated = 0.5
    center_y: Animated = 0.5
    width: Animated = 1.0
    height: Animated = 1.0
    angle_deg: Animated = 0.0
    feather: Animated = 0.0
    invert: StrictBool = False

    _lengths = field_validator("width", "height", "feather")(nonnegative_keys)

    def sample(self, progress: float, *, width: int, height: int) -> MaskSample:
        """Resolve the mask on the same pixel grid as the layer being processed."""
        check_canvas(width, height)
        w = resolve(self.width, progress, width)
        h = resolve(self.height, progress, height)
        feather = resolve(self.feather, progress, min(width, height))
        if min(w, h, feather) < 0:
            raise ValueError("Sampled mask lengths must be nonnegative.")
        return MaskSample(
            self.shape,
            resolve(self.center_x, progress, width),
            resolve(self.center_y, progress, height),
            w,
            h,
            resolve(self.angle_deg, progress),
            feather,
            self.invert,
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
            ValueError: If the frame lies outside the track's half-open interval.
        """
        index = frame - self.start_frame
        if not 0 <= index < self.frame_count:
            raise ValueError("Frame outside mask interval.")
        return index

    def validate_compatibility(
        self,
        *,
        source_id: str,
        width: int,
        height: int,
        fps: Fraction,
        total_frames: int,
    ) -> None:
        """Check the mask against the output video grid.

        Raises:
            ValueError: If the source, dimensions or rate differ, or the mask exceeds the video.
        """
        if self.source_id != source_id:
            raise ValueError("Mask source mismatch.")

        if (self.width, self.height) != (width, height):
            raise ValueError("Mask resolution mismatch.")

        if Fraction(self.fps_num, self.fps_den) != fps:
            raise ValueError("Mask frame rate mismatch.")

        if self.start_frame + self.frame_count > total_frames:
            raise ValueError("Mask exceeds video duration.")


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

    def entry(self, version: int | None = None) -> MaskVersion:
        """Select a pinned or active revision together with its track and recipe."""
        number = self.active_version if version is None else version
        for entry in self.versions:
            if type(number) is int and entry.version == number:
                return entry
        raise ValueError(f"Unknown mask version: {self.id} / {number}")

    def resolve(self, version: int | None = None) -> MaskTrack:
        return self.entry(version).track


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
