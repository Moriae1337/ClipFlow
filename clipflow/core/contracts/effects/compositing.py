"""Define layer blending, opacity, shutter sampling, mattes, masks and grade curves."""

from typing import Annotated, Literal, Optional, Tuple, Union

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    field_validator,
    model_serializer,
)

from clipflow.core.contracts.effects.effect_sampling import Animated, check_progress, resolve
from clipflow.core.contracts.scalar_curve import ScalarCurve, key_values

BlendMode = Literal[
    "normal", "screen", "add", "multiply", "overlay", "soft_light", "difference", "lighten", "darken"
]


def _check_strength(value: Animated) -> Animated:
    values = key_values(value)
    if any(not 0 <= v <= 1 for v in values):
        raise ValueError("Strength must stay in [0, 1].")
    return value


Strength = Annotated[Animated, AfterValidator(_check_strength)]


def sample_strength(value: Strength, progress: float) -> float:
    """Reject curve overshoot between otherwise valid keys."""
    sample = resolve(value, progress)
    if not -1e-12 <= sample <= 1 + 1e-12:
        raise ValueError("Sampled strength outside [0, 1].")
    return min(1.0, max(0.0, sample))


class LayerMatte(BaseModel):
    """Gate one layer with another layer's processed pixels before blending."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    layer_id: str = Field(min_length=1, pattern=r"\S")
    mode: Literal["alpha", "alpha_inverted", "luma", "luma_inverted"] = "alpha"
    strength: Strength = 1.0


class LayerMask(BaseModel):
    """Reference a project mask by name, following its active version unless pinned."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mask_id: str = Field(min_length=1, pattern=r"\S")
    version: Optional[StrictInt] = Field(default=None, ge=1)
    invert: StrictBool = False

    time_space: Literal["composition", "source"] = "composition"

    @model_serializer(mode="wrap")
    def serialize_mask(self, handler):
        """Keep composition-clock references byte-compatible with earlier recipes."""
        data = handler(self)
        if self.time_space == "composition":
            data.pop("time_space", None)
        return data


class Despill(BaseModel):
    """Suppress excess screen color globally or near the object's alpha boundary."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    screen: Literal["green", "blue"] = "green"
    strength: Strength = 1.0
    scope: Literal["global", "edge"] = "edge"
    edge_width_px: StrictInt = Field(default=4, ge=1, le=255)
    protection_mask: Optional[LayerMask] = None


def validate_curves(curves: dict[str, list[list[float]]]) -> None:
    """Check piecewise-linear channels before sampling a grade."""
    for name, points in curves.items():
        if name not in ("master", "red", "green", "blue"):
            raise ValueError("Unknown curve channel")
        if not 2 <= len(points) <= 33 or any(len(p) != 2 or not all(0 <= v <= 1 for v in p) for p in points):
            raise ValueError("Expected 2 to 33 normalized [input, output] pairs")
        if points[0][0] != 0 or points[-1][0] != 1 or any(a[0] >= b[0] for a, b in zip(points, points[1:])):
            raise ValueError("Curve inputs must increase from 0 to 1")


class Opacity(BaseModel):
    """Multiply a layer's existing alpha by a constant or animated fraction."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    value: Animated = 1.0

    @field_validator("value")
    @classmethod
    def check_values(cls, value: Union[float, ScalarCurve]) -> Union[float, ScalarCurve]:
        """Require valid opacity at each key."""
        values = key_values(value)
        if any(not 0 <= v <= 1 for v in values):
            raise ValueError("Opacity must be between 0 and 1.")
        return value

    def sample(self, progress: float) -> float:
        """Return the multiplier at normalized progress, rejecting Bézier overshoot."""
        check_progress(progress)
        alpha = self.value.value_at(progress) if isinstance(self.value, ScalarCurve) else self.value
        # A cubic that lies on the upper boundary can round just above one.
        if not 0 <= alpha <= 1 + 1e-15:
            raise ValueError("Sampled opacity must be between 0 and 1.")
        return min(1.0, alpha)


class MotionBlur(BaseModel):
    """Specify equal-weight transform samples within one continuous shot segment."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    samples: int = Field(default=1, ge=1, le=16)
    shutter_degrees: float = Field(default=180.0, ge=0, le=360)

    def sample_frames(self, frame: int, *, frame_count: int) -> Tuple[float, ...]:
        """Center the shutter on the frame, shifting it forward at the segment start.

        Args:
            frame: Zero-based local output frame in this segment.

        Returns:
            Fractional output positions in [0, frame_count) for transform evaluation.
        """
        if type(frame) is not int or type(frame_count) is not int or not 0 <= frame < frame_count:
            raise ValueError("Frame must be inside a positive integer frame budget.")
        if self.samples == 1 or self.shutter_degrees == 0:
            return (float(frame),)

        step = self.shutter_degrees / (360 * self.samples)
        first = max(0.0, frame - (self.samples - 1) * step / 2)
        return tuple(first + i * step for i in range(self.samples))
