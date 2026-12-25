"""Layer blending, mattes, project masks, spill removal and grade curves."""

from typing import Annotated, Literal, Optional

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_serializer

from clipflow.core.contracts.effects.effect_sampling import Animated, resolve
from clipflow.core.contracts.scalar_curve import key_values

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
