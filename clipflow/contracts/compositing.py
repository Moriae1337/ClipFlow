"""Shared layer blend and matte controls independent of a transition."""

from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field

from clipflow.contracts.effect_sampling import Animated, resolve
from clipflow.contracts.scalar_curve import ScalarCurve

BlendMode = Literal[
    "normal", "screen", "add", "multiply", "overlay", "soft_light", "difference", "lighten", "darken"
]


def _check_strength(value: Animated) -> Animated:
    values = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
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
