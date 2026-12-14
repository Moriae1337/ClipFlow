"""Describe opposing radial channel offsets on the current canvas."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, resolve
from clipflow.contracts.scalar_curve import ScalarCurve


@dataclass(frozen=True)
class AberrationSample:
    amount: float
    x_px: float
    y_px: float


def _checked(name: str, value: float) -> float:
    low, high = (-0.25, 0.25) if name == "amount" else (0, 1)
    if not low - 1e-12 <= value <= high + 1e-12:
        raise ValueError(f"{name} must be in [{low}, {high}].")
    return min(high, max(low, value))


class ChromaticAberrationEffect(BaseModel):
    """Offset red and blue sampling positions by opposite fractions of the radius."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["chromatic_aberration"] = "chromatic_aberration"
    amount: Animated = 0.01
    center_x: Animated = 0.5
    center_y: Animated = 0.5

    @field_validator("amount", "center_x", "center_y")
    @classmethod
    def validate_control(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            _checked(info.field_name, number)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> AberrationSample:
        """Convert the normalized center to pixel coordinates and check curve excursions."""
        check_canvas(width, height)
        return AberrationSample(
            _checked("amount", resolve(self.amount, progress)),
            _checked("center_x", resolve(self.center_x, progress)) * width - 0.5,
            _checked("center_y", resolve(self.center_y, progress)) * height - 0.5,
        )
