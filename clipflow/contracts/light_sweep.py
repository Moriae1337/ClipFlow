"""Define a movable light band using normalized canvas coordinates."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, resolve
from clipflow.contracts.light_controls import Control, check
from clipflow.contracts.scalar_curve import ScalarCurve

SWEEP_CONTROLS = {
    "position": Control(0.5, -1, 2, "fraction of projected canvas"),
    "angle_deg": Control(0, -36000, 36000, "clockwise degrees of travel"),
    "width": Control(0.2, 0, 2, "fraction of short side"),
    "softness": Control(1, 0, 1, "fraction of half-width"),
    "intensity": Control(0.6, 0, 1, "screen strength"),
}


@dataclass(frozen=True)
class SweepSample:
    position: float
    angle_deg: float
    width_px: float
    softness: float
    intensity: float
    tint: str


class LightSweepEffect(BaseModel):
    """Animate a tinted band by keying position along the chosen normal."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["light_sweep"] = "light_sweep"
    position: Animated = SWEEP_CONTROLS["position"].default
    angle_deg: Animated = SWEEP_CONTROLS["angle_deg"].default
    width: Animated = SWEEP_CONTROLS["width"].default
    softness: Animated = SWEEP_CONTROLS["softness"].default
    intensity: Animated = SWEEP_CONTROLS["intensity"].default
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")

    @field_validator(*SWEEP_CONTROLS)
    @classmethod
    def validate_keys(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            check(info.field_name, number, SWEEP_CONTROLS[info.field_name])
        return value

    def sample(self, progress: float, *, width: int, height: int) -> SweepSample:
        """Resolve the full band width in output pixels on the local clock."""
        check_canvas(width, height)

        def at(name: str) -> float:
            return check(name, resolve(getattr(self, name), progress), SWEEP_CONTROLS[name])

        return SweepSample(
            at("position"),
            at("angle_deg"),
            at("width") * min(width, height),
            at("softness"),
            at("intensity"),
            self.tint,
        )
