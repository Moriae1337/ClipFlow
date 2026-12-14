"""Define radial light shafts in normalized canvas coordinates."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, resolve
from clipflow.contracts.light_controls import Control, center, check
from clipflow.contracts.scalar_curve import ScalarCurve

RAY_CONTROLS = {
    "center_x": center,
    "center_y": center,
    "length": Control(0.45, 0, 1, "fraction of radius"),
    "threshold": Control(0.65, 0, 0.999, "encoded Rec.709 luma"),
    "intensity": Control(1, 0, 8, "gain"),
    "decay": Control(2, 0, 10, "exponential falloff"),
}


@dataclass(frozen=True)
class RaySample:
    x_px: float
    y_px: float
    length: float
    threshold: float
    intensity: float
    decay: float
    tint: str


class LightRaysEffect(BaseModel):
    """Cast tinted rays outward from bright details relative to an animated origin."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["light_rays"] = "light_rays"
    center_x: Animated = center.default
    center_y: Animated = center.default
    length: Animated = RAY_CONTROLS["length"].default
    threshold: Animated = RAY_CONTROLS["threshold"].default
    intensity: Animated = RAY_CONTROLS["intensity"].default
    decay: Animated = RAY_CONTROLS["decay"].default
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")

    @field_validator(*RAY_CONTROLS)
    @classmethod
    def validate_keys(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            check(info.field_name, number, RAY_CONTROLS[info.field_name])
        return value

    def sample(self, progress: float, *, width: int, height: int) -> RaySample:
        """Sample normalized controls and reject out-of-range curve excursions."""
        check_canvas(width, height)

        def at(name: str) -> float:
            return check(name, resolve(getattr(self, name), progress), RAY_CONTROLS[name])

        return RaySample(
            at("center_x") * width - 0.5,
            at("center_y") * height - 0.5,
            at("length"),
            at("threshold"),
            at("intensity"),
            at("decay"),
            self.tint,
        )
