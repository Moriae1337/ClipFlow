"""Sample a portable, manually positioned optical flare."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, resolve
from clipflow.contracts.light_controls import Control, check
from clipflow.contracts.scalar_curve import ScalarCurve

FLARE_CONTROLS = {
    "center_x": Control(0.5, -1, 2, "fraction of width"),
    "center_y": Control(0.5, -1, 2, "fraction of height"),
    "radius": Control(0.18, 0, 2, "fraction of short side"),
    "intensity": Control(1, 0, 8, "gain"),
    "core": Control(1, 0, 4, "gain"),
    "halo": Control(0.35, 0, 4, "gain"),
    "ghost": Control(0.18, 0, 4, "gain"),
    "ghost_distance": Control(1, 0, 3, "multiple of source distance from canvas center"),
    "streak": Control(0.5, 0, 4, "gain"),
    "streak_length": Control(0.5, 0, 3, "fraction of width"),
}


@dataclass(frozen=True)
class FlareSample:
    x_px: float
    y_px: float
    radius_px: float
    intensity: float
    core: float
    halo: float
    ghost: float
    ghost_distance: float
    streak: float
    length_px: float
    tint: str


class LensFlareEffect(BaseModel):
    """Animate a light source and independently scale its optical components."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["lens_flare"] = "lens_flare"
    center_x: Animated = FLARE_CONTROLS["center_x"].default
    center_y: Animated = FLARE_CONTROLS["center_y"].default
    radius: Animated = FLARE_CONTROLS["radius"].default
    intensity: Animated = FLARE_CONTROLS["intensity"].default
    core: Animated = FLARE_CONTROLS["core"].default
    halo: Animated = FLARE_CONTROLS["halo"].default
    ghost: Animated = FLARE_CONTROLS["ghost"].default
    ghost_distance: Animated = FLARE_CONTROLS["ghost_distance"].default
    streak: Animated = FLARE_CONTROLS["streak"].default
    streak_length: Animated = FLARE_CONTROLS["streak_length"].default
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")

    @field_validator(*FLARE_CONTROLS)
    @classmethod
    def validate_keys(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            check(info.field_name, number, FLARE_CONTROLS[info.field_name])
        return value

    def sample(self, progress: float, *, width: int, height: int) -> FlareSample:
        """Resolve normalized controls on the local clock and reject curve excursions."""
        check_canvas(width, height)

        def at(name: str) -> float:
            return check(name, resolve(getattr(self, name), progress), FLARE_CONTROLS[name])

        return FlareSample(
            at("center_x") * width - 0.5,
            at("center_y") * height - 0.5,
            at("radius") * min(width, height),
            at("intensity"),
            at("core"),
            at("halo"),
            at("ghost"),
            at("ghost_distance"),
            at("streak"),
            at("streak_length") * width,
            self.tint,
        )
