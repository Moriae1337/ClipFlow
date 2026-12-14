"""Describe an animated light leak from a canvas edge."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, resolve
from clipflow.contracts.fractal_noise import NoiseSample
from clipflow.contracts.light_controls import Control, check
from clipflow.contracts.scalar_curve import ScalarCurve

LEAK_CONTROLS = {
    "angle_deg": Control(0, -36000, 36000, "clockwise degrees inward"),
    "reach": Control(0.5, 0, 2, "fraction of projected canvas"),
    "softness": Control(1, 0, 1, "fraction of reach"),
    "intensity": Control(1, 0, 8, "gain"),
    "texture": Control(0.65, 0, 1, "boundary variation"),
    "scale": Control(0.6, 0.005, 8, "fraction of short side"),
    "evolution": Control(0, -10000, 10000, "noise coordinate"),
}


@dataclass(frozen=True)
class LeakSample:
    angle_deg: float
    reach: float
    softness: float
    intensity: float
    texture: float
    noise: NoiseSample
    tint: str
    edge_tint: str


class LightLeaksEffect(BaseModel):
    """Animate a two-color edge exposure using deterministic fractal noise."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["light_leaks"] = "light_leaks"
    angle_deg: Animated = LEAK_CONTROLS["angle_deg"].default
    reach: Animated = LEAK_CONTROLS["reach"].default
    softness: Animated = LEAK_CONTROLS["softness"].default
    intensity: Animated = LEAK_CONTROLS["intensity"].default
    texture: Animated = LEAK_CONTROLS["texture"].default
    scale: Animated = LEAK_CONTROLS["scale"].default
    evolution: Animated = LEAK_CONTROLS["evolution"].default
    seed: int = Field(default=0, strict=True, ge=0, le=4294967295)
    tint: str = Field(default="#FF3814", pattern=r"^#[0-9a-fA-F]{6}$")
    edge_tint: str = Field(default="#FFDB81", pattern=r"^#[0-9a-fA-F]{6}$")

    @field_validator(*LEAK_CONTROLS)
    @classmethod
    def validate_keys(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            check(info.field_name, number, LEAK_CONTROLS[info.field_name])
        return value

    def sample(self, progress: float, *, width: int, height: int) -> LeakSample:
        """Resolve local curves and convert the noise scale to pixels."""
        check_canvas(width, height)

        def at(name: str) -> float:
            return check(name, resolve(getattr(self, name), progress), LEAK_CONTROLS[name])

        noise = NoiseSample(
            seed=self.seed,
            octaves=3,
            persistence=0.45,
            scale_px=at("scale") * min(width, height),
            x_px=0,
            y_px=0,
            evolution=at("evolution"),
            contrast=1,
            brightness=0,
        )
        return LeakSample(
            at("angle_deg"),
            at("reach"),
            at("softness"),
            at("intensity"),
            at("texture"),
            noise,
            self.tint,
            self.edge_tint,
        )
