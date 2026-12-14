"""Describe procedural reveals between two prepared transition layers."""

from typing import Annotated, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator

from clipflow.contracts.effect_sampling import Animated, resolve
from clipflow.contracts.fractal_noise import TurbulentNoise
from clipflow.contracts.light_controls import Control, center, check, strength
from clipflow.contracts.scalar_curve import ScalarCurve

WIPE_CONTROLS = {
    "feather": Control(0.02, 0, 1, "fraction of reveal field"),
    "angle_deg": Control(0, -36000, 36000, "clockwise degrees"),
    "center_x": center,
    "center_y": center,
    "phase": Control(0, -10000, 10000, "cycles"),
    "spacing": Control(0.1, 0.001, 4, "fraction of short side"),
    "aspect": Control(1, 0.05, 20, "width / height"),
}


class TransitionProgress(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    completion: Optional[ScalarCurve] = None

    @field_validator("completion")
    @classmethod
    def check_completion(cls, value):
        if value is not None:
            if value.keys[0].value != 0 or value.keys[-1].value != 1:
                raise ValueError("Completion must run from zero to one.")
            for key in value.keys:
                check("completion", key.value, strength)
        return value

    def progress(self, t: float) -> float:
        """Sample completion on a clock spanning the first and last visible frames."""
        return check("completion", self.completion.value_at(t) if self.completion else t, strength)


class _Reveal(TransitionProgress):
    feather: Animated = 0.02
    reverse: StrictBool = False

    @field_validator("*")
    @classmethod
    def validate_controls(cls, value, info):
        spec = WIPE_CONTROLS.get(info.field_name)
        if spec:
            keys = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
            for v in keys:
                check(info.field_name, v, spec)
        return value

    def at(self, name: str, t: float) -> float:
        return check(name, resolve(getattr(self, name), t), WIPE_CONTROLS[name])


class LinearWipe(_Reveal):
    kind: Literal["linear_wipe"] = "linear_wipe"
    angle_deg: Animated = 0.0


class _Centered(_Reveal):
    center_x: Animated = 0.5
    center_y: Animated = 0.5


class RadialWipe(_Centered):
    kind: Literal["radial_wipe"] = "radial_wipe"
    angle_deg: Animated = 0.0


class VenetianBlinds(_Reveal):
    kind: Literal["venetian_blinds"] = "venetian_blinds"
    angle_deg: Animated = 0.0
    spacing: Animated = 0.1
    phase: Animated = 0.0


class IrisWipe(_Centered):
    kind: Literal["iris_wipe"] = "iris_wipe"
    shape: Literal["ellipse", "rectangle"] = "ellipse"
    aspect: Animated = 1.0


class BlockDissolve(_Reveal):
    kind: Literal["block_dissolve"] = "block_dissolve"
    columns: int = Field(default=24, ge=1, le=512, strict=True)
    rows: int = Field(default=14, ge=1, le=512, strict=True)
    seed: int = Field(default=0, ge=0, le=4294967295, strict=True)


class TurbulentReveal(_Reveal):
    kind: Literal["turbulent_noise"] = "turbulent_noise"
    noise: TurbulentNoise = Field(default_factory=TurbulentNoise)


class GradientWipe(_Reveal):
    """Reveal by a four-corner luminance ramp or the incoming image."""

    kind: Literal["gradient_wipe"] = "gradient_wipe"
    source: Literal["ramp", "incoming"] = "ramp"
    corners: tuple[float, float, float, float] = (0, 1, 1, 0)

    @field_validator("corners")
    @classmethod
    def validate_stops(cls, values):
        if any(not 0 <= v <= 1 for v in values):
            raise ValueError("Expected four normalized gradient values.")
        return values


class VenetianGrid(VenetianBlinds):
    """Open rectangular cells on two perpendicular axes."""

    kind: Literal["venetian_grid"] = "venetian_grid"


WIPE_TYPES = (
    LinearWipe, RadialWipe, VenetianBlinds, IrisWipe, BlockDissolve, TurbulentReveal,
    GradientWipe, VenetianGrid,
)
Wipe = Annotated[
    Union[LinearWipe, RadialWipe, VenetianBlinds, IrisWipe, BlockDissolve, TurbulentReveal,
          GradientWipe, VenetianGrid],
    Field(discriminator="kind"),
]
