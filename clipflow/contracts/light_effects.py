"""Sample light and channel operations using the shared animation controls."""

from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, resolve
from clipflow.contracts.light_controls import LIGHT_CONTROLS, TINTED, check, strength
from clipflow.contracts.scalar_curve import ScalarCurve

LightKind = Literal["flash", "bloom", "glow", "vignette", "halation", "rgb_split"]


@dataclass(frozen=True)
class LightSample:
    """Store normalized editorial parameters at one layer time."""

    kind: LightKind
    params: dict[str, float]
    mix: float
    tint: Optional[str]


class LightEffect(BaseModel):
    """Use Animation Engine parameter names with the enclosing layer clock."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    kind: LightKind
    params: dict[str, Animated] = Field(default_factory=dict)
    mix: Animated = 1.0
    tint: Optional[str] = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")

    @model_validator(mode="after")
    def validate_controls(self) -> "LightEffect":
        specs = LIGHT_CONTROLS[self.kind]
        if self.tint is not None and self.kind not in TINTED:
            raise ValueError(f"{self.kind} does not support tint.")
        unknown = set(self.params) - set(specs)
        if unknown:
            raise ValueError(f"Unknown {self.kind} parameters: {sorted(unknown)}.")
        for name, value in [("mix", self.mix), *self.params.items()]:
            spec = strength if name == "mix" else specs[name]
            keys = (k.value for k in value.keys) if isinstance(value, ScalarCurve) else (value,)
            for number in keys:
                check(f"{self.kind}.{name}", number, spec)
        return self

    def sample(self, progress: float, *, width: int, height: int) -> LightSample:
        """Resolve defaults and reject Bézier excursions on the sampled frame."""
        check_canvas(width, height)
        params = {
            name: check(f"{self.kind}.{name}", resolve(self.params.get(name, spec.default), progress), spec)
            for name, spec in LIGHT_CONTROLS[self.kind].items()
        }
        mix = check(f"{self.kind}.mix", resolve(self.mix, progress), strength)
        return LightSample(self.kind, params, mix, self.tint)
