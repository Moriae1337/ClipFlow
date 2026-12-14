"""Describe a portable, deterministic grayscale field in canvas coordinates."""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, resolve
from clipflow.contracts.scalar_curve import ScalarCurve

_LIMITS = {
    "scale": (0.005, 8.0),
    "offset_x": (-1000, 1000),
    "offset_y": (-1000, 1000),
    "evolution": (-10000, 10000),
    "contrast": (0, 32),
    "brightness": (-1, 1),
}


def _bounded(name: str, value: float) -> float:
    low, high = _LIMITS[name]
    if not low - 1e-12 <= value <= high + 1e-12:
        raise ValueError(f"Noise {name} must stay within [{low}, {high}].")
    return min(high, max(low, value))


@dataclass(frozen=True)
class NoiseSample:
    """Store a sampled value-noise field using pixels for scale and translation."""

    seed: int
    octaves: int
    persistence: float
    scale_px: float
    x_px: float
    y_px: float
    evolution: float
    contrast: float
    brightness: float
    turbulent: bool = False


class FractalNoise(BaseModel):
    """Generate grayscale value noise with independently animated spatial and temporal controls."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    kind: Literal["fractal_noise", "turbulent_noise"] = "fractal_noise"
    seed: int = Field(default=0, strict=True, ge=0, le=4294967295)
    octaves: int = Field(default=5, strict=True, ge=1, le=8)
    persistence: float = Field(default=0.5, strict=True, ge=0, le=1)
    scale: Animated = 0.25
    offset_x: Animated = 0.0
    offset_y: Animated = 0.0
    evolution: Animated = 0.0
    contrast: Animated = 1.0
    brightness: Animated = 0.0

    @field_validator(*_LIMITS)
    @classmethod
    def validate_controls(cls, value: Animated, info: ValidationInfo) -> Animated:
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        for number in values:
            _bounded(info.field_name, number)
        return value

    def sample(self, progress: float, *, width: int, height: int) -> NoiseSample:
        """Sample curves without advancing a random number generator."""
        check_canvas(width, height)

        def control(name: str) -> float:
            return _bounded(name, resolve(getattr(self, name), progress))

        return NoiseSample(
            self.seed,
            self.octaves,
            self.persistence,
            control("scale") * min(width, height),
            control("offset_x") * width,
            control("offset_y") * height,
            control("evolution"),
            control("contrast"),
            control("brightness"),
            self.kind == "turbulent_noise",
        )


class TurbulentNoise(FractalNoise):
    """Default a procedural reveal to absolute signed lattice noise."""

    kind: Literal["turbulent_noise"] = "turbulent_noise"
