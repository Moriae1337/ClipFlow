"""Describe a portable, deterministic grayscale field in canvas coordinates."""

from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from clipflow.core.contracts.effects.effect_sampling import Animated, Bounded, check_canvas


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


class FractalNoise(Bounded):
    """Generate grayscale value noise with independently animated spatial and temporal controls."""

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
    limits = {
        "scale": (0.005, 8.0),
        "offset_x": (-1000, 1000),
        "offset_y": (-1000, 1000),
        "evolution": (-10000, 10000),
        "contrast": (0, 32),
        "brightness": (-1, 1),
    }

    def sample(self, progress: float, *, width: int, height: int) -> NoiseSample:
        """Sample curves without advancing a random number generator."""
        check_canvas(width, height)
        return NoiseSample(
            self.seed,
            self.octaves,
            self.persistence,
            self.at("scale", progress) * min(width, height),
            self.at("offset_x", progress) * width,
            self.at("offset_y", progress) * height,
            self.at("evolution", progress),
            self.at("contrast", progress),
            self.at("brightness", progress),
            self.kind == "turbulent_noise",
        )


class TurbulentNoise(FractalNoise):
    """Default a procedural reveal to absolute signed lattice noise."""

    kind: Literal["turbulent_noise"] = "turbulent_noise"
