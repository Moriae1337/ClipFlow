"""Sample a tinted flash on the layer clock."""

from dataclasses import dataclass
from typing import Literal, Optional

from clipflow.core.contracts.effects.effect_sampling import Animated, Bounded, Color, check_canvas


@dataclass(frozen=True)
class LightSample:
    """Store flash strength and tint at one layer time."""

    mix: float
    tint: Optional[str]


class LightEffect(Bounded):
    """Mix the picture toward white or a tint."""

    kind: Literal["flash"] = "flash"
    mix: Animated = 1.0
    tint: Optional[Color] = None
    limits = {"mix": (0, 1)}

    def sample(self, progress: float, *, width: int, height: int) -> LightSample:
        """Sample flash strength on the layer clock."""
        check_canvas(width, height)
        return LightSample(self.at("mix", progress), self.tint)
