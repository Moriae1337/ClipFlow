"""Define causal operations on the output-frame clock."""

from typing import Literal, Optional, cast

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

from clipflow.core.contracts.effects.effect_sampling import Animated, resolve
from clipflow.core.contracts.effects.lights import Control, check, strength
from clipflow.core.contracts.scalar_curve import ScalarCurve, key_values

_DELAY = Control(2, 1, 24, "frames")
_COUNT = Control(3, 1, 24, "copies")
_DECAY = Control(0.7, 0, 1, "gain per copy")
TEMPORAL_CONTROLS = {
    "pixel_motion_blur": {
        "shutter": Control(0.5, 0, 2, "frames"),
        "limit": Control(0.1, 0, 0.5, "fraction of short side"),
        "cut_threshold": Control(0.28, 0, 1, "mean absolute luma change"),
        "samples": Control(9, 2, 32, "samples"),
    },
    "echo": {"delay": _DELAY, "copies": _COUNT, "decay": _DECAY},
    "trails": {"delay": Control(1, 1, 24, "frames"), "copies": Control(6, 1, 24, "copies"), "decay": _DECAY},
    "posterize_time": {"hold": Control(4, 1, 600, "frames")},
    "strobe_light": {
        "period": Control(12, 1, 600, "frames"),
        "on": Control(1, 1, 600, "frames"),
        "phase": Control(0, 0, 599, "frames"),
        "intensity": Control(0.25, 0, 1),
    },
    "time_displacement": {
        "lag": Control(6, 0, 24, "frames"),
        "angle_deg": Control(0, -36000, 36000, "clockwise degrees"),
    },
}
FIXED = {"samples", "delay", "copies", "hold", "period", "on", "phase", "lag"}


class TemporalEffect(BaseModel):
    """Process current and earlier inputs to this step within [start, end)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    id: str = Field(pattern=r"^[A-Za-z][a-zA-Z0-9_-]{0,63}$")
    kind: Literal["echo", "trails", "posterize_time", "strobe_light", "time_displacement", "pixel_motion_blur"]
    start: StrictInt = Field(default=0, ge=0)
    end: Optional[StrictInt] = Field(default=None, gt=0)
    enabled: StrictBool = True
    mix: Animated = 1.0
    params: dict[str, Animated] = Field(default_factory=dict)
    tint: Optional[str] = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    field: Optional[Literal["linear", "luma"]] = None

    @model_validator(mode="after")
    def validate_time(self) -> "TemporalEffect":
        if self.end is not None and self.end <= self.start:
            raise ValueError("Empty temporal interval.")
        if self.tint is not None and self.kind != "strobe_light":
            raise ValueError("Only strobe_light takes tint.")
        if self.field is not None and self.kind != "time_displacement":
            raise ValueError("Only time_displacement takes field.")
        specs = TEMPORAL_CONTROLS[self.kind]
        if set(self.params) - set(specs):
            raise ValueError(f"Expected parameters from {sorted(specs)}.")
        for name, value in [("mix", self.mix), *self.params.items()]:
            if name in FIXED and (isinstance(value, ScalarCurve) or not float(value).is_integer()):
                raise ValueError(f"{name} requires a constant integer.")
            spec = strength if name == "mix" else specs[name]
            keys = key_values(value)
            for number in keys:
                check(name, number, spec)
        if self.kind in ("echo", "trails") and self.lookback() > 24:
            raise ValueError("delay times copies must not exceed 24 frames.")
        if self.kind == "strobe_light" and self.count("on") > self.count("period"):
            raise ValueError("Strobe on duration exceeds period.")
        return self

    def active(self, frame: int, frames: int) -> bool:
        return self.enabled and self.start <= frame < (self.end or frames)

    def count(self, name: str) -> int:
        value = self.params.get(name, TEMPORAL_CONTROLS[self.kind][name].default)
        return int(cast(float, value))  # `validate` allows only constant integers here.

    def value(self, name: str, progress: float) -> float:
        if name == "mix":
            return check(name, resolve(self.mix, progress), strength)
        spec = TEMPORAL_CONTROLS[self.kind][name]
        return check(name, resolve(self.params.get(name, spec.default), progress), spec)

    def lookback(self) -> int:
        """Return the maximum input age in frames."""
        if self.kind in ("echo", "trails"):
            return self.count("delay") * self.count("copies")
        if self.kind == "posterize_time":
            return self.count("hold") - 1
        if self.kind == "pixel_motion_blur":
            return 1
        if self.kind == "time_displacement":
            return self.count("lag")
        return 0

    def earliest(self, frame: int) -> int:
        """Return the first required input for one active output."""
        if self.kind == "posterize_time":
            return frame - (frame - self.start) % self.count("hold")
        return max(self.start, frame - self.lookback())

    def dependencies(self, frame: int) -> range:
        """List older inputs needed when reviewing this output in isolation."""
        first = self.earliest(frame)
        if self.kind == "posterize_time":
            return range(first, min(first + 1, frame))
        if self.kind in ("echo", "trails"):
            return range(frame - self.count("delay"), first - 1, -self.count("delay"))
        return range(first, frame)
