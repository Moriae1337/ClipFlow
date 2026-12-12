"""Sample editable layer opacity and transform motion independently of the renderer."""

from typing import Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, field_validator

from clipflow.contracts.scalar_curve import ScalarCurve


class Opacity(BaseModel):
    """Multiply a layer's existing alpha by a constant or animated fraction."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    value: Union[StrictFloat, ScalarCurve] = 1.0

    @field_validator("value")
    @classmethod
    def check_values(cls, value: Union[float, ScalarCurve]) -> Union[float, ScalarCurve]:
        """Require valid opacity at each key."""
        values = (key.value for key in value.keys) if isinstance(value, ScalarCurve) else (value,)
        if any(not 0 <= v <= 1 for v in values):
            raise ValueError("Opacity must be between 0 and 1.")
        return value

    def sample(self, progress: float) -> float:
        """Return the multiplier at normalized progress, rejecting Bézier overshoot."""
        if type(progress) not in (int, float) or not 0 <= progress <= 1:
            raise ValueError("Progress must be a finite number from 0 to 1.")
        alpha = self.value.value_at(progress) if isinstance(self.value, ScalarCurve) else self.value
        # A cubic that lies on the upper boundary can round just above one.
        if not 0 <= alpha <= 1 + 1e-15:
            raise ValueError("Sampled opacity must be between 0 and 1.")
        return min(1.0, alpha)


class MotionBlur(BaseModel):
    """Specify equal-weight transform samples within one continuous shot segment."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    samples: int = Field(default=1, ge=1, le=16)
    shutter_degrees: float = Field(default=180.0, ge=0, le=360)

    def sample_frames(self, frame: int, *, frame_count: int) -> Tuple[float, ...]:
        """Center the shutter on the frame, shifting it forward at the segment start.

        :param frame: Zero-based local output frame in this segment.
        :returns: Fractional output positions in [0, frame_count) for transform evaluation.
        """
        if type(frame) is not int or type(frame_count) is not int or not 0 <= frame < frame_count:
            raise ValueError("Frame must be inside a positive integer frame budget.")
        if self.samples == 1 or self.shutter_degrees == 0:
            return (float(frame),)

        step = self.shutter_degrees / (360 * self.samples)
        first = max(0.0, frame - (self.samples - 1) * step / 2)
        return tuple(first + i * step for i in range(self.samples))
