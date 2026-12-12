"""Describe an editable spatial Gaussian blur on a canvas."""

from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, field_validator

from clipflow.contracts.effect_sampling import Animated, check_canvas, nonnegative_keys, resolve


@dataclass(frozen=True)
class BlurSample:
    """Give Gaussian standard deviations in pixels along two perpendicular axes."""

    sigma_px: float
    perpendicular_px: float
    angle_deg: float


class Blur(BaseModel):
    """Blur premultiplied color and alpha together.

    Sigma is a fraction of the shorter canvas side. The perpendicular ratio
    ranges from directional (0) to circular (1). Degrees rotate clockwise from +x.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    sigma: Animated = 0.0
    perpendicular_ratio: float = Field(default=1.0, strict=True, ge=0, le=1)
    angle_deg: Animated = 0.0

    _length = field_validator("sigma")(nonnegative_keys)

    def sample(self, progress: float, *, width: int, height: int) -> BlurSample:
        """Evaluate at normalized progress, rejecting negative Bézier excursions."""
        check_canvas(width, height)
        sigma = resolve(self.sigma, progress, min(width, height))
        if sigma < 0:
            raise ValueError("Sampled sigma must be nonnegative.")
        return BlurSample(sigma, sigma * self.perpendicular_ratio, resolve(self.angle_deg, progress))
