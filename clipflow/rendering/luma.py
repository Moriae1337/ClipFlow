"""Limit a grade by the original BT.709 luma."""
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LumaMask(BaseModel):
    """Keep full correction from low to high and fade outside by feather."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    low: float = Field(ge=0, le=1)
    high: float = Field(ge=0, le=1)
    feather: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def check_range(self) -> "LumaMask":
        """Reject inverted ranges."""
        if self.low > self.high:
            raise ValueError("Expected low <= high")
        return self

    def weights(self, source: np.ndarray) -> np.ndarray:
        """Return one blend weight per original RGB triplet."""
        y = source @ np.array([0.2126, 0.7152, 0.0722])
        distance = np.maximum(self.low - y, y - self.high)
        t = np.clip(1 - distance / self.feather, 0, 1)
        return (t * t * (3 - 2 * t))[:, None]
