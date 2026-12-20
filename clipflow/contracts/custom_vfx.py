"""Define the single-frame Python VFX contract independently of any renderer."""

from typing import TYPE_CHECKING, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    import numpy as np


class VFXContext(BaseModel):
    """Describe the output canvas and the effect's local, zero-based frame clock."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, allow_inf_nan=False)

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)
    frame: int = Field(ge=0)
    frame_count: int = Field(gt=0)

    @model_validator(mode="after")
    def check_frame(self):
        if self.frame >= self.frame_count:
            raise ValueError("Frame lies outside the effect window.")
        return self

    @property
    def progress(self) -> float:
        """Return the frame start as a fraction of the full window, in [0, 1)."""
        return self.frame / self.frame_count

    @property
    def duration_s(self) -> float:
        """Return the entire window length in seconds."""
        return self.frame_count / self.fps


class VFXParams(BaseModel):
    """Declare effect-specific controls as validated JSON fields with defaults."""

    model_config = ConfigDict(
        frozen=True, extra="forbid", strict=True, allow_inf_nan=False, validate_default=True
    )


_Params = TypeVar("_Params", bound=VFXParams, contravariant=True)


class RenderFrame(Protocol[_Params]):
    """Process one premultiplied float32 RGBA frame without mutating its inputs."""

    def __call__(self, frame: "np.ndarray", context: VFXContext, params: _Params, /) -> "np.ndarray":
        """Return the same shape and dtype. An identity operation may return the input."""
        ...


class GenerateOverlay(Protocol[_Params]):
    """Generate an independent layer on the local VFX clock without reading a shot."""

    def __call__(self, context: VFXContext, params: _Params, /) -> "np.ndarray":
        """Return deterministic premultiplied float32 RGBA of shape (height, width, 4)."""
        ...
