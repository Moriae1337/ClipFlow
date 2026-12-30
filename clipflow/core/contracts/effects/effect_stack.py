"""Sample ordered layer operations without depending on a rendering engine."""

from dataclasses import dataclass
from typing import Annotated, Callable, Literal, Optional, Tuple, Union

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PrivateAttr,
)

from clipflow.core.contracts.effects.blur import (
    AberrationSample,
    BlurEffect,
    BlurSample,
    ChromaticAberrationEffect,
    DirectionalBlurEffect,
    DirectionalBlurSample,
    ZoomBlurEffect,
    ZoomBlurSample,
)
from clipflow.core.contracts.effects.compositing import MotionBlur, Opacity
from clipflow.core.contracts.effects.effect_sampling import check_canvas
from clipflow.core.contracts.effects.lights import LightEffect, LightSample
from clipflow.core.contracts.effects.pixel_code import PixelEffect, PixelSample
from clipflow.core.contracts.effects.transform import (
    CameraShakeEffect,
    MotionTileEffect,
    MotionTileSample,
    TransformEffect,
    TransformSample,
)
from clipflow.core.contracts.mask import Mask, MaskSample
from clipflow.core.contracts.scalar_curve import check_progress


class MaskEffect(Mask):
    kind: Literal["mask"] = "mask"


class OpacityEffect(Opacity):
    kind: Literal["opacity"] = "opacity"


class PythonEffect(BaseModel):
    """Reference a saved single-frame effect by immutable library revision."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    kind: Literal["python"]
    id: str = Field(pattern=r"^python:[0-9a-f]{64}$")
    params: dict[str, JsonValue] = Field(default_factory=dict)
    _render: Callable | None = PrivateAttr(default=None)


@dataclass(frozen=True)
class PythonSample:
    effect: PythonEffect
    frame_count: int


PlainEffect = Union[
    PythonEffect,
    TransformEffect, MotionTileEffect, CameraShakeEffect, MaskEffect, BlurEffect,
    DirectionalBlurEffect, ZoomBlurEffect, ChromaticAberrationEffect,
    LightEffect, OpacityEffect, PixelEffect,
]
Effect = Annotated[PlainEffect, Field(discriminator="kind")]
LayerSample = Union[
    TransformSample, MotionTileSample, MaskSample, BlurSample, DirectionalBlurSample, ZoomBlurSample,
    AberrationSample, PythonSample, PixelSample, LightSample, float,
]


def _sample_effect(
    effect: PlainEffect, progress: float, width: int, height: int, transform_progress: Optional[float],
    frame_count: int | None = None,
) -> LayerSample:
    """Sample only geometric motion on the shutter clock."""
    if isinstance(effect, PythonEffect):
        if not frame_count:
            raise ValueError("Python effects require a frame count.")
        return PythonSample(effect, frame_count)
    if isinstance(effect, OpacityEffect):
        return effect.sample(progress)
    if isinstance(effect, (TransformEffect, MotionTileEffect, CameraShakeEffect)) and transform_progress is not None:
        progress = transform_progress
    return effect.sample(progress, width=width, height=height)


class EffectStack(BaseModel):
    """Apply effects in order on a fixed canvas, preserving repeated operations.

    For motion blur, average the premultiplied results of complete passes over
    the same picture. Only transform progress varies between shutter samples.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    effects: Tuple[Effect, ...] = ()
    motion_blur: MotionBlur = MotionBlur()

    def sample(
        self, progress: float, *, width: int, height: int, transform_progress: Optional[float] = None,
        frame_count: Optional[int] = None,
    ) -> Tuple[LayerSample, ...]:
        """Evaluate one pass, optionally at a separate normalized shutter position."""
        check_canvas(width, height)
        check_progress(progress)
        if transform_progress is not None:
            check_progress(transform_progress)
        return tuple(
            _sample_effect(effect, progress, width, height, transform_progress, frame_count)
            for effect in self.effects
        )
