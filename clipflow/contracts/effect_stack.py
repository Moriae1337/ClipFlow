"""Sample ordered layer operations without depending on a rendering engine."""

from typing import Annotated, Literal, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field

from clipflow.contracts.blur import Blur, BlurSample
from clipflow.contracts.effect_sampling import check_canvas, check_progress
from clipflow.contracts.layer_effects import MotionBlur, Opacity
from clipflow.contracts.mask import Mask, MaskSample
from clipflow.contracts.transform import Transform2D, TransformSample


class TransformEffect(Transform2D):
    kind: Literal["transform"] = "transform"


class MaskEffect(Mask):
    kind: Literal["mask"] = "mask"


class BlurEffect(Blur):
    kind: Literal["blur"] = "blur"


class OpacityEffect(Opacity):
    kind: Literal["opacity"] = "opacity"


Effect = Annotated[Union[TransformEffect, MaskEffect, BlurEffect, OpacityEffect], Field(discriminator="kind")]
LayerSample = Union[TransformSample, MaskSample, BlurSample, float]


class EffectStack(BaseModel):
    """Apply effects in order on a fixed canvas, preserving repeated operations.

    For motion blur, average the premultiplied results of complete passes over
    the same picture. Only transform progress varies between shutter samples.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    effects: Tuple[Effect, ...] = ()
    motion_blur: MotionBlur = MotionBlur()

    def sample(
        self, progress: float, *, width: int, height: int, transform_progress: Optional[float] = None
    ) -> Tuple[LayerSample, ...]:
        """Evaluate one pass, optionally at a separate normalized shutter position."""
        check_canvas(width, height)
        check_progress(progress)
        if transform_progress is not None:
            check_progress(transform_progress)
        result: list[LayerSample] = []
        for effect in self.effects:
            if isinstance(effect, OpacityEffect):
                result.append(effect.sample(progress))
            else:
                t = (
                    transform_progress
                    if isinstance(effect, TransformEffect) and transform_progress is not None
                    else progress
                )
                result.append(effect.sample(t, width=width, height=height))
        return tuple(result)
