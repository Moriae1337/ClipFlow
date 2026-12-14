"""Compose timed animation operations and layer stacks on a single frame clock."""

from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from clipflow.animation.model import Animation, Effect, Rate
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.effect_window import WindowedStack
from clipflow.contracts.temporal import TemporalEffect


class EffectProgram(BaseModel):
    """Order existing animation operations and stack groups over one fitted source."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    version: Literal["clipflow.effects/1"] = "clipflow.effects/1"
    frames: StrictInt = Field(gt=0, le=108000)
    rate: Rate = Rate()
    steps: tuple[Union[Effect, EffectStack, WindowedStack, TemporalEffect], ...] = Field(default=(), max_length=64)

    @model_validator(mode="after")
    def validate_clock(self) -> "EffectProgram":
        seen = set()
        for item in self.steps:
            if isinstance(item, (Effect, TemporalEffect)):
                if item.id in seen:
                    raise ValueError("Duplicate animation ID in program.")
                seen.add(item.id)
                if item.start >= self.frames or (item.end or self.frames) > self.frames:
                    raise ValueError(f"{item.id}: effect lies outside the program.")
            elif isinstance(item, WindowedStack):
                if any(w.start >= self.frames or (w.end or self.frames) > self.frames for w in item.windows):
                    raise ValueError("Stack operation window outside the program.")
        return self

    @classmethod
    def from_animation(cls, plan: Animation) -> "EffectProgram":
        """Reuse the effect timeline only. The caller supplies already trimmed frames."""
        return cls(frames=plan.frames, rate=plan.rate, steps=plan.effects)


def render_program(layer, program: EffectProgram, frame: int, *, maps=None, history=None):
    """Evaluate one fitted premultiplied RGBA frame without flattening its alpha.

    Animation steps process straight RGB within current coverage. Stack groups can
    change coverage. Pass a separate FrameHistory for each sequential render.
    Map readers belong to the caller and require resolved assets.
    """
    import numpy as np

    from clipflow.rendering.animation import apply_timed_effect
    from clipflow.rendering.stack_cpu import render_stack
    from clipflow.rendering.windowed_stack import render_windowed

    if type(frame) is not int or not 0 <= frame < program.frames:
        raise ValueError("Frame outside effect program.")
    if layer.dtype != np.float32 or layer.ndim != 3 or layer.shape[2] != 4 or not layer.size:
        raise ValueError("Expected a nonempty float32 RGBA layer.")
    image = layer
    for item in program.steps:
        if isinstance(item, WindowedStack):
            image = render_windowed(image, item, frame, program.frames, maps=maps)
            continue
        if isinstance(item, EffectStack):
            image = render_stack(image, item, frame, frame_count=program.frames, maps=maps, rgb_luma=True)
            continue
        if isinstance(item, TemporalEffect):
            if item.active(frame, program.frames):
                from clipflow.rendering.temporal import temporal_frame

                result = temporal_frame(image, item, frame, program.frames, history)
                if result is None:
                    break
                image = result
            continue
        row = item.sample(frame, program.frames)
        if not row or not row["mix"]:
            continue
        alpha = image[..., 3:]
        rgb = np.divide(image[..., :3], alpha, out=np.zeros_like(image[..., :3]), where=alpha > 0)
        processed = apply_timed_effect(rgb, item, row, frame)
        image = np.concatenate((processed * alpha, alpha), axis=2)
    return image
