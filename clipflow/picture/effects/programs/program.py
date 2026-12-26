"""Run effect stacks in their own frame windows and fit presets into them."""

import re
from typing import Any, Literal, Union

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from clipflow.core.contracts.animation import Effect, Rate
from clipflow.core.contracts.effects.effect_stack import EffectStack, OperationWindow, WindowedStack
from clipflow.core.contracts.effects.layer_effects import Opacity
from clipflow.core.contracts.effects.temporal import TemporalEffect
from clipflow.core.contracts.effects.warps import DisplacementEffect
from clipflow.picture.animation.animation_recipes import fit_interval, transfer
from clipflow.picture.rendering.raster.stack_cpu import apply_sample, mask_coverage


def render_windowed(
    layer: np.ndarray, stack: WindowedStack, frame: int, frames: int, *, maps=None
) -> np.ndarray:
    """Sample local curves and maps, mixing premultiplied results at each shutter pose."""
    height, width = layer.shape[:2]
    windows = {w.index: w for w in stack.windows}
    active = []
    for index, effect in enumerate(stack.effects):
        window = windows.get(index)
        if window and not window.active(frame, frames):
            continue
        start = window.start if window else 0
        count = ((window.end or frames) if window else frames) - start
        local = frame - start
        progress = local / count
        weight: Any = Opacity(value=window.mix).sample(progress) if window else 1.0
        if not weight:
            continue
        mask = None
        if window and window.mask:
            mask = window.mask.sample(progress, width=width, height=height)

        # Sample each operation with the same clock rules as an ordinary stack.
        single = EffectStack.model_construct(effects=(effect,), motion_blur=stack.motion_blur)
        poses = stack.motion_blur.sample_frames(local, frame_count=count)
        active.append((effect, single, progress, local, count, poses, weight, mask))
    if not active:
        return layer
    samples = len(active[0][5])
    total: Any = None
    for k in range(samples):
        image = layer
        for effect, single, progress, local, count, poses, weight, mask in active:
            if mask is not None:
                weight = weight * mask_coverage(mask, width, height)[..., None]
            (op,) = single.sample(
                progress, width=width, height=height, transform_progress=poses[k] / count, frame_count=count
            )
            result = apply_sample(image, op, frame=local, scope=id(effect), maps=maps, rgb_luma=True)
            image = result if np.isscalar(weight) and weight == 1 else (1 - weight) * image + weight * result
        if samples == 1:
            return image
        total = image if total is None else total + image
    return total / samples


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


def render_program(layer, program: EffectProgram, frame: int, *, maps=None, history=None):
    """Evaluate one fitted premultiplied RGBA frame without flattening its alpha.

    Animation steps process straight RGB within current coverage. Stack groups can
    change coverage. Pass a separate FrameHistory for each sequential render.
    Map readers belong to the caller and require resolved assets.
    """
    import numpy as np

    from clipflow.picture.rendering.animation_frames import apply_timed_effect
    from clipflow.picture.rendering.raster.stack_cpu import render_stack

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
                from clipflow.picture.rendering.raster.draw_temporal import temporal_frame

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


class EffectPreset(BaseModel):
    """Keep normalized curves and an authored frame clock without the source clip."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    version: Literal["clipflow.preset/1", "clipflow.preset/2"] = "clipflow.preset/1"
    name: str = Field(min_length=1, max_length=100, pattern=r"\S")
    program: EffectProgram

    @model_validator(mode="after")
    def self_contained(self) -> "EffectPreset":
        if not any(isinstance(s, (Effect, TemporalEffect)) or s.effects for s in self.program.steps):
            raise ValueError("An empty program cannot be a preset.")
        for step in self.program.steps:
            if isinstance(step, (Effect, TemporalEffect)):
                continue
            for op in step.effects:
                if not isinstance(op, DisplacementEffect) or not op.asset_path:
                    continue
                if self.version == "clipflow.preset/1":
                    raise ValueError("External maps require include_maps=True.")
                if not re.fullmatch(r"[0-9a-f]{64}\.(png|mp4|mov|mkv|avi|webm|m4v)", op.asset_path):
                    raise ValueError("Expected a digest-named preset map.")
        return self


def append_preset(
    target: EffectProgram, preset: EffectPreset, start: int, frames: int, prefix: str
) -> EffectProgram:
    """Append independent steps within [start, start + frames) on the destination clock."""
    if (
        type(start) is not int
        or type(frames) is not int
        or start < 0
        or frames < 1
        or start + frames > target.frames
    ):
        raise ValueError("Choose a nonempty interval inside the destination program.")
    steps = list(target.steps)
    duration = preset.program.frames
    for step in preset.program.steps:
        if isinstance(step, Effect):
            steps.extend(transfer((step,), duration, start, frames, prefix))
            continue
        if isinstance(step, TemporalEffect):
            left, right = fit_interval(step.start, step.end or duration, duration, frames, step.id)
            steps.append(
                TemporalEffect.model_validate(
                    {**step.model_dump(), "id": prefix + step.id, "start": start + left, "end": start + right}
                )
            )
            continue
        original = {w.index: w for w in getattr(step, "windows", ())}
        windows = []
        for j in range(len(step.effects)):
            w = original.get(j, OperationWindow(index=j))
            left, right = fit_interval(
                w.start, w.end or duration, duration, frames, f"stack:{len(steps)}:{j}"
            )
            windows.append(w.model_copy(update={"start": start + left, "end": start + right}))
        steps.append(WindowedStack(effects=step.effects, windows=tuple(windows), motion_blur=step.motion_blur))
    return EffectProgram(frames=target.frames, rate=target.rate, steps=tuple(steps))
