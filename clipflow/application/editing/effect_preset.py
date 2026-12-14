"""Fit a self-contained mixed recipe to a destination program."""

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.animation.model import Effect
from clipflow.animation.recipes import fit_interval, transfer
from clipflow.application.editing.effect_program import EffectProgram
from clipflow.contracts.effect_stack import DisplacementEffect
from clipflow.contracts.effect_window import OperationWindow, WindowedStack
from clipflow.contracts.temporal import TemporalEffect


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
        steps.append(WindowedStack(effects=step.effects, windows=windows, motion_blur=step.motion_blur))
    return EffectProgram(frames=target.frames, rate=target.rate, steps=steps)
