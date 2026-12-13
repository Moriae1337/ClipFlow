"""Describe a portable, ordered effect stack on one presentation interval."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, model_validator

from clipflow.contracts.mask import Mask
from clipflow.contracts.mask_track import MaskReference
from clipflow.contracts.scalar_curve import ScalarCurve


@dataclass(frozen=True)
class Control:
    """Store scalar bounds in editorial units, independent of adapters."""

    default: float
    low: float
    high: float
    unit: str = "fraction"


strength = Control(1, 0, 1)
center = Control(.5, 0, 1)
angle = Control(0, -3600, 3600, "degrees clockwise")
radius = Control(.015, .0001, .25, "fraction of short side")
offset = Control(0, -4, 4, "fraction of axis")
light = {"radius": radius, "intensity": Control(.35, 0, 1)}
CONTROLS = {
    "opacity": {"value": strength},
    "transform": {"scale": Control(1, .001, 32, "ratio"), "rotation_deg": angle,
                  "offset_x": offset, "offset_y": offset, "anchor_x": center, "anchor_y": center},
    "blur": {"sigma": Control(.01, 0, .25, "fraction of short side")},
    "grade": {"exposure": Control(0, -3, 3, "EV"), "contrast": Control(1, 0, 2, "ratio"),
              "saturation": Control(1, 0, 2, "ratio")},
    "hue": {"degrees": Control(0, -3600, 3600, "degrees around HSV wheel")},
    "invert": {},
    "flash": {},
    "bloom": {**light, "threshold": Control(.46, 0, .999), "softness": Control(.18, .001, 1)},
    "glow": {**light, "hue": Control(0, 0, 360, "degrees"), "hue_radius": Control(7, 0, 180, "degrees"),
             "feather": Control(8, .01, 180, "degrees"), "min_chroma": Control(.18, 0, .999)},
    "vignette": {"center_x": center, "center_y": center, "intensity": Control(.45, 0, 1),
                 "radius": Control(.45, 0, 2, "half axis"), "feather": Control(.8, .001, 2, "half axis")},
    "grain": {"amount": Control(.025, 0, .25, "RGB standard deviation"),
              "size": Control(1, 1, 16, "output pixels")},
    "rgb_split": {"offset_x": Control(.004, -.25, .25, "fraction of width"),
                  "offset_y": Control(0, -.25, .25, "fraction of height")},
    "sharpen": {"radius": Control(.002, .0001, .05, "fraction of short side"),
                "amount": Control(.5, 0, 4, "ratio")},
    "pixelate": {"size": Control(12, 1, 1024, "output pixels")},
    "look": {"gradient_mix": Control(.65, 0, 1)},
    "selective": {"hue": Control(0, 0, 360, "degrees"), "radius": Control(8, 0, 180, "degrees"),
                  "feather": Control(8, .01, 180, "degrees"), "min_chroma": Control(.08, 0, .999),
                  "hue_shift": Control(0, -180, 180, "degrees"), "saturation": Control(1, 0, 2, "ratio"),
                  "lightness": Control(0, -1, 1, "HSL lightness offset")},
    "halation": {**light, "threshold": Control(.6, 0, .999), "softness": Control(.2, .001, 1)},
    "directional_blur": {"length": Control(.04, 0, .5, "fraction of short side"), "angle_deg": angle},
    "zoom_blur": {"amount": Control(.08, 0, .75, "radial scale change"), "center_x": center, "center_y": center},
    "posterize": {"levels": Control(6, 2, 256, "rounded levels per channel")},
}
TINTED = {"bloom", "glow", "flash", "halation"}
DEFAULT_GRADIENT = ("#081223", "#437C96", "#DBF8FF")


def catalog() -> dict:
    """Return machine-readable controls without exposing renderer types."""
    return {kind: {"params": {k: asdict(v) for k, v in fields.items()},
                   "options": ({"gradient": list(DEFAULT_GRADIENT), "curves": {}} if kind == "look" else
                               {"tint": "#FF541F" if kind == "halation" else "#FFFFFF"} if kind in TINTED else
                               {"seed": 43} if kind == "grain" else {})}
            for kind, fields in CONTROLS.items()}


def check(name: str, value: float, spec: Control) -> float:
    if not math.isfinite(value) or not spec.low - 1e-12 <= value <= spec.high + 1e-12:
        raise ValueError(f"{name} must stay within [{spec.low}, {spec.high}], received {value}.")
    return min(spec.high, max(spec.low, value))


def scalar(value, progress: float) -> float:
    return value.value_at(progress) if isinstance(value, ScalarCurve) else value


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class Rate(Record):
    """Specify output frames per second without truncating fractional rates."""

    numerator: StrictInt = Field(default=30, ge=1, le=1_000_000)
    denominator: StrictInt = Field(default=1, ge=1, le=1_000_000)

    @property
    def fps(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)


class Effect(Record):
    """Apply a named operation on [start, end) in clip output frames."""

    id: str = Field(pattern=r"^[A-Za-z][a-zA-Z0-9_-]{0,63}$")
    kind: str
    start: StrictInt = Field(default=0, ge=0)
    end: Optional[StrictInt] = Field(default=None, gt=0)
    enabled: StrictBool = True
    mix: Union[StrictFloat, ScalarCurve] = 1.0
    params: dict[str, Union[StrictFloat, ScalarCurve]] = Field(default_factory=dict)
    mask: Optional[Mask] = None
    mask_ref: Optional[MaskReference] = Field(default=None, exclude_if=lambda v: v is None)
    tint: Optional[str] = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    seed: Optional[StrictInt] = Field(default=None, ge=0, le=2147483647)
    gradient: Optional[tuple[str, ...]] = Field(default=None, min_length=2, max_length=8)
    curves: Optional[dict[str, tuple[tuple[StrictFloat, StrictFloat], ...]]] = None

    @model_validator(mode="after")
    def validate_operation(self) -> Effect:
        if self.kind not in CONTROLS:
            raise ValueError(f"Unknown effect {self.kind}. See animation_catalog.")
        if self.end is not None and self.end <= self.start:
            raise ValueError(f"{self.id}: empty effect interval.")
        if self.tint is not None and self.kind not in TINTED:
            raise ValueError("Tint is available for bloom, glow and flash.")
        if self.seed is not None and self.kind != "grain":
            raise ValueError("Seed is only available for grain.")
        if self.kind != "look" and (self.gradient is not None or self.curves is not None):
            raise ValueError("Only look supports a gradient or RGB curves.")
        if self.gradient and any(not re.fullmatch(r"#[0-9A-Fa-f]{6}", c) for c in self.gradient):
            raise ValueError("Expected #RRGGBB stops.")
        for channel, points in (self.curves or {}).items():
            if channel not in ("master", "red", "green", "blue") or not 2 <= len(points) <= 33:
                raise ValueError("Expected a supported curve channel and 2–33 points.")
            if points[0][0] != 0 or points[-1][0] != 1 or any(a[0] >= b[0] for a, b in zip(points, points[1:])):
                raise ValueError("Curve inputs must increase from 0 to 1.")
            if any(not 0 <= y <= 1 for _, y in points):
                raise ValueError("Curve outputs must be in [0,1].")
        specs = CONTROLS[self.kind]
        unknown = set(self.params) - set(specs)
        if unknown:
            raise ValueError(f"{self.id}: unknown parameters {sorted(unknown)}. Expected {sorted(specs)}.")
        for name, value in [("mix", self.mix), *self.params.items()]:
            spec = strength if name == "mix" else specs[name]
            samples = [k.value for k in value.keys] if isinstance(value, ScalarCurve) else [value]
            for sample in samples:
                check(f"{self.id}.{name}", sample, spec)
        return self

    def sample(self, frame: int, frames: int) -> Optional[dict]:
        """Resolve output frame values, rejecting out-of-bounds Bézier excursions."""
        end = self.end or frames
        if not self.enabled or not self.start <= frame < end:
            return None
        u = (frame - self.start) / (end - self.start)
        values = {name: check(f"{self.id}.{name}", scalar(self.params.get(name, spec.default), u), spec)
                  for name, spec in CONTROLS[self.kind].items()}
        return {"id": self.id, "kind": self.kind, "progress": u,
                "mix": check(f"{self.id}.mix", scalar(self.mix, u), strength), "params": values}


class Shot(Record):
    """Link a clip index to the half-open output interval after retiming."""

    index: StrictInt = Field(ge=0)
    start: StrictInt = Field(ge=0)
    end: StrictInt = Field(gt=0)


class CutReference(Record):
    """Keep the original montage accessible while editing a rendered base."""

    plan: str
    sha256: str = Field(pattern="^[0-9a-f]{64}$")
    music_start: StrictFloat = Field(ge=0)
    shots: tuple[Shot, ...]


class Animation(Record):
    """Versioned editable recipe for a constant-rate presentation of a video trim."""

    version: Literal["clipflow.animation/1"] = "clipflow.animation/1"
    video: str = Field(min_length=1)
    source_start: StrictFloat = Field(default=0, ge=0)
    frames: StrictInt = Field(gt=0, le=108000)
    rate: Rate = Rate()
    effects: tuple[Effect, ...] = Field(default=(), max_length=64)
    cut: Optional[CutReference] = None

    @model_validator(mode="after")
    def check_timing(self) -> Animation:
        if not 1 <= self.rate.fps <= 240:
            raise ValueError("Frame rate must be between 1 and 240.")
        if self.cut and (self.source_start or self.rate.denominator != 1):
            raise ValueError("Bound cuts use the full prepared video at its integer preview rate.")
        if len({e.id for e in self.effects}) != len(self.effects):
            raise ValueError("Effect IDs must be unique.")
        for effect in self.effects:
            if effect.start >= self.frames or (effect.end or self.frames) > self.frames:
                raise ValueError(f"{effect.id}: effect lies outside the clip.")
        return self

    def sample(self, frame: int) -> list[dict]:
        if type(frame) is not int or not 0 <= frame < self.frames:
            raise ValueError("Frame outside the clip.")
        return [row for effect in self.effects if (row := effect.sample(frame, self.frames)) is not None]
