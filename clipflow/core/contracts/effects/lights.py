"""Light looks on a normalized canvas: glows, sweeps, rays, leaks and flares."""

from dataclasses import dataclass
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from clipflow.core.contracts.effects.effect_sampling import Animated, Bounded, check_canvas, resolve, within
from clipflow.core.contracts.effects.fractal_noise import NoiseSample
from clipflow.core.contracts.scalar_curve import key_values


@dataclass(frozen=True)
class Control:
    """Store scalar bounds in editorial units, independent of adapters."""

    default: float
    low: float
    high: float
    unit: str = "fraction"


strength = Control(1, 0, 1)
center = Control(0.5, 0, 1)
radius = Control(0.015, 0.0001, 0.25, "fraction of short side")
light = {"radius": radius, "intensity": Control(0.35, 0, 1)}
LIGHT_CONTROLS = {
    "flash": {},
    "bloom": {**light, "threshold": Control(0.46, 0, 0.999), "softness": Control(0.18, 0.001, 1)},
    "glow": {
        **light,
        "hue": Control(0, 0, 360, "degrees"),
        "hue_radius": Control(7, 0, 180, "degrees"),
        "feather": Control(8, 0.01, 180, "degrees"),
        "min_chroma": Control(0.18, 0, 0.999),
    },
    "vignette": {
        "center_x": center,
        "center_y": center,
        "intensity": Control(0.45, 0, 1),
        "radius": Control(0.45, 0, 2, "half axis"),
        "feather": Control(0.8, 0.001, 2, "half axis"),
    },
    "rgb_split": {
        "offset_x": Control(0.004, -0.25, 0.25, "fraction of width"),
        "offset_y": Control(0, -0.25, 0.25, "fraction of height"),
    },
    "halation": {**light, "threshold": Control(0.6, 0, 0.999), "softness": Control(0.2, 0.001, 1)},
}
TINTED = {"bloom", "glow", "flash", "halation"}


def check(name: str, value: float, spec: Control) -> float:
    """Clamp a value to a control's bounds, rejecting it past rounding error."""
    return within(name, value, spec.low, spec.high)


def bounds(controls: dict[str, Control]) -> dict[str, tuple[float, float]]:
    """Give the lowest and highest value of each control."""
    return {name: (spec.low, spec.high) for name, spec in controls.items()}


LightKind = Literal["flash", "bloom", "glow", "vignette", "halation", "rgb_split"]


@dataclass(frozen=True)
class LightSample:
    """Store normalized editorial parameters at one layer time."""

    kind: LightKind
    params: dict[str, float]
    mix: float
    tint: Optional[str]


class LightEffect(BaseModel):
    """Use Animation Engine parameter names with the enclosing layer clock."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    kind: LightKind
    params: dict[str, Animated] = Field(default_factory=dict)
    mix: Animated = 1.0
    tint: Optional[str] = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")

    @model_validator(mode="after")
    def validate_controls(self) -> "LightEffect":
        specs = LIGHT_CONTROLS[self.kind]
        if self.tint is not None and self.kind not in TINTED:
            raise ValueError(f"{self.kind} does not support tint.")
        unknown = set(self.params) - set(specs)
        if unknown:
            raise ValueError(f"Unknown {self.kind} parameters: {sorted(unknown)}.")
        for name, value in [("mix", self.mix), *self.params.items()]:
            spec = strength if name == "mix" else specs[name]
            keys = key_values(value)
            for number in keys:
                check(f"{self.kind}.{name}", number, spec)
        return self

    def sample(self, progress: float, *, width: int, height: int) -> LightSample:
        """Resolve defaults and reject Bézier excursions on the sampled frame."""
        check_canvas(width, height)
        params = {
            name: check(f"{self.kind}.{name}", resolve(self.params.get(name, spec.default), progress), spec)
            for name, spec in LIGHT_CONTROLS[self.kind].items()
        }
        mix = check(f"{self.kind}.mix", resolve(self.mix, progress), strength)
        return LightSample(self.kind, params, mix, self.tint)


SWEEP_CONTROLS = {
    "position": Control(0.5, -1, 2, "fraction of projected canvas"),
    "angle_deg": Control(0, -36000, 36000, "clockwise degrees of travel"),
    "width": Control(0.2, 0, 2, "fraction of short side"),
    "softness": Control(1, 0, 1, "fraction of half-width"),
    "intensity": Control(0.6, 0, 1, "screen strength"),
}


@dataclass(frozen=True)
class SweepSample:
    """Light sweep settings on one frame."""

    position: float
    angle_deg: float
    width_px: float
    softness: float
    intensity: float
    tint: str


class LightSweepEffect(Bounded):
    """Animate a tinted band by keying position along the chosen normal."""

    kind: Literal["light_sweep"] = "light_sweep"
    position: Animated = SWEEP_CONTROLS["position"].default
    angle_deg: Animated = SWEEP_CONTROLS["angle_deg"].default
    width: Animated = SWEEP_CONTROLS["width"].default
    softness: Animated = SWEEP_CONTROLS["softness"].default
    intensity: Animated = SWEEP_CONTROLS["intensity"].default
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    limits = bounds(SWEEP_CONTROLS)

    def sample(self, progress: float, *, width: int, height: int) -> SweepSample:
        """Resolve the full band width in output pixels on the local clock."""
        check_canvas(width, height)
        return SweepSample(
            self.at("position", progress),
            self.at("angle_deg", progress),
            self.at("width", progress) * min(width, height),
            self.at("softness", progress),
            self.at("intensity", progress),
            self.tint,
        )


RAY_CONTROLS = {
    "center_x": center,
    "center_y": center,
    "length": Control(0.45, 0, 1, "fraction of radius"),
    "threshold": Control(0.65, 0, 0.999, "encoded Rec.709 luma"),
    "intensity": Control(1, 0, 8, "gain"),
    "decay": Control(2, 0, 10, "exponential falloff"),
}


@dataclass(frozen=True)
class RaySample:
    """Light ray settings on one frame; the source is in pixels."""

    x_px: float
    y_px: float
    length: float
    threshold: float
    intensity: float
    decay: float
    tint: str


class LightRaysEffect(Bounded):
    """Cast tinted rays outward from bright details relative to an animated origin."""

    kind: Literal["light_rays"] = "light_rays"
    center_x: Animated = center.default
    center_y: Animated = center.default
    length: Animated = RAY_CONTROLS["length"].default
    threshold: Animated = RAY_CONTROLS["threshold"].default
    intensity: Animated = RAY_CONTROLS["intensity"].default
    decay: Animated = RAY_CONTROLS["decay"].default
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    limits = bounds(RAY_CONTROLS)

    def sample(self, progress: float, *, width: int, height: int) -> RaySample:
        """Sample normalized controls and reject out-of-range curve excursions."""
        check_canvas(width, height)
        return RaySample(
            self.at("center_x", progress) * width - 0.5,
            self.at("center_y", progress) * height - 0.5,
            self.at("length", progress),
            self.at("threshold", progress),
            self.at("intensity", progress),
            self.at("decay", progress),
            self.tint,
        )


LEAK_CONTROLS = {
    "angle_deg": Control(0, -36000, 36000, "clockwise degrees inward"),
    "reach": Control(0.5, 0, 2, "fraction of projected canvas"),
    "softness": Control(1, 0, 1, "fraction of reach"),
    "intensity": Control(1, 0, 8, "gain"),
    "texture": Control(0.65, 0, 1, "boundary variation"),
    "scale": Control(0.6, 0.005, 8, "fraction of short side"),
    "evolution": Control(0, -10000, 10000, "noise coordinate"),
}


@dataclass(frozen=True)
class LeakSample:
    """Light leak settings on one frame."""

    angle_deg: float
    reach: float
    softness: float
    intensity: float
    texture: float
    noise: NoiseSample
    tint: str
    edge_tint: str


class LightLeaksEffect(Bounded):
    """Animate a two-color edge exposure using deterministic fractal noise."""

    kind: Literal["light_leaks"] = "light_leaks"
    angle_deg: Animated = LEAK_CONTROLS["angle_deg"].default
    reach: Animated = LEAK_CONTROLS["reach"].default
    softness: Animated = LEAK_CONTROLS["softness"].default
    intensity: Animated = LEAK_CONTROLS["intensity"].default
    texture: Animated = LEAK_CONTROLS["texture"].default
    scale: Animated = LEAK_CONTROLS["scale"].default
    evolution: Animated = LEAK_CONTROLS["evolution"].default
    seed: int = Field(default=0, strict=True, ge=0, le=4294967295)
    tint: str = Field(default="#FF3814", pattern=r"^#[0-9a-fA-F]{6}$")
    edge_tint: str = Field(default="#FFDB81", pattern=r"^#[0-9a-fA-F]{6}$")
    limits = bounds(LEAK_CONTROLS)

    def sample(self, progress: float, *, width: int, height: int) -> LeakSample:
        """Resolve local curves and convert the noise scale to pixels."""
        check_canvas(width, height)

        noise = NoiseSample(
            seed=self.seed,
            octaves=3,
            persistence=0.45,
            scale_px=self.at("scale", progress) * min(width, height),
            x_px=0,
            y_px=0,
            evolution=self.at("evolution", progress),
            contrast=1,
            brightness=0,
        )
        return LeakSample(
            self.at("angle_deg", progress),
            self.at("reach", progress),
            self.at("softness", progress),
            self.at("intensity", progress),
            self.at("texture", progress),
            noise,
            self.tint,
            self.edge_tint,
        )


FLARE_CONTROLS = {
    "center_x": Control(0.5, -1, 2, "fraction of width"),
    "center_y": Control(0.5, -1, 2, "fraction of height"),
    "radius": Control(0.18, 0, 2, "fraction of short side"),
    "intensity": Control(1, 0, 8, "gain"),
    "core": Control(1, 0, 4, "gain"),
    "halo": Control(0.35, 0, 4, "gain"),
    "ghost": Control(0.18, 0, 4, "gain"),
    "ghost_distance": Control(1, 0, 3, "multiple of source distance from canvas center"),
    "streak": Control(0.5, 0, 4, "gain"),
    "streak_length": Control(0.5, 0, 3, "fraction of width"),
}


@dataclass(frozen=True)
class FlareSample:
    """Lens flare settings on one frame; the source is in pixels."""

    x_px: float
    y_px: float
    radius_px: float
    intensity: float
    core: float
    halo: float
    ghost: float
    ghost_distance: float
    streak: float
    length_px: float
    tint: str


class LensFlareEffect(Bounded):
    """Animate a light source and independently scale its optical components."""

    kind: Literal["lens_flare"] = "lens_flare"
    center_x: Animated = FLARE_CONTROLS["center_x"].default
    center_y: Animated = FLARE_CONTROLS["center_y"].default
    radius: Animated = FLARE_CONTROLS["radius"].default
    intensity: Animated = FLARE_CONTROLS["intensity"].default
    core: Animated = FLARE_CONTROLS["core"].default
    halo: Animated = FLARE_CONTROLS["halo"].default
    ghost: Animated = FLARE_CONTROLS["ghost"].default
    ghost_distance: Animated = FLARE_CONTROLS["ghost_distance"].default
    streak: Animated = FLARE_CONTROLS["streak"].default
    streak_length: Animated = FLARE_CONTROLS["streak_length"].default
    tint: str = Field(default="#FFFFFF", pattern=r"^#[0-9a-fA-F]{6}$")
    limits = bounds(FLARE_CONTROLS)

    def sample(self, progress: float, *, width: int, height: int) -> FlareSample:
        """Resolve normalized controls on the local clock and reject curve excursions."""
        check_canvas(width, height)
        return FlareSample(
            self.at("center_x", progress) * width - 0.5,
            self.at("center_y", progress) * height - 0.5,
            self.at("radius", progress) * min(width, height),
            self.at("intensity", progress),
            self.at("core", progress),
            self.at("halo", progress),
            self.at("ghost", progress),
            self.at("ghost_distance", progress),
            self.at("streak", progress),
            self.at("streak_length", progress) * width,
            self.tint,
        )
