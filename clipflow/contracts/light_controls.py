"""Share scalar specifications across animation and layer plans."""

import math
from dataclasses import dataclass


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
    if not math.isfinite(value) or not spec.low - 1e-12 <= value <= spec.high + 1e-12:
        raise ValueError(f"{name} must stay within [{spec.low}, {spec.high}], received {value}.")
    return min(spec.high, max(spec.low, value))
