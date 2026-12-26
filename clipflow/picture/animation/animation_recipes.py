"""Expand reusable looks and movement into independently editable operations."""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from clipflow.core.contracts.animation import Effect


def _curve(*knots) -> dict:
    return {"keys": [{"at": t, "value": value,
                      **({"incoming": {"value": value}} if i else {}),
                      **({"outgoing": {"value": value}} if i + 1 < len(knots) else {})}
                     for i, (t, value) in enumerate(knots)]}


def _pulse(base: float, peak: float) -> dict:
    return _curve((0, base), (.5, peak), (1, base))


# Templates stay in ordinary parameter units. No adapter-specific filter text.
PRESETS: dict[str, list[dict[str, Any]]] = {
    "cold_noir": [
        {"id": "grade", "kind": "grade", "params": {"exposure": -.25, "contrast": 1.12, "saturation": .62}},
        {"id": "ink", "kind": "look", "gradient": ["#050B18", "#406174", "#D9F5FF"],
         "params": {"gradient_mix": .46}},
        {"id": "falloff", "kind": "vignette", "params": {"intensity": .37}},
    ],
    "impact": [
        {"id": "punch", "kind": "transform", "params": {"scale": _pulse(1, 1.16)}},
        {"id": "split", "kind": "rgb_split", "params": {"offset_x": _pulse(0, .006)}},
        {"id": "light", "kind": "bloom", "params": {"intensity": _pulse(.04, .53)}},
    ],
    "camera_hit": [
        {"id": "motion", "kind": "transform", "params": {
            "scale": _pulse(1, 1.085),
            "rotation_deg": _curve((0, 0), (.45, -.35), (.5, 1.2), (.62, -.7), (.77, .2), (1, 0)),
            "offset_x": _curve((0, 0), (.45, .008), (.5, -.02), (.65, .01), (1, 0)),
            "offset_y": _curve((0, 0), (.45, -.01), (.5, .015), (.7, -.006), (1, 0))}},
        {"id": "streak", "kind": "directional_blur", "params": {"length": _pulse(0, .012), "angle_deg": 25}},
    ],
    "soft_focus": [
        {"id": "depth", "kind": "blur", "params": {"sigma": _curve((0, .018), (.7, .004), (1, .004))},
         "mask": {"shape": "ellipse", "width": .51, "height": .68, "invert": True, "feather": .16}},
        {"id": "diffusion", "kind": "bloom", "params": {"intensity": .24, "radius": .035}},
    ],
    "analog": [
        {"id": "tone", "kind": "grade", "params": {"contrast": .9, "saturation": .78}},
        {"id": "fringe", "kind": "halation", "params": {"radius": .009, "intensity": .32}},
        {"id": "grain", "kind": "grain", "params": {"amount": .018}},
    ],
    "prism": [
        {"id": "cycle", "kind": "hue", "params": {"degrees": {"keys": [
            {"at": 0, "value": 0}, {"at": 1, "value": 360}]}}},
        {"id": "separation", "kind": "rgb_split", "params": {"offset_x": _pulse(0, .005)}},
    ],
    "one_frame_negative": [
        {"id": "negative", "kind": "invert", "start": 15, "end": 16},
    ],
}


def fit_interval(begin: int, end: int, duration: int, frames: int, label: str) -> tuple[int, int]:
    """Map validated frame boundaries, preserving single-frame events."""
    left = round(Fraction(begin * frames, duration))
    right = round(Fraction(end * frames, duration))
    if end - begin == 1:
        left = min(left, frames - 1)
        right = left + 1
    if not 0 <= left < right <= frames:
        raise ValueError(f"{label} collapses on the destination clock. Choose a longer window.")
    return left, right


def transfer(effects: tuple[Effect, ...], duration: int, start: int, frames: int, prefix: str) -> list[Effect]:
    """Fit windows once using exact rational rounding, retaining normalized curves."""
    if type(duration) is not int or duration <= 0 or type(start) is not int or start < 0:
        raise ValueError("Expected positive recipe duration and a nonnegative frame origin.")
    if type(frames) is not int or frames <= 0 or start + frames > 108000:
        raise ValueError("Choose a nonempty destination within the 108000-frame timeline.")
    result = []
    for effect in effects:
        end = effect.end or duration
        left, right = fit_interval(effect.start, end, duration, frames, effect.id)
        result.append(Effect.model_validate({**effect.model_dump(), "id": prefix + effect.id,
                                             "start": start + left, "end": start + right}))
    if len({e.id for e in result}) != len(result):
        raise ValueError("Recipe effect IDs must be unique.")
    return result


def expand(name: str, start: int, frames: int, prefix: str) -> list[Effect]:
    """Return the effects of a named preset fitted to a frame range.

    Raises:
        ValueError: If the preset does not exist.
    """
    if name not in PRESETS:
        raise ValueError(f"Choose from {sorted(PRESETS)}.")
    effects = tuple(Effect.model_validate(item) for item in PRESETS[name])
    return transfer(effects, 30, start, frames, prefix)
