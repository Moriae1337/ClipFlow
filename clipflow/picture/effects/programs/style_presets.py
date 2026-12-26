"""Provide versioned, editable mixed-program recipes for raster effects."""

from hashlib import sha256

from clipflow.picture.effects.programs.program import EffectPreset


def _linear(start: float, end: float) -> dict:
    return {"keys": [{"at": 0, "value": start}, {"at": 1, "value": end}]}


def _jumps(values: tuple[float, ...]) -> dict:
    return {
        "keys": [
            {"at": i / (len(values) - 1), "value": v, "hold": i < len(values) - 1}
            for i, v in enumerate(values)
        ]
    }


def _glitch():
    return [
        {
            "effects": [
                dict(
                    kind="wave_warp",
                    shape="square",
                    direction_deg=90,
                    wavelength=0.34,
                    amplitude=_jumps((0.003, 0.06, -0.015, 0.085, -0.04, 0.02, 0)),
                    phase=_jumps((0, 0.28, 0.73, 0.1, 0.52, 0.06, 0)),
                ),
                dict(
                    kind="wave_warp",
                    shape="square",
                    direction_deg=90,
                    wavelength=0.055,
                    amplitude=0.009,
                    phase=_linear(0, 2),
                ),
                dict(
                    kind="rgb_split", params=dict(offset_x=_jumps((0, 0.018, 0.006, 0.026, -0.012, 0.004, 0)))
                ),
            ]
        },
        dict(id="blocks", kind="pixelate", params=dict(size=6), mix=0.22),
    ]


def _bad_tv():
    return [
        {
            "effects": [
                dict(
                    kind="wave_warp",
                    direction_deg=90,
                    wavelength=0.45,
                    amplitude=0.012,
                    phase=_linear(0, 1.5),
                ),
                dict(kind="rgb_split", params=dict(offset_x=0.006)),
                dict(kind="vignette", params=dict(intensity=0.55)),
                dict(kind="scanlines", period=6, phase=_linear(0, 2), intensity=0.55),
            ]
        },
        dict(id="static_noise", kind="grain", params=dict(amount=0.065, size=1.5), seed=65),
    ]


def _radial_glow():
    return [
        {"effects": [
            dict(kind="bloom", params=dict(threshold=0.55, softness=0.2, radius=0.035, intensity=0.55)),
            dict(kind="light_rays", length=0.5, intensity=3, threshold=0.65, tint="#FFD49A"),
        ]}
    ]


def _ghosting():
    return [
        dict(id="ghost", kind="echo", params=dict(copies=1, delay=5, decay=0.65)),
        {"effects": [dict(kind="chromatic_aberration", amount=0.012)]},
    ]


_RECIPES = {
    "builtin:digital_glitch": _glitch,
    "builtin:bad_tv": _bad_tv,
    "builtin:radial_glow": _radial_glow,
    "builtin:ghosting": _ghosting,
}


def builtin_payload(name: str) -> bytes:
    """Return the same immutable recipe bytes for discovery and revision checks."""
    if name not in _RECIPES:
        raise ValueError("Unknown built-in effect preset.")
    recipe = EffectPreset.model_validate(dict(
        name=name.split(":")[1], program=dict(frames=24, rate=dict(numerator=60), steps=_RECIPES[name]())
    ))
    return recipe.model_dump_json(exclude_none=True).encode()


def builtin_catalog() -> dict:
    """Expose revision tokens for apply_effect_preset without loading media."""
    return {key: sha256(builtin_payload(key)).hexdigest() for key in _RECIPES}
