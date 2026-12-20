"""Describe visual effects across existing JSON formats without loading media backends."""

from dataclasses import asdict
from typing import get_args

from clipflow.animation.interchange import compatibility
from clipflow.animation.model import catalog
from clipflow.application.editing.recipe_registry import recipe_catalog
from clipflow.application.editing.style_presets import builtin_catalog
from clipflow.contracts.effect_stack import EffectStack
from clipflow.contracts.generators import GENERATOR_CONTROLS
from clipflow.contracts.lens_flare import FLARE_CONTROLS
from clipflow.contracts.light_controls import LIGHT_CONTROLS
from clipflow.contracts.light_leaks import LEAK_CONTROLS
from clipflow.contracts.light_rays import RAY_CONTROLS
from clipflow.contracts.light_sweep import SWEEP_CONTROLS
from clipflow.contracts.stylization import STYLE_CONTROLS
from clipflow.contracts.surfaces import SURFACE_CONTROLS, SURFACE_TYPES, SlideMode
from clipflow.contracts.temporal import FIXED, TEMPORAL_CONTROLS
from clipflow.contracts.wipes import WIPE_CONTROLS, WIPE_TYPES

_DIRECT_CONTROLS = {
    **GENERATOR_CONTROLS,
    **STYLE_CONTROLS,
    "lens_flare": FLARE_CONTROLS,
    "light_leaks": LEAK_CONTROLS,
    "light_rays": RAY_CONTROLS,
    "light_sweep": SWEEP_CONTROLS,
}

_NOTES = {
    "effect_graph": (
        "1–32 ordered nodes, last is output. Apply: id, kind=apply, source=input or earlier ID, "
        "effect=one stack operation. Merge: id, kind=merge, background, foreground, blend_mode "
        "(normal by default), opacity (animated 0–1, default 1). No nesting or external maps. "
        "Optional controllers map names to numbers or scalar curves. Each link sets one node parameter "
        "to offset (default 0) + scale (default 1) times its controller. Targets include direct animated "
        "fields, params.* for lights, transform.* for motion_tile and opacity for merge. "
        "Optional link.expression uses up to 32 postfix tokens before scale and offset: numbers, "
        "x (controller), t (normalized target progress), + - * min max sin_turns. Example: ['x','x','*']. "
        "Unary {op:noise, seed:0, channel:0} samples smooth signed noise at the preceding position. "
        "Seed 0–4294967295, channel 0–2, both default to zero. Multiply by x for wiggle. "
        "Optional link.offset_frames (integer, default 0) delays x and t in local frames. Negative "
        "advances. Hold edge samples outside the window. Leave room for delayed tails. "
        "Check visual_recipe timing_warnings for cropped motion, changed edges and sampling risks."
    ),
    "turbulent_noise": "Fold each signed fractal octave before summing. Also usable as a wipe.",
    "chromatic_aberration": (
        "Signed radial sampling offset as a fraction of distance from center (-0.25 to 0.25). "
        "Positive samples red inward and blue outward. Center coordinates use fractions of each axis (0–1)."
    ),
    "blur": "Animation defaults to .01 short sides, stack to 0. Preserve explicit sigma. Kernels differ.",
    "transform": "Animation bounds are narrower. Anchor precision may differ.",
    "opacity": "Animation fades RGB toward black. Stack multiplies coverage and premultiplied channels.",
    "sharpen": "Animation clips after each operation. Layer stacks retain extended range.",
    "mask": "Stack masks multiply coverage. Animation masks select an individual operation.",
}


def unified_catalog(animation=None, writers=None) -> dict:
    """Join live declarations while keeping defaults and writer capabilities format-specific."""
    animation = catalog() if animation is None else animation
    writers = compatibility() if writers is None else writers
    schema = EffectStack.model_json_schema()
    mapping = schema["properties"]["effects"]["items"]["discriminator"]["mapping"]
    entries = {}
    for kind in sorted(set(animation) | set(mapping)):
        row = {}
        if kind in animation:
            row["animation"] = {**animation[kind], "writers": writers[kind]}
        if kind in mapping:
            model = mapping[kind].split("/")[-1]
            spec = schema["$defs"][model]
            fields = spec["properties"]
            stack = {
                "model": model,
                "fields": [key for key in fields if key != "kind"],
                "defaults": {
                    key: field["default"]
                    for key, field in fields.items()
                    if key != "kind" and "default" in field
                },
                "required": [key for key in spec.get("required", []) if key != "kind"],
                "curves": [
                    key
                    for key, field in fields.items()
                    if any(item.get("$ref") == "#/$defs/ScalarCurve" for item in field.get("anyOf", []))
                ],
            }
            if kind in _DIRECT_CONTROLS:
                controls = _DIRECT_CONTROLS[kind]
                stack["controls"] = {name: asdict(spec) for name, spec in controls.items()}
            if kind in LIGHT_CONTROLS:
                stack["params"] = animation[kind]["params"]
                stack["defaults"].update(animation[kind]["options"])
                if "tint" not in animation[kind]["options"]:
                    stack["fields"].remove("tint")
                    stack["defaults"].pop("tint", None)
            row["stack"] = stack
        if kind in _NOTES:
            row["note"] = _NOTES[kind]
        entries[kind] = row
    return {
        "effects": entries,
        "temporal": {
            kind: {
                "params": {name: asdict(spec) for name, spec in specs.items()},
                "curves": ["mix", *sorted(set(specs) - FIXED)],
            }
            for kind, specs in TEMPORAL_CONTROLS.items()
        },
        "transition_post": {
            "modes": ["cut", "over"],
            "field": "post",
            "clock": "EffectStack on the combined frame, local frame / duration_frames.",
            "camera_shake": "Optional uint32 seed selects smooth noise. Cycles count knot intervals.",
            "native_export": "unsupported",
        },
        "transition_over": {
            "surface": {
                "kinds": {
                    model.model_fields["kind"].default: model().model_dump(mode="json", exclude_none=True)
                    for model in SURFACE_TYPES
                },
                "slide": {
                    "modes": list(get_args(SlideMode)),
                    "strips": "Only for strips mode, integer 2–128, default 6, capped to cross-axis pixels.",
                    "travel": "Whole pixels left (x) or up (y). Reverse mirrors the travel axis.",
                },
                "controls": {name: asdict(spec) for name, spec in SURFACE_CONTROLS.items()},
                "completion": "Optional normalized visible-frame curve, like wipe. In over mode apply surface before matte, wipe, light wrap and blending.",
                "native_export": "unsupported",
            },
            "wipe": {
                "kinds": {
                    model.model_fields["kind"].default: model().model_dump(mode="json", exclude_none=True)
                    for model in WIPE_TYPES
                },
                "controls": {name: asdict(spec) for name, spec in WIPE_CONTROLS.items()},
                "completion": "Optional scalar curve from 0 to 1 across visible frames. One frame selects incoming.",
                "native_export": "unsupported",
            },
            "light_wrap": {
                "radius": "0–0.25 short sides, default 0.03",
                "intensity": "0–4, default 1",
                "curves": ["radius", "intensity"],
                "native_export": "unsupported",
            }
        },
        "builtin_presets": builtin_catalog(),
        "recipes": recipe_catalog(),
        "animation": "Use create_animation or animate_cut. Writer modes cover defaults only. Run check_animation.",
        "stack": "Use render_time_map. See its input schema for nested controls and validation. Curves lists direct scalar fields only.",
        "stack_writers": dict.fromkeys(("after_effects", "fusion", "capcut"), "unsupported"),
        "clock": "Frame start on [start,end) for Animation or the enclosing clip or transition for stacks.",
    }
