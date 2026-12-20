"""Route compact actions to validated local handlers."""

import re
from contextlib import asynccontextmanager

from clipflow.interfaces.mcp.operations import create_operations

# Only these operations can be addressed by compact action names.
ACTIONS = {
    "inspect_scene": {"lines": "find_lines", "streams": "select_source_audio", "speakers": "review_speakers",
                      "reel": "review_reel"},
    "inspect_music": {"cues": "music_cues"},
    "design_graphics": {
        "render": "render_graphics", "preview": "preview_graphics", "inspect": "inspect_graphics_source",
        "revise": "rerender_graphics", "open": "open_blender_session", "step": "blender_session_step",
        "close": "close_blender_session", "scene": "inspect_blender_scene", "edit": "edit_blender_scene",
        "fonts": "list_fonts", "measure": "measure_text", "font_preview": "preview_fonts",
        "text_check": "text_preflight", "text": "render_typography", "catalog": "animation_catalog",
        "recipe": "animation_recipe", "animate": "create_animation", "import": "import_animation",
        "animation": "inspect_animation", "check": "check_animation", "change": "revise_animation",
        "sample": "preview_animation", "compare": "review_animation", "encode": "render_animation",
        "bake": "bake_animation_prefix",
    },
    "compose_layers": {
        "enhancement_models": "list_enhancement_models", "compare_enhancement": "compare_enhancement",
        "save_graphics": "save_graphics", "overlay_source": "overlay_source",
        "index_assets": "index_assets", "catalog": "visual_catalog", "audition": "audition_visual",
        "add": "add_overlay", "adjust": "add_adjustment", "stack": "composite_layers",
        "preview": "preview_composition", "inspect": "inspect_composition", "render": "render_composition",
        "update": "update_layer", "replace": "replace_layer_source", "animate": "animate_cut",
        "color": "analyze_color", "grade": "preview_grade", "flatten": "precompose",
        "masks": "list_masks", "mask": "inspect_mask", "sequence": "inspect_mask_sequence",
        "key": "key_mask", "segment": "segment_mask", "refine": "refine_mask", "combine": "combine_masks",
        "correct": "correct_mask", "activate": "activate_mask", "preset": "apply_effect_preset",
        "save_preset": "save_effect_preset", "program": "save_effect_program", "recipes": "list_visual_recipes",
        "recipe": "visual_recipe", "save_recipe": "save_visual_recipe", "overlays": "search_overlays",
        "overlay": "inspect_overlay", "measure": "measure_overlay", "sample": "preview_overlay",
        "import": "import_overlay", "encode": "render_overlay", "search_provider": "search_provider_overlays",
        "inspect_provider": "inspect_provider_overlay", "import_provider": "import_provider_overlay",
    },
    "design_sound": {
        "publish": "publish_custom_sfx", "source": "checkout_custom_sfx",
        "search": "rank_sfx", "browse": "search_sfx", "index": "index_sfx", "compare": "audition_sfx",
        "recipes": "list_sfx_recipes", "recipe": "inspect_sfx_recipe", "save": "save_sfx_recipe",
        "apply": "apply_sfx_recipe", "synthesize": "synthesize_sfx", "providers": "list_sfx_providers",
        "provider": "search_provider_sfx", "openverse": "search_openverse_sfx", "overlay": "mix_sfx",
    },
    "mix_audio": {
        "render": "mix_audio", "from_cut": "cut_audio_plan", "inspect": "inspect_audio_plan",
        "gain": "revise_audio_gain", "effect": "revise_audio_effect", "effects": "audio_effect_catalog",
        "presets": "list_audio_presets", "preset": "inspect_audio_preset", "save": "save_audio_preset",
        "apply": "apply_audio_preset", "save_dsp": "save_audio_dsp", "dsp": "inspect_audio_dsp",
        "process": "apply_audio_dsp",
    },
    "export_edit": {
        "enhance": "enhance_video",
        "timeline": "render_composition",
        "project": "render_project", "composition": "export_composition", "animation": "export_animation",
        "package": "package_animation", "capcut": "build_capcut_draft", "after_effects": "build_ae_project",
    },
    "review_edit": {"listen": "listen_audio", "measure": "inspect_audio", "frames": "inspect_frames"},
    "prepare_audio": {"separate": "separate_audio", "align": "align_dialogue", "revise": "revise_dialogue"},
    "explore_motion": {"inspect": "shot_cues", "render": "render_time_map"},
}

_NAMES = {
    "look_song": "inspect_music", "look_shot": "inspect_scene(shot=...)", "look_source": "inspect_scene",
    "prepare_source": "inspect_scene", "plan_song": "plan_cut", "try_cut": "plan_cut(trial_chapter=...)",
    "apply_cut": "preview_edit", "look_final": "review_edit", "separate_audio": "prepare_audio",
    "listen_audio": "review_edit(action='listen')", "revise_dialogue": "prepare_audio(action='revise')",
    "shot_cues": "explore_motion", "segment_mask": "compose_layers(action='segment')",
    "add_adjustment": "compose_layers(action='adjust')", "inspect_frames": "review_edit(action='frames')",
    "analyze_color": "compose_layers(action='color')", "find_lines": "inspect_scene(action='lines')",
}
_PATTERN = re.compile(r"\b(?:" + "|".join(_NAMES) + r")\b")


def guide(result):
    """Adapt machine guidance without rewriting paths, transcripts or exact problem identifiers."""
    result = dict(result)
    for key in ("ask", "next", "picture_review"):
        if isinstance(result.get(key), str):
            result[key] = _PATTERN.sub(lambda match: _NAMES[match.group()], result[key])
    if isinstance(result.get("picture_review"), dict):
        review = dict(result["picture_review"])
        for key in ("timing", "focus"):
            if isinstance(review.get(key), str):
                review[key] = _PATTERN.sub(lambda match: _NAMES[match.group()], review[key])
        result["picture_review"] = review
    if any("look_shot" in p for p in result.get("problems", []) if isinstance(p, str)):
        result["next"] = "Call inspect_scene(video=..., shot=...) for each unreviewed shot, then plan_cut."
    return result


class CompactActions:
    """Own a private registry for this editing session."""

    def __init__(self, jobs):
        names = {name for group in ACTIONS.values() for name in group.values()}
        self.operations = create_operations(jobs, names)

    @asynccontextmanager
    async def lifespan(self, server):
        """Close any interactive Blender session on transport shutdown."""
        try:
            yield {}
        finally:
            self.operations.close()

    async def describe(self, group, action=None):
        """List actions by default and expand one input schema on request."""
        if group not in ACTIONS:
            raise ValueError(f"Available action groups: {', '.join(ACTIONS)}")
        custom = {"prepare_audio": "compare", "explore_motion": "compare", "mix_audio": "place"}
        if action is None:
            names = list(ACTIONS[group])
            if group in custom:
                names.append(custom[group])
            return {"group": group, "actions": names}
        if custom.get(group) == action:
            from clipflow.application.editing.compact_candidates import (
                MotionComparison,
                PlaceTake,
                SourceComparison,
            )

            model = {"prepare_audio": SourceComparison, "explore_motion": MotionComparison, "mix_audio": PlaceTake}[group]
            return dict(group=group, action=action, options=model.model_json_schema())
        if action not in ACTIONS[group]:
            raise ValueError(f"Choose a {group} action: {', '.join(ACTIONS[group])}")
        tool = self.operations.get(ACTIONS[group][action])
        return dict(group=group, action=action, description=tool.description, options=tool.parameters)

    async def call(self, group, action, options):
        """Reject unknown arguments before forwarding through the original MCP validation."""
        if action not in ACTIONS[group]:
            raise ValueError(f"Unknown {group} action. Use project_context(guide_for='{group}').")
        schema = (await self.describe(group, action))["options"]
        unknown = options.keys() - schema.get("properties", {}).keys()
        missing = set(schema.get("required", ())) - options.keys()
        if unknown or missing:
            raise ValueError(f"{group}.{action}: missing {sorted(missing)}, unknown {sorted(unknown)}. "
                             "Use project_context(guide_for=..., action=...) for fields.")
        result = await self.operations.call(ACTIONS[group][action], options)
        if isinstance(result, tuple):
            return result[1]
        return result
