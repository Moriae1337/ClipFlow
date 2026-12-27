"""Keep former module names working for saved Python effects, edit scripts and installed launchers.

Library code imports the current modules. Saved generators are stored by content hash, so their
imports cannot be rewritten when a module moves.
"""

import sys
from importlib import import_module
from importlib.machinery import ModuleSpec
from importlib.util import find_spec

# Current module: its former names directly under clipflow.rendering.
_CURRENT = {
    "editing.project.project_join": "project_join project_layers",
    "editing.project.qa": "project_qa project_trace",
    "editing.project.project_render": "project_schedule",
    "picture.blender.blender_process": "blender_live",
    "picture.blender.blender_render": "blender",
    "picture.blender.executable": "blender_scene",
    "picture.blender.live_runtime": "blender_live_runtime",
    "picture.blender.scene_runtime": "blender_scene_runtime",
    "picture.effects.programs.program": "windowed_stack",
    "picture.effects.python.python_effect": "custom_vfx",
    "picture.graphics.graphics_video": "graphics_process graphics_video",
    "picture.graphics.hyperframes": "hyperframes",
    "picture.overlays.generator": "custom_overlay",
    "picture.rendering.enhance.interpolation": "interpolation_policy",
    "picture.rendering.grade": "bloom glow grain luma selective vignette",
    "picture.rendering.raster.blend": "blend layer_merge",
    "picture.rendering.raster.blurs": "box chromatic_aberration directional lens sharpen spin zoom",
    "picture.rendering.raster.displace": "displace",
    "picture.rendering.raster.draw_generators": "fractal_noise generators",
    "picture.rendering.raster.draw_lights": "lens_flare light_effects light_layer light_leaks light_rays light_sweep light_wrap",
    "picture.rendering.raster.draw_stylization": "stylization",
    "picture.rendering.raster.draw_temporal": "pixel_motion temporal",
    "picture.rendering.raster.draw_transitions": "surfaces wipes",
    "picture.rendering.raster.draw_warps": "bezier_warp bulge corner_pin mesh_warp mirror optics polar_coordinates ripple smooth_mesh twirl",
    "picture.rendering.raster.matte": "despill matte",
    "picture.rendering.raster.stack_cpu": "stack_cpu",
    "sound.dsp_library": "audio_dsp",
    "sound.mix.accents": "sfx",
    "sound.mix.mix_measure": "audio_diagnostics audio_review",
    "sound.mix.mix_render": "audio_timeline",
    "sound.mix.track_effects": "audio_effects",
    "sound.mix.voice_levels": "voice_levels",
    "sound.sfx.custom": "custom_sfx",
    "sound.sfx.sfx_synthesis": "sfx_synthesis",
}
# Current contracts module: the former contracts modules merged into it.
_CONTRACTS = {
    "effects.blur": "chromatic_aberration",
    "effects.compositing": "despill grade layer_mask",
    "effects.lights": "lens_flare light_controls light_effects light_leaks light_rays light_sweep",
    "effects.visual_recipe": "vfx_usage",
    "effects.warps": "bezier_warp corner_pin mesh_warp polar_coordinates",
    "mask": "mask_registry mask_track",
    "media": "source_analysis",
    "scalar_curve": "bezier",
    "sound.audio_effects": "audio_dsp",
    "sound.sfx": "custom_sfx sfx_recipe sfx_synthesis",
}
# Current path: the module's name before file names became unique; documented for Python effects.
_RENAMED = {
    "picture.rendering.timeline": "frame_timeline",
    "picture.rendering.animation": "animation_frames",
    "picture.rendering.composition": "alpha_overlays",
    "picture.rendering.pixel.library": "builtin_effects",
    "picture.rendering.raster.fractal_noise": "draw_fractal_noise",
    "picture.rendering.raster.generators": "draw_generators",
    "picture.rendering.raster.lights": "draw_lights",
    "picture.rendering.raster.stylization": "draw_stylization",
    "picture.rendering.raster.surfaces": "draw_surfaces",
    "picture.rendering.raster.temporal": "draw_temporal",
    "picture.rendering.raster.warps": "draw_warps",
    "picture.rendering.raster.wipes": "draw_wipes",
}
# Folder moves use "former>current" when the file name changed too.
_MOVES = {
    ("core", "core"): "cuda>hardware json_io>files memory>hardware staging>files",
    ("core.contracts", "core.contracts"): "review_policy>project",
    ("core.contracts", "core.contracts.effects"): "blur compositing custom_vfx effect_sampling effect_stack effect_window fractal_noise generators layer_effects lights parameter_links pixel_code stylization surfaces temporal transform transition visual_recipe warps wipes pixel_effect>pixel_code",
    ("core.contracts", "core.contracts.sound"): "audio_effects audio_timeline music sfx speech narration>speech",
    ("editing", "editing.cut"): "agent_cut cut_notes event_alignment free_cut sequence_timing shot_timing song_plan speed_policy",
    ("editing", "editing.project"): "edit_sources final_copy iteration time_map_render chapter_join>project_join",
    ("editing", "editing.review"): "compact_candidates edit_map inspection_cache review_memory review_reel source_look video_inspection motion_review>video_inspection picture_review>video_inspection",
    ("editing.dialogue", "editing.dialogue"): "caption_words>dialogue_timing line_search>line_placement",
    ("editing.project", "editing.project"): "trace>qa",
    ("picture.blender", "picture.blender"): "scene_command>executable",
    ("picture.effects", "picture.effects"): "timing_diagnostics>effect_recipes",
    ("picture.effects", "picture.effects.programs"): "preset program program_edit program_store style_presets",
    ("picture.effects", "picture.effects.python"): "python_effect python_library python_trials",
    ("picture.effects", "picture.effects.search"): "catalog effect_search fingerprints similarity",
    ("picture.effects", "picture.overlays"): "layer_edit>composition_layers",
    ("picture.effects.animation", "picture.animation"): "cut snapshots",
    ("picture.graphics", "picture.graphics"): "graphics_process>graphics_video",
    ("picture.rendering", "picture.rendering"): "frame_pipe>frame_decoder source_clock>frame_timeline",
    ("picture.rendering", "picture.rendering.enhance"): "enhancement enhancement_models interpolation interpolation_models sr_network",
    ("picture.rendering.raster", "picture.effects.programs"): "windowed_stack>program",
    ("picture.rendering.raster", "picture.rendering.raster"): "despill>matte",
    ("picture.segmentation", "picture.segmentation"): "cleanup>mask_tools color_keys>mask_tools edges>mask_tools mask_revisions>storage",
    ("sound.adapters", "sound"): "bandit bandit_model",
    ("sound.mix", "sound.mix"): "diagnostics>mix_measure",
    ("sound.mix", "sound.sfx"): "noise_synthesis>sfx_synthesis",
    ("sound.sfx", "sound.sfx.indexing"): "background clap_onnx>clap_audio clap_windows>clap_audio index_store retrieval",
    ("source", "source.scenes"): "source_versions>scene_settings",
    ("source.catalog", "source.catalog"): "catalog_search>catalog_store",
    ("source.dialogue", "source"): "transcript_validation>preparation",
    ("source.dialogue", "source.dialogue"): "dialogue_settings>dialogue_models source_speech>transcript_search",
    ("source.dialogue.adapters", "source.dialogue"): "demucs whisper runtime>audio_commands",
    ("source.music", "source.music"): "music_settings>music_models",
    ("source.scenes", "source.scenes"): "edge_cleanup>span_decoder",
    ("source.scenes.adapters", "source.scenes"): "cards motion_analysis shot_windows span_decoder",
}
# Current module: modules merged into it later. A name without a dot was its neighbour in the same folder.
_MERGED = {
    "agent.edit_workflow": "workflow_live",
    "editing.project.project_join": "project_layers",
    "editing.project.project_render": "schedule",
    "editing.project.project_revision": "project_rate",
    "live.projects": "project_files",
    "agent.mcp.advice": "instructions",
    "core.contracts.effects.compositing": "layer_effects",
    "core.contracts.effects.effect_stack": "effect_window",
    "core.contracts.effects.generators": "fractal_noise",
    "core.contracts.effects.transition_effects": "wipes surfaces",
    "core.contracts.layer": "graphics_source",
    "core.contracts.sound.music": "source.music.music_models",
    "core.contracts.sound.speech": "source.dialogue.dialogue_models",
    "core.files": "source_identity",
    "core.processes": "observability source.dialogue.audio_commands",
    "core.sqlite": "core.contracts.search",
    "editing.cut.free_cut": "event_alignment shot_timing",
    "editing.dialogue.voice_selection": "voice_assets",
    "editing.project.iteration": "final_copy",
    "editing.project.project_effects": "batch_effects",
    "live.version_changes": "diff",
    "live.window.widgets": "style",
    "picture.blender.blender_revisions": "blender_cache",
    "picture.effects.programs.program": "preset",
    "picture.graphics.graphics_revisions": "scene_trust",
    "picture.overlays.pixabay": "providers",
    "picture.rendering.alpha_overlays": "layer_compatibility",
    "picture.rendering.animation_video": "animation_frames",
    "picture.rendering.commands": "encoders",
    "picture.rendering.effect_preview": "effect_pipe",
    "picture.rendering.mapped_renderer": "frame_selector",
    "picture.rendering.raster.draw_generators": "draw_fractal_noise",
    "picture.rendering.raster.draw_transitions": "draw_wipes draw_surfaces",
    "picture.rendering.raster.draw_warps": "meshes",
    "picture.segmentation.layer_masks": "mask_review",
    "picture.trials.context": "layer_choice",
    "setup.weights": "film rife",
    "sound.sfx.registry": "local_sounds",
    "sound.sound_timeline": "handoff",
    "source.catalog.catalog_store": "payloads",
    "source.inventory": "audio_selection",
    "source.preparation": "transcribe",
    "source.scenes.shot_bounds": "scene_settings",
}
# Folders that no longer exist, for imports of a module inside them.
_FOLDERS = {
    "picture.effects.animation": "picture.animation",
    "sound.adapters": "sound",
    "source.dialogue.adapters": "source.dialogue",
    "source.scenes.adapters": "source.scenes",
}
_LATER = _FOLDERS | {
    f"{old}.{name.partition('>')[0]}": f"{new}.{name.rpartition('>')[2]}"
    for (old, new), names in _MOVES.items() for name in names.split()
}
_JOINED = {
    old if "." in old else f"{new.rpartition('.')[0]}.{old}": new for new, names in _MERGED.items() for old in names.split()
}
# Former top-level package or module: where its contents live since the packages were grouped.
_PACKAGES = {
    "contracts": "core.contracts",
    "infrastructure": "core",
    "catalog": "source.catalog",
    "scenes": "source.scenes",
    "dialogue": "source.dialogue",
    "music": "source.music",
    "sources": "source",
    "rendering": "picture.rendering",
    "animation": "picture.animation",
    "effects": "picture.effects",
    "segmentation": "picture.segmentation",
    "graphics": "picture.graphics",
    "blender": "picture.blender",
    "overlays": "picture.overlays",
    "trials": "picture.trials",
    "audio": "sound",
    "application": "agent",
    "interfaces": "agent",
    "observability": "core.observability",
}
MOVED = {f"clipflow.rendering.{old}": f"clipflow.{new}" for new, names in _CURRENT.items() for old in names.split()}
MOVED |= {f"clipflow.contracts.{old}": f"clipflow.core.contracts.{new}"
          for new, names in _CONTRACTS.items() for old in names.split()}


def current_name(name: str) -> str | None:
    """Return where a former module name lives now, or `None` when it never moved."""
    if name in MOVED:
        return MOVED[name]
    root, _, path = name.partition(".")
    if root != "clipflow":
        return None
    package, _, inside = path.partition(".")
    current = ".".join(part for part in (_PACKAGES.get(package, package), inside) if part)
    if current in _RENAMED:
        current = f"{current.rpartition('.')[0]}.{_RENAMED[current]}"
    current = _LATER.get(current, current)
    current = _JOINED.get(current, current)
    return None if current == path else f"clipflow.{current}"


class _MovedModules:
    """Resolve a former module name to the module that now defines its contents."""

    def find_spec(self, name, path=None, target=None):
        current = current_name(name)
        spec = find_spec(current) if current else None
        return ModuleSpec(name, self, origin=spec.origin) if spec else None

    def create_module(self, spec):
        module = import_module(current_name(spec.name))
        spec.loader_state = module.__spec__
        return module

    def exec_module(self, module):
        # The import system stamped the former name's spec on the shared module; put its own back.
        module.__spec__ = module.__spec__.loader_state

    def get_code(self, name):
        """Let `python -m` start a program by its former name."""
        current = current_name(name)
        return find_spec(current).loader.get_code(current)


def install() -> None:
    """Resolve former names before the regular finders.

    A former package shares its new folder, so a regular finder would load a second copy of each module in it.
    """
    if not any(isinstance(finder, _MovedModules) for finder in sys.meta_path):
        sys.meta_path.insert(0, _MovedModules())
