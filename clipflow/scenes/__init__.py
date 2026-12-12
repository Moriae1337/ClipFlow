"""Lazy public operations and values."""

from importlib import import_module

_EXPORTS = {
    "SceneCard": "clipflow.scenes.models",
    "SceneDescription": "clipflow.scenes.models",
    "SceneDescriptionBatch": "clipflow.scenes.models",
    "SearchDecision": "clipflow.scenes.models",
    "SearchVerification": "clipflow.scenes.models",
    "RefinementStats": "clipflow.scenes.models",
    "RefinementDecision": "clipflow.scenes.models",
    "WindowMotionProfile": "clipflow.scenes.models",
    "extract_video_metadata": "clipflow.scenes.adapters.analysis",
    "calculate_frame_motion": "clipflow.scenes.adapters.analysis",
    "calculate_frame_sharpness": "clipflow.scenes.adapters.analysis",
    "analyze_source_windows": "clipflow.scenes.adapters.windows",
    "compose_batch_sheet": "clipflow.scenes.adapters.cards",
    "create_scene_cards": "clipflow.scenes.adapters.cards",
    "create_frame_cards": "clipflow.scenes.adapters.cards",
    "create_timed_frame_sheets": "clipflow.scenes.adapters.cards",
    "find_inner_cuts": "clipflow.scenes.adapters.cards",
    "inspect_repeated_frames": "clipflow.scenes.adapters.repeated_frames",
    "export_scene_cards": "clipflow.scenes.adapters.cards",
    "sample_scene_times": "clipflow.scenes.adapters.cards",
    "sample_trim_times": "clipflow.scenes.adapters.cards",
    "create_description_cards": "clipflow.scenes.adapters.cards",
    "sample_description_times": "clipflow.scenes.adapters.cards",
    "compute_visual_focus_features": "clipflow.scenes.adapters.features",
    "refine_selected_shots": "clipflow.scenes.refinement.engine",
    "prepare_selected_shots": "clipflow.scenes.refinement.engine",
    "inspect_visual_sources": "clipflow.scenes.refinement.inspection",
    "resolve_scene_workers": "clipflow.scenes.refinement.inspection",
    "validate_scene_workers": "clipflow.scenes.refinement.inspection",
    "SceneDescriber": "clipflow.scenes.vlm",
    "prepare_description_batch": "clipflow.scenes.vlm",
    "parse_description_batch": "clipflow.scenes.vlm",
    "source_description_recipe": "clipflow.scenes.vlm",
    "prepare_search_verification": "clipflow.scenes.vlm",
    "parse_search_verification": "clipflow.scenes.vlm",
    "compute_segment_color_features": "clipflow.scenes.adapters.features",
    "calculate_color_similarity": "clipflow.scenes.refinement.shot_bounds",
    "export_selected_clip_review": "clipflow.scenes.reviews",
    "export_scene_description_review": "clipflow.scenes.reviews",
    "vlm": "clipflow.scenes.vlm",
}
_EXPORTS.update(
    {
        "compute_auto_ai_scores": "clipflow.scenes.adapters.features",
    }
)
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
