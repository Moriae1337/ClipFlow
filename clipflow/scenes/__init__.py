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
    "extract_candidate_segments": "clipflow.scenes.adapters.analysis",
    "extract_source_analysis": "clipflow.scenes.adapters.analysis",
    "extract_video_metadata": "clipflow.scenes.adapters.analysis",
    "calculate_frame_motion": "clipflow.scenes.adapters.analysis",
    "calculate_frame_sharpness": "clipflow.scenes.adapters.analysis",
    "detect_scene_changes": "clipflow.scenes.adapters.analysis",
    "create_scene_cards": "clipflow.scenes.adapters.cards",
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
    "SceneDescriber": "clipflow.scenes.vlm.descriptions",
    "prepare_description_batch": "clipflow.scenes.vlm.descriptions",
    "parse_description_batch": "clipflow.scenes.vlm.descriptions",
    "source_description_recipe": "clipflow.scenes.vlm.descriptions",
    "prepare_search_verification": "clipflow.scenes.vlm.verification",
    "parse_search_verification": "clipflow.scenes.vlm.verification",
    "compute_segment_color_features": "clipflow.scenes.adapters.features",
    "calculate_color_similarity": "clipflow.scenes.refinement.shot_bounds",
    "export_selected_clip_review": "clipflow.scenes.reviews",
    "export_scene_description_review": "clipflow.scenes.reviews",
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
