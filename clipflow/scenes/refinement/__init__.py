"""Refinement of selected candidate scenes: cut-boundary scanning, edge cleanup and motion windows."""

from importlib import import_module

_EXPORTS = {
    "SceneEdgeRefiner": "clipflow.scenes.refinement.edge_cleanup",
    "SelectedShotRefiner": "clipflow.scenes.refinement.engine",
    "prepare_selected_shots": "clipflow.scenes.refinement.engine",
    "refine_selected_shots": "clipflow.scenes.refinement.engine",
    "inspect_visual_sources": "clipflow.scenes.refinement.inspection",
    "resolve_scene_workers": "clipflow.scenes.refinement.inspection",
    "validate_scene_workers": "clipflow.scenes.refinement.inspection",
    "MotionProfile": "clipflow.scenes.refinement.motion_window",
    "TemporalWindowSelector": "clipflow.scenes.refinement.motion_window",
    "WindowMotionProfile": "clipflow.scenes.refinement.motion_window",
    "CUT_SIDE_FRAMES": "clipflow.scenes.refinement.shot_bounds",
    "CUT_WINDOW_FRAMES": "clipflow.scenes.refinement.shot_bounds",
    "FRAME_TICK_TOLERANCE": "clipflow.scenes.refinement.shot_bounds",
    "PIXEL_CHANGE_SCALE": "clipflow.scenes.refinement.shot_bounds",
    "SCENE_ANCHOR_MARGIN_SECONDS": "clipflow.scenes.refinement.shot_bounds",
    "guarded_source_spans": "clipflow.scenes.refinement.shot_bounds",
    "inclusive_frame_bounds": "clipflow.scenes.refinement.shot_bounds",
    "is_persistent_cut": "clipflow.scenes.refinement.shot_bounds",
    "scene_anchor_times": "clipflow.scenes.refinement.shot_bounds",
    "scene_peak_time": "clipflow.scenes.refinement.shot_bounds",
    "trimmed_source_spans": "clipflow.scenes.refinement.shot_bounds",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
