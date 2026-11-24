"""Editorial choices, validation and timeline construction."""

from importlib import import_module

_EXPORTS = {
    "prepare_assembly_proposals": "clipflow.planning.chapter_assembly",
    "prepare_timed_assembly_proposals": "clipflow.planning.chapter_assembly",
    "time_ordered_sequence": "clipflow.planning.sequence_timing",
    "music_cut_points": "clipflow.planning.sequence_timing",
    "offbeat_cut_options": "clipflow.planning.sequence_timing",
    "beat_grid": "clipflow.planning.sequence_timing",
    "CUT_MIN_HOLD_SECONDS": "clipflow.planning.sequence_timing",
    "plan_music_pacing": "clipflow.planning.music_pacing",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
