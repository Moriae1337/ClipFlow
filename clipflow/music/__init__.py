"""Lazy public operations and values."""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "interpret_music": "clipflow.music.interpretation",
    "unknown_music_interpretation": "clipflow.music.interpretation",
    "analyze_audio_request": "clipflow.music.interpretation",
    "analyze_music_with_activity": "clipflow.music.analysis",
    "refine_attack_times": "clipflow.music.analysis",
    "select_edit_window": "clipflow.music.analysis",
    "prepare_music_activity": "clipflow.music.analysis",
    "extract_track_macro_sections": "clipflow.music.analysis",
    "CutGrid": "clipflow.music.models",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
