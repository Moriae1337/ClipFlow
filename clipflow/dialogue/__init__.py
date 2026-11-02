"""Lazy dialogue operations and values without loading optional media backends."""

from importlib import import_module
from typing import Any

_EXPORTS = {
    "diarize_source": "clipflow.dialogue.adapters.diarization",
    "CueUnderstanding": "clipflow.dialogue.models",
    "DialogueClarityAudit": "clipflow.dialogue.models",
    "DialogueOption": "clipflow.dialogue.models",
    "DialoguePhrasePolicy": "clipflow.dialogue.preparation.phrases",
    "DialoguePhraseSpan": "clipflow.dialogue.models",
    "DialoguePreparationService": "clipflow.dialogue.preparation.service",
    "IsolatedDialogue": "clipflow.dialogue.models",
    "SourceTranscripts": "clipflow.dialogue.models",
    "dialogue_options_for_llm": "clipflow.dialogue.preparation.phrases",
    "isolate_selected_dialogue": "clipflow.dialogue.voice",
    "save_transcript": "clipflow.dialogue.store",
    "get_transcript": "clipflow.dialogue.store",
    "prepare_dialogue_options": "clipflow.dialogue.preparation.service",
}
__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
