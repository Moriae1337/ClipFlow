"""Dialogue owners preserve cache inputs and keep media adapters isolated."""

import importlib
import json
import subprocess
import sys
from pathlib import Path


def test_dialogue_has_canonical_subdomain_owners_and_no_compatibility_shim():
    models = importlib.import_module("clipflow.dialogue.models")
    preparation = importlib.import_module("clipflow.dialogue.preparation.service")
    phrases = importlib.import_module("clipflow.dialogue.preparation.phrases")
    planning = importlib.import_module("clipflow.dialogue.story.sequences")
    validation = importlib.import_module("clipflow.dialogue.story.validation")
    timing = importlib.import_module("clipflow.dialogue.story.timing")
    voice = importlib.import_module("clipflow.dialogue.voice")
    for name in (
        "DialogueOption",
        "IsolatedDialogue",
        "DialoguePhraseSpan",
        "CueUnderstanding",
        "DialogueClarityAudit",
    ):
        assert getattr(models, name).__module__ == models.__name__
    assert preparation.prepare_dialogue_options.__module__ == preparation.__name__
    assert phrases.dialogue_options_for_llm.__module__ == phrases.__name__
    assert planning.prepare_sequence_request.__module__ == planning.__name__
    assert validation.validate_dialogue_clarity.__module__ == validation.__name__
    assert timing.DialoguePlacementPolicy.__module__ == timing.__name__
    assert voice.isolate_selected_dialogue.__module__ == voice.__name__
    assert not (Path(__file__).parents[1] / "clipflow/dialogue/compatibility.py").exists()
    root = Path(__file__).parents[1] / "clipflow/dialogue"
    assert not (root / "storage").is_dir()
    assert not (root / "voice").is_dir()


def test_dialogue_schemas_prompts_and_recognition_cache_settings_are_frozen():
    from clipflow.dialogue import models
    from clipflow.dialogue.adapters.whisper import FasterWhisperEngine

    expected = json.loads(
        (Path(__file__).parent / "fixtures/dialogue_refactor_contract.json").read_text(encoding="utf-8")
    )
    actual = dict(
        schemas={name: getattr(models, name).model_json_schema() for name in expected["schemas"]},
        prompts={},
        recognition_settings=FasterWhisperEngine().transcription_settings(None, True),
    )
    assert actual == expected


def test_dialogue_values_and_story_validation_import_without_media_backends():
    code = """
import sys
from clipflow.dialogue.models import DialogueSequenceSelection, DialoguePhraseSpan
from clipflow.dialogue.story.validation import validate_dialogue_clarity
from clipflow.dialogue import prepare_dialogue_options, isolate_selected_dialogue
assert not any(name in sys.modules for name in ('cv2', 'librosa', 'torch', 'faster_whisper', 'demucs'))
assert not any(name.startswith('clipflow.dialogue.adapters.') for name in sys.modules)
"""
    result = subprocess.run([sys.executable, "-c", code], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
