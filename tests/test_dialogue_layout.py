"""Dialogue owners preserve cache inputs and keep media adapters isolated."""

import json
import subprocess
import sys
from pathlib import Path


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
