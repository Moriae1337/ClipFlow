"""Canonical music ownership preserves schemas, prompts and lightweight values."""

import json
import subprocess
import sys
from pathlib import Path


def test_audio_request_uses_music_prompt_and_schema():
    from clipflow.music import interpretation, models

    request = interpretation.AudioInterpretationRequest('test', b'audio', 0, 1)
    assert request.system_prompt == interpretation.SYSTEM_PROMPT
    assert request.response_schema is models.MusicDescription


def test_relocated_music_schemas_and_model_intentions_are_unchanged():
    from clipflow.music import interpretation, models
    expected = json.loads((Path(__file__).parent / 'fixtures' / 'music_refactor_contract.json')
                          .read_text(encoding='utf-8'))
    actual = dict(prompt=interpretation.SYSTEM_PROMPT, prompt_version=interpretation.PROMPT_VERSION,
                  preprocessing=interpretation.PREPROCESSING,
                  schemas={name: getattr(models, name).model_json_schema() for name in expected['schemas']})
    assert actual == expected


def test_music_models_import_without_decoders_or_provider_sdk():
    result = subprocess.run([sys.executable, '-c', """
import sys
from clipflow.music.models import MusicInterpretation, PreparedMusic
assert not any(name in sys.modules for name in ('librosa', 'cv2', 'google.genai'))
"""], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
