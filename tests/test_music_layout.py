"""Canonical music ownership preserves schemas, prompts and lightweight values."""

import importlib
import json
from pathlib import Path
import subprocess
import sys

import pytest


def test_music_models_and_operations_have_canonical_owners():
    models = importlib.import_module('clipflow.music.models')
    audio = importlib.import_module('clipflow.music.analysis.audio')
    structure = importlib.import_module('clipflow.music.analysis.structure')
    service = importlib.import_module('clipflow.music.interpretation.service')
    gemini = importlib.import_module('clipflow.music.interpretation.gemini')
    for name in ('PreparedMusic', 'MusicActivity', 'ActivitySample', 'PacingSpan',
                 'MusicDescription', 'MusicInterpretation', 'AudioInterpretationRequest',
                 'AudioInterpretationResponse', 'CutGrid'):
        assert getattr(models, name).__module__ == 'clipflow.music.models'
    assert audio.analyze_music_with_activity.__module__ == audio.__name__
    assert audio.refine_attack_times.__module__ == audio.__name__
    assert structure.select_edit_window.__module__ == structure.__name__
    assert service.interpret_music.__module__ == service.__name__
    assert gemini.analyze_audio_request.__module__ == gemini.__name__
    request = service.AudioInterpretationRequest('test', b'audio', 0, 1)
    assert request.system_prompt == service.SYSTEM_PROMPT
    assert request.response_schema is models.MusicDescription


def test_music_prompt_and_constant_definitions_have_one_owner():
    import ast
    from clipflow.music import constants, prompts
    from clipflow.music.interpretation import service
    assert service.SYSTEM_PROMPT == prompts.SYSTEM_PROMPT
    assert service.PROMPT_VERSION == constants.PROMPT_VERSION
    root = Path(__file__).parents[1] / 'clipflow' / 'music'
    for path in root.rglob('*.py'):
        if path.name in ('constants.py', 'prompts.py', '__init__.py'):
            continue
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            assert path.name == 'models.py' or not isinstance(node, ast.ClassDef), path
            targets = node.targets if isinstance(node, ast.Assign) else []
            assert not any(isinstance(t, ast.Name) and t.id.isupper() for t in targets), path


def test_relocated_music_schemas_and_model_intentions_are_unchanged():
    from clipflow.music import models
    from clipflow.planning.models import MusicPacingPlan
    from clipflow.planning.prompts import PACING_PROMPT
    from clipflow.music.interpretation import service
    expected = json.loads((Path(__file__).parent / 'fixtures' / 'music_refactor_contract.json')
                          .read_text(encoding='utf-8'))
    actual = dict(prompt=service.SYSTEM_PROMPT, prompt_version=service.PROMPT_VERSION,
                  preprocessing=service.PREPROCESSING,
                  schemas={name: getattr(models, name).model_json_schema() for name in expected['schemas']},
                  pacing_prompt=PACING_PROMPT, pacing_schema=MusicPacingPlan.model_json_schema())
    assert actual == expected


def test_music_models_import_without_decoders_or_provider_sdk():
    result = subprocess.run([sys.executable, '-c', """
import sys
from clipflow.music.models import MusicInterpretation, PreparedMusic
assert not any(name in sys.modules for name in ('librosa', 'cv2', 'google.genai'))
"""], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
