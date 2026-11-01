"""Import and ownership contracts without external inference or media decoding."""

import ast
import subprocess
import sys
from pathlib import Path
from typing import get_type_hints

import pytest


@pytest.mark.parametrize("module", [
    "clipflow.dialogue.adapters.whisper",
])
def test_audio_adapters_import_without_video_dependencies(module):
    code = f"""
import importlib, importlib.abc, sys
class BlockVideo(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {{'cv2', 'scenedetect', 'librosa'}}:
            raise AssertionError('Video dependency: ' + fullname)
sys.meta_path.insert(0, BlockVideo())
importlib.import_module({module!r})
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_fingerprint_public_entry_keeps_cache_bytes(tmp_path):
    from clipflow.infrastructure.cache import source_signature as legacy
    from clipflow.infrastructure.source_identity import source_signature

    source = tmp_path / "fake.bin"
    source.write_bytes(b"source bytes")
    assert source_signature(source) == legacy(source)


def test_transient_failure_is_a_shared_contract_and_same_legacy_class():
    from clipflow.contracts.inference import TransientDirectorProviderError
    from clipflow.planning.adapters.base import TransientDirectorProviderError as adapter_error
    from clipflow.planning.adapters.base import TransientDirectorProviderError as legacy_error
    from clipflow.planning.ports import TransientDirectorProviderError as port_error

    assert TransientDirectorProviderError is port_error is adapter_error is legacy_error
    cause = TimeoutError("offline")
    error = TransientDirectorProviderError("fake", cause)
    assert error.provider == "fake" and error.cause is cause
    assert str(error) == "fake temporarily unavailable: offline"


def test_plan_discards_retired_effects_when_loading_existing_artifacts():
    from clipflow.contracts.plan import EditPlan

    plan = EditPlan.model_validate(dict(
        music_path="music.wav", music_end=2,
        sfx_overlays=[dict(asset_path="missing-effect.wav", source_start=0, source_end=1,
                           timeline_start=0, event_id="old", description="hit",
                           original_source="video.mp4", original_start=0, original_end=1)],
    ))
    assert set(plan.model_dump()) == {
        "music_path", "music_start", "music_end", "clips", "dialogue_overlays",
    }


def test_audio_annotation_resolves_without_heavy_cache_class():
    from clipflow.dialogue.adapters.whisper import SourceDialogueTranscriber
    from clipflow.dialogue.ports import SpeechAnalysisCache

    assert get_type_hints(SourceDialogueTranscriber.__init__)["cache"] == __import__("typing").Optional[SpeechAnalysisCache]


def test_annotations_do_not_require_python_310_union_operator():
    root = Path(__file__).resolve().parents[1] / "clipflow"
    violations = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            annotations = []
            if isinstance(node, ast.AnnAssign):
                annotations.append(node.annotation)
            elif isinstance(node, ast.arg) and node.annotation:
                annotations.append(node.annotation)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns:
                annotations.append(node.returns)
            if any(isinstance(item, ast.BinOp) and isinstance(item.op, ast.BitOr)
                   for annotation in annotations for item in ast.walk(annotation)):
                violations.append(f"{path.relative_to(root)}:{node.lineno}")
    assert violations == []
