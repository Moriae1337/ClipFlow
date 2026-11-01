"""Dialogue diagnostics without downloading or running separation models."""
from dataclasses import asdict
import subprocess
import sys
from typing import Optional, get_type_hints

from clipflow.dialogue.voice.service import isolate_selected_dialogue
from clipflow.tracing import trace_run


class UnusedSeparator:
    def isolate(self, selected, output_dir):
        raise AssertionError("Empty selections must not invoke separation")


def test_dialogue_models_preserve_values():
    from clipflow.dialogue.models import DialogueOption, IsolatedDialogue
    option = DialogueOption("cue", "source", "Hello.", 2, 3, "source.mp4", 10, 0.9)
    assert asdict(option) == {
        "cue_id": "cue", "source_id": "source", "text": "Hello.",
        "source_start": 2, "source_end": 3, "source_video_path": "source.mp4",
        "source_duration": 10, "confidence": 0.9,
        "context_before": "", "context_after": "",
        "source_segments": (), "segment_indexes": (),
    }
    assert asdict(IsolatedDialogue("voice.wav", 0.8, 1.8)) == {
        "asset_path": "voice.wav", "source_start": 0.8, "source_end": 1.8,
    }


def test_dialogue_model_import_does_not_load_audio_infrastructure():
    code = """
import sys
from clipflow.dialogue.models import DialogueOption, IsolatedDialogue
from clipflow.dialogue.ports import DialogueTranscriber
assert not any(name in sys.modules for name in (
    'cv2', 'librosa', 'faster_whisper', 'demucs',
    'clipflow.dialogue.compatibility', 'clipflow.infrastructure.cache',
))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_transcriber_contract_preserves_signature():
    from clipflow.dialogue.ports import DialogueTranscriber
    from clipflow.contracts.speech import SpeechAnalysis

    assert get_type_hints(DialogueTranscriber.transcribe) == {
        "video_path": str, "return": Optional[SpeechAnalysis],
    }


def test_no_selected_dialogue_records_skipped_isolation(tmp_path):
    with trace_run("dialogue") as trace:
        result = isolate_selected_dialogue([], [], tmp_path, separator=UnusedSeparator())
    assert result == {}
    entry = next(entry for entry in trace.spans if entry.name == "audio.isolate_selected_dialogue")
    assert entry.attributes["requested_phrases"] == 0
    assert entry.attributes["isolated_phrases"] == 0


def test_unknown_selected_dialogue_is_visible_in_trace(tmp_path):
    with trace_run("dialogue") as trace:
        result = isolate_selected_dialogue([], ["unknown_cue"], tmp_path, separator=UnusedSeparator())
    assert result == {}
    entry = next(entry for entry in trace.spans if entry.name == "audio.isolate_selected_dialogue")
    assert entry.attributes["requested_phrases"] == 1
    assert entry.attributes["matched_phrases"] == 0
