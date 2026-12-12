"""
Unit tests for faster-whisper speech recognition and word timestamp extraction.
"""

import pytest
from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp


def test_speech_schemas():
    wt = WordTimestamp(word="fire", start=1.2, end=1.5, probability=0.98)
    assert wt.word == "fire"
    assert wt.start == 1.2
    assert wt.end == 1.5

    seg = SpeechSegment(text="fire and ice", start=1.0, end=2.0, words=[wt])
    assert seg.text == "fire and ice"
    assert len(seg.words) == 1

    analysis = SpeechAnalysis(file_path="dummy.mp3", language="en", duration=10.0, segments=[seg])
    assert analysis.duration == 10.0
    assert analysis.segments[0].words[0].word == "fire"


def test_speech_model_uninitialized_raises_runtime_error(tmp_path):
    from clipflow.dialogue.adapters.whisper import FasterWhisperEngine

    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"dummy audio data")

    engine = FasterWhisperEngine(model_size="invalid_model_size_test")
    # Simulate uninitialized/failed model state
    engine._initialized = True
    engine._model = None

    with pytest.raises(RuntimeError, match="FasterWhisper ASR engine .* failed to initialize"):
        engine.extract_speech_timestamps(str(audio_file))

