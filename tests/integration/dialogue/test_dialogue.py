"""Check dialogue lines, speech and their timing in an edit."""


import pytest


def test_speech_model_uninitialized_raises_runtime_error(tmp_path):
    from clipflow.source.dialogue.whisper import FasterWhisperEngine

    audio_file = tmp_path / "sample.mp3"
    audio_file.write_bytes(b"dummy audio data")

    engine = FasterWhisperEngine(model_size="invalid_model_size_test")
    # Simulate uninitialized/failed model state
    engine._initialized = True
    engine._model = None

    with pytest.raises(RuntimeError, match="FasterWhisper ASR engine .* failed to initialize"):
        engine.extract_speech_timestamps(str(audio_file))
