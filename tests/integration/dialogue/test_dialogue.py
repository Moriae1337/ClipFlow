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


def test_quiet_spans_cut_speech_out_and_drop_pieces_too_short_for_a_cut():
    from clipflow.editing.dialogue.dialogue_timing import quiet_spans

    assert quiet_spans([(0, 10)], [(2, 3), (3.2, 6), (9.8, 12)], 0.5) == [(0, 2), (6, 9.8)]
    assert quiet_spans([(0, 1)], [(0.2, 0.9)], 0.5) == []
    assert quiet_spans([(4, 5)], [(0, 1)], 0.5) == [(4, 5)]
