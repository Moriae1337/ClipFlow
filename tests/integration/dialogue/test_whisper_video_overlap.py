"""Source transcription reuses cached words and releases the recognition model."""

from pathlib import Path
from types import SimpleNamespace

import pytest


def test_engine_close_releases_model_and_keeps_cpu_fallback(monkeypatch):
    import weakref

    from clipflow.source.dialogue.whisper import FasterWhisperEngine

    class Model:
        pass
    engine = FasterWhisperEngine()
    engine._model = Model()
    reference = weakref.ref(engine._model)
    engine._initialized, engine._device = True, "cpu"
    engine.close()
    assert reference() is None and not engine._initialized
    devices = []
    monkeypatch.setattr(engine, "has_cuda", lambda: True)
    monkeypatch.setattr(engine, "_load_model", devices.append)
    engine.lazy_load()
    assert devices == ["cpu"]


def test_transcription_caches_words_on_the_source_clock(tmp_path, monkeypatch):
    from clipflow.source.dialogue import whisper
    from clipflow.source.preparation import transcribe_document

    video = tmp_path / "video.mp4"
    video.write_bytes(b"source identity")
    commands = []

    def extract(command):
        commands.append(command)
        Path(command[-1]).touch()

    def recognize(path, **options):
        assert options["language"] is None and options["word_timestamps"]
        word = SimpleNamespace(word=" Hello.", start=1.2, end=1.8, probability=0.95)
        segment = SimpleNamespace(text=" Hello.", start=1, end=2, words=[word])
        return [segment], SimpleNamespace(duration=8, language="en")

    monkeypatch.setattr(whisper, "run_checked", extract)
    monkeypatch.setattr(whisper.FasterWhisperEngine, "lazy_load",
                        lambda self: setattr(self, "_model", SimpleNamespace(transcribe=recognize)))
    first = transcribe_document(video, cache_dir=tmp_path)
    assert first.file_path == str(video.resolve()) and first.segments[0].text == "Hello."
    word, = first.segments[0].words
    assert (word.word, word.start, word.end) == ("Hello.", 1.2, 1.8)
    assert transcribe_document(video, cache_dir=tmp_path) == first
    assert len(commands) == 1 and commands[0][4] == str(video.resolve())


@pytest.mark.parametrize("readable", [False, True])
def test_transcription_releases_model_and_distinguishes_audio_failures(tmp_path, monkeypatch, readable):
    from clipflow.source.dialogue import whisper
    from clipflow.source.preparation import transcribe_document

    video = tmp_path / "video.mp4"
    video.touch()
    closed = []

    def extract(command):
        if not readable:
            raise RuntimeError("no audio stream")

    def recognize(self, path):
        raise RuntimeError("recognition failure")

    monkeypatch.setattr(whisper, "run_checked", extract)
    monkeypatch.setattr(whisper.FasterWhisperEngine, "extract_speech_timestamps", recognize)
    monkeypatch.setattr(whisper.FasterWhisperEngine, "close", lambda self: closed.append(self))
    error, message = (RuntimeError, "recognition failure") if readable else (ValueError, "no readable dialogue audio")
    with pytest.raises(error, match=message):
        transcribe_document(video, cache_dir=tmp_path)
    assert len(closed) == 1
