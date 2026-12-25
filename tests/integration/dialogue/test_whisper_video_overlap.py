"""The transcriber owns its engine, and source transcription always releases it."""

from types import SimpleNamespace

import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis, SpeechSegment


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


def test_transcriber_close_leaves_injected_engine_alive(monkeypatch):
    from clipflow.source.dialogue import whisper as transcription
    calls = []
    engine = SimpleNamespace(close=lambda: calls.append("close"))
    injected = transcription.SourceDialogueTranscriber(engine=engine)
    injected.close()
    assert calls == []
    monkeypatch.setattr(transcription, "FasterWhisperEngine", lambda **kwargs: engine)
    owned = transcription.SourceDialogueTranscriber()
    owned.close()
    assert calls == ["close"]


@pytest.mark.parametrize("outcome, message", [(None, "no readable dialogue audio")])
def test_source_transcription_releases_the_engine_and_reports_failures(tmp_path, monkeypatch, outcome, message):
    from clipflow.source.preparation import transcribe_document

    calls = []

    def transcribe(path):
        calls.append(path)
        if outcome is not None:
            raise outcome

    monkeypatch.setattr("clipflow.source.dialogue.whisper.SourceDialogueTranscriber", lambda cache: SimpleNamespace(
        transcribe=transcribe, close=lambda: calls.append("close")))
    with pytest.raises((ValueError, RuntimeError), match=message):
        transcribe_document(tmp_path / "a" / ".." / "v.mp4", cache_dir=tmp_path / "cache")
    assert calls == [str((tmp_path / "v.mp4").resolve()), "close"]


def test_source_transcription_returns_the_document_of_its_own_video(tmp_path, monkeypatch):
    from clipflow.source.preparation import transcribe_document

    analysis = SpeechAnalysis(file_path=str(tmp_path / "v.mp4"), duration=8,
                              segments=[SpeechSegment(text="Hello.", start=1, end=2)])
    monkeypatch.setattr("clipflow.source.dialogue.whisper.SourceDialogueTranscriber", lambda cache: SimpleNamespace(
        transcribe=lambda path: analysis, close=lambda: None))
    assert transcribe_document(tmp_path / "v.mp4", cache_dir=tmp_path) == analysis.model_dump()
    with pytest.raises(ValueError, match="different source"):
        transcribe_document(tmp_path / "other.mp4", cache_dir=tmp_path)
