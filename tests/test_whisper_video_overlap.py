"""Early transcripts overlap video work without changing ordered dialogue binding."""

from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

from clipflow.application import generate
from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.music import MusicAnalysis
from clipflow.contracts.plan import EditPlan
from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.dialogue.preparation.service import DialoguePreparationService


def transcript(path):
    return SpeechAnalysis(file_path=str(path), duration=8, segments=[
        SpeechSegment(text="Hello.", start=1, end=2),
    ])




def test_transcripts_bind_in_original_scene_order_without_recognition_twice(tmp_path):
    calls = []
    class Transcriber:
        def transcribe(self, path):
            calls.append(path)
            return transcript(path)
    voice_only, visual = tmp_path / "voice.mp4", tmp_path / "visual.mp4"
    scenes = [CandidateSegment(asset_id="visual_2", file_path=str(visual), source_start=0, source_end=8)]
    service = DialoguePreparationService(Transcriber())
    prepared = service.transcribe_sources([voice_only, visual, voice_only])
    options = service.prepare([voice_only, visual], scenes, max_phrase_duration=5, transcripts=prepared)
    assert calls == [str(voice_only.resolve()), str(visual.resolve())]
    assert [option.source_id for option in options] == ["visual_2", "source_01"]
    assert [option.cue_id for option in options] == ["dialogue_00_0000", "dialogue_01_0000"]
    assert [option.source_video_path for option in options] == [str(visual.resolve()), str(voice_only.resolve())]
    expected = DialoguePreparationService(Transcriber()).prepare([voice_only, visual], scenes, max_phrase_duration=5)
    assert options == expected


def test_recognition_errors_are_replayed_in_scene_source_order(tmp_path):
    first, second = tmp_path / "voice.mp4", tmp_path / "visual.mp4"
    class Transcriber:
        def transcribe(self, path):
            raise RuntimeError(Path(path).name)
    service = DialoguePreparationService(Transcriber())
    prepared = service.transcribe_sources([first, second])
    scenes = [CandidateSegment(asset_id="v", file_path=str(second), source_start=0, source_end=8)]
    with pytest.raises(RuntimeError, match="visual.mp4"):
        service.prepare([first, second], scenes, max_phrase_duration=5, transcripts=prepared)














def test_stop_signal_prevents_another_source(tmp_path):
    stopped, calls = Event(), []
    class Transcriber:
        def transcribe(self, path):
            calls.append(path)
            stopped.set()
            return transcript(path)
    service = DialoguePreparationService(Transcriber())
    result = service.transcribe_sources([tmp_path / "first", tmp_path / "second"], should_stop=stopped.is_set)
    assert len(result) == len(calls) == 1








def test_engine_close_releases_model_and_keeps_cpu_fallback(monkeypatch):
    import weakref
    from clipflow.dialogue.adapters.whisper import FasterWhisperEngine
    class Model:
        pass
    engine = FasterWhisperEngine()
    engine._model = Model()
    reference = weakref.ref(engine._model)
    engine._initialized, engine._device = True, "cpu"
    engine.close()
    assert reference() is None and not engine._initialized
    devices = []
    monkeypatch.setattr(engine, "_has_cuda", lambda: True)
    monkeypatch.setattr(engine, "_load_model", devices.append)
    engine.lazy_load()
    assert devices == ["cpu"]


def test_transcriber_close_leaves_injected_engine_alive(monkeypatch):
    from clipflow.dialogue.adapters import whisper as transcription
    calls = []
    engine = SimpleNamespace(close=lambda: calls.append("close"))
    injected = transcription.SourceDialogueTranscriber(engine=engine)
    injected.close()
    assert calls == []
    monkeypatch.setattr(transcription, "FasterWhisperEngine", lambda **kwargs: engine)
    owned = transcription.SourceDialogueTranscriber()
    owned.close()
    assert calls == ["close"]








@pytest.mark.parametrize("chained", [False, True])
def test_deferred_errors_do_not_retain_failed_inference_frames(tmp_path, chained):
    import gc
    import weakref
    class Model:
        pass
    class Transcriber:
        def __init__(self):
            self.model = Model()
        def transcribe(self, path):
            native_model = self.model
            if chained:
                try:
                    raise ValueError("native inference failed")
                except ValueError as error:
                    raise RuntimeError("recognition failed") from error
            raise RuntimeError("recognition failed")
        def close(self):
            self.model = None
    transcriber = Transcriber()
    reference = weakref.ref(transcriber.model)
    service = DialoguePreparationService(transcriber)
    prepared = service.transcribe_sources([tmp_path / "source.mp4"])
    service.close()
    gc.collect()
    assert reference() is None, "deferred native traceback retained the released model"
    with pytest.raises(RuntimeError, match="recognition failed") as caught:
        service.prepare([tmp_path / "source.mp4"], [], max_phrase_duration=5, transcripts=prepared)
    if chained:
        assert isinstance(caught.value.__cause__, ValueError)


