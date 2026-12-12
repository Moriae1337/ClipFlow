"""Source preparation with local transcripts instead of model execution."""

import pytest

from clipflow.contracts.media import CandidateSegment
from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment


def test_preparation_keeps_sources_without_visual_candidates(tmp_path):
    from clipflow.dialogue.preparation.service import DialoguePreparationService

    visual = tmp_path / "visual.mp4"
    voice_only = tmp_path / "voice-only.mp4"

    class Transcriber:
        def transcribe(self, video_path):
            return SpeechAnalysis(file_path=video_path, duration=5, segments=[
                SpeechSegment(text="Hello.", start=1, end=2),
            ])

    candidates = [CandidateSegment(asset_id=name, file_path=str(visual), source_start=0, source_end=3)
                  for name in ("z_source", "a_source")]
    options = DialoguePreparationService(Transcriber()).prepare(
        [voice_only, visual, voice_only], candidates, max_phrase_duration=5,
    )
    assert [item.source_video_path for item in options] == [str(visual.resolve()), str(voice_only.resolve())]
    assert [item.source_id for item in options] == ["a_source", "source_01"]
    assert [item.cue_id for item in options] == ["dialogue_00_0000", "dialogue_01_0000"]
    assert [item.text for item in options] == ["Hello.", "Hello."]
    assert [(item.source_start, item.source_end) for item in options] == pytest.approx([(0.88, 2.18)] * 2)


def test_preparation_preserves_missing_audio_and_recognition_error(tmp_path):
    from clipflow.dialogue.preparation.service import DialoguePreparationService

    class NoAudio:
        def transcribe(self, video_path):
            return None

    class FailedRecognition:
        def transcribe(self, video_path):
            raise RuntimeError("recognition failed")

    sources = [tmp_path / "source.mp4"]
    assert DialoguePreparationService(NoAudio()).prepare(sources, [], max_phrase_duration=5) == []
    with pytest.raises(RuntimeError, match="recognition failed"):
        DialoguePreparationService(FailedRecognition()).prepare(sources, [], max_phrase_duration=5)


