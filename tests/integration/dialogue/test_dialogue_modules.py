"""Feature dialogue operations without optional models or media processes."""

import subprocess
import sys
from types import SimpleNamespace

import pytest

from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.dialogue.models import DialogueOption, IsolatedDialogue


def test_canonical_preparation_and_serialization_keep_cues_and_private_paths(tmp_path):
    from clipflow.dialogue.preparation.phrases import dialogue_options_for_llm
    from clipflow.dialogue.preparation.service import prepare_dialogue_options

    class Transcriber:
        def transcribe(self, path):
            return SpeechAnalysis(file_path=path, duration=10, segments=[
                SpeechSegment(text="Hello.", start=1, end=2),
                SpeechSegment(text="Goodbye.", start=4, end=5),
            ])

    options = prepare_dialogue_options([(str(tmp_path / "private.mp4"), ["asset"])], transcriber=Transcriber())
    values = dialogue_options_for_llm(options)
    assert [value["cue_id"] for value in values] == ["dialogue_00_0000", "dialogue_00_0001"]
    assert [(value["source_start"], value["source_end"]) for value in values] == [(0.88, 2.18), (3.88, 5.18)]
    assert values[0]["source_transcript"] == [
        {"segment_index": 0, "start": 1.0, "end": 2.0, "text": "Hello.", "boundary_status": "closed"},
        {"segment_index": 1, "start": 4.0, "end": 5.0, "text": "Goodbye.", "boundary_status": "closed"},
    ]
    assert "source_transcript" not in values[1]
    assert all("source_video_path" not in value for value in values)


def test_feature_preparation_import_has_no_legacy_audio_or_optional_engines():
    code = """
import sys
from clipflow.dialogue.preparation.service import DialoguePreparationService
assert not any(name in sys.modules for name in (
    'clipflow.dialogue.compatibility', 'faster_whisper', 'demucs',
    'clipflow.dialogue.adapters.whisper', 'clipflow.infrastructure.cache',
))
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_selected_isolation_is_replaceable_and_keeps_option_order(tmp_path):
    from clipflow.dialogue.voice import isolate_selected_dialogue

    options = [DialogueOption(name, "asset", "Hello.", 1, 2, "source.mp4", 10, .9)
               for name in ("first", "second", "third")]

    class Separator:
        def isolate(self, selected, output_dir):
            assert [option.cue_id for option in selected] == ["first", "third"]
            return {option.cue_id: IsolatedDialogue(str(output_dir / option.cue_id), .8, 1.8)
                    for option in selected}

    results = isolate_selected_dialogue(options, ["third", "missing", "first", "first"], tmp_path, separator=Separator())
    assert list(results) == ["first", "third"]
    assert results["first"].source_start == .8


@pytest.mark.parametrize("cuda_available,expected_device", [(True, "cuda"), (False, "cpu")])
def test_demucs_adapter_preserves_context_offsets_and_skips_failed_phrase(
    tmp_path, monkeypatch, cuda_available, expected_device,
):
    from clipflow.dialogue.adapters.demucs import DemucsDialogueSeparator

    commands, saved = [], []

    class Separator:
        samplerate = 44100

        def __init__(self, model, device):
            assert model == "htdemucs"
            assert device == expected_device

        def separate_audio_file(self, path):
            if "failed" in path:
                raise RuntimeError("bad audio")
            return None, {"vocals": "voice tensor"}

    monkeypatch.setitem(sys.modules, "demucs.api", SimpleNamespace(
        Separator=Separator, save_audio=lambda data, path, samplerate: saved.append((data, path, samplerate)),
    ))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: cuda_available),
    ))
    options = [DialogueOption("good", "asset", "Hello.", .2, 1, "source.mp4", 1.4, .9),
               DialogueOption("failed", "asset", "Hello.", 2, 3, "source.mp4", 10, .9)]
    results = DemucsDialogueSeparator(runner=commands.append).isolate(options, tmp_path)
    assert list(results) == ["good"]
    assert (results["good"].source_start, results["good"].source_end) == (.2, 1)
    assert commands[0][2:4] == ["-ss", "0.000"]
    assert commands[0][6:8] == ["-t", "1.400"]
    assert commands[1][2:4] == ["-ss", "1.200"]
    assert saved == [("voice tensor", str(tmp_path / "good_voice.wav"), 44100)]


def test_transcription_adapter_uses_warm_cache_without_audio_extraction(tmp_path, monkeypatch):
    from clipflow.dialogue.adapters.whisper import SourceDialogueTranscriber
    from clipflow.infrastructure.cache import VideoAnalysisCache

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source identity")
    cache = VideoAnalysisCache(tmp_path / "cache")
    transcriber = SourceDialogueTranscriber(cache=cache, language="uk")
    analysis = SpeechAnalysis(file_path=str(source), duration=3, segments=[SpeechSegment(text="Hi.", start=1, end=2)])
    cache.speech_for(source, transcriber.engine.transcription_settings("uk", word_timestamps=True), lambda: analysis)
    monkeypatch.setattr(transcriber, "_transcribe", lambda path: pytest.fail("warm cache must avoid inference"))
    assert transcriber.transcribe(str(source)).model_dump() == analysis.model_dump()


def test_preparation_uses_injected_transcriber():
    from clipflow.dialogue.preparation.service import prepare_dialogue_options

    class Transcriber:
        def __init__(self, cache, language):
            assert language == "uk"

        def transcribe(self, path):
            return SpeechAnalysis(file_path=path, duration=3, segments=[SpeechSegment(text="Hi.", start=1, end=2)])

    transcriber = Transcriber(cache=None, language="uk")
    assert prepare_dialogue_options([("source.mp4", [])], transcriber=transcriber)[0].cue_id == "dialogue_00_0000"


def test_transcription_unreadable_audio_is_skipped_but_recognition_errors_propagate(tmp_path):
    from clipflow.dialogue.adapters.whisper import SourceDialogueTranscriber

    def unreadable(command):
        raise RuntimeError("no audio stream")

    class Engine:
        def extract_speech_timestamps(self, path, language, word_timestamps):
            raise RuntimeError("recognition failure")

    assert SourceDialogueTranscriber(runner=unreadable, engine=Engine()).transcribe("source.mp4") is None
    with pytest.raises(RuntimeError, match="recognition failure"):
        SourceDialogueTranscriber(runner=lambda command: None, engine=Engine()).transcribe("source.mp4")


def test_default_command_runner_controls_transcription(monkeypatch):
    from clipflow.dialogue.adapters import whisper

    def unreadable(command):
        raise RuntimeError("no audio stream")

    monkeypatch.setattr(whisper, "_run", unreadable)
    assert whisper.SourceDialogueTranscriber().transcribe("source.mp4") is None


def test_canonical_isolation_does_not_touch_separator_when_selection_is_empty(tmp_path):
    from clipflow.dialogue.voice import isolate_selected_dialogue
    from clipflow.tracing import trace_run

    class Separator:
        def isolate(self, selected, output_dir):
            pytest.fail("unknown selection must not load separation dependencies")

    with trace_run("dialogue") as trace:
        assert isolate_selected_dialogue([], ["unknown"], tmp_path, separator=Separator()) == {}
    entry = next(entry for entry in trace.spans if entry.name == "audio.isolate_selected_dialogue")
    assert entry.attributes == {"requested_phrases": 1, "matched_phrases": 0, "isolated_phrases": 0}


def test_prepare_dialogue_options_generates_unique_cue_ids_for_word_subspans():
    from clipflow.contracts.speech import WordTimestamp
    from clipflow.dialogue.preparation.service import prepare_dialogue_options

    class Transcriber:
        def transcribe(self, path):
            return SpeechAnalysis(
                file_path=path,
                duration=8.0,
                segments=[
                    SpeechSegment(
                        text="Wait. I understand.",
                        start=1.0,
                        end=4.0,
                        words=[
                            WordTimestamp(word="Wait.", start=1.0, end=1.5),
                            WordTimestamp(word="I", start=2.0, end=2.3),
                            WordTimestamp(word="understand.", start=2.4, end=3.5),
                        ],
                    )
                ],
            )

    options = prepare_dialogue_options([("source.mp4", ["asset"])], transcriber=Transcriber())
    assert [(o.cue_id, o.text) for o in options] == [
        ("dialogue_00_0000", "Wait. I understand."),
        ("dialogue_00_0000_w0000_0001", "Wait."),
        ("dialogue_00_0000_w0001_0003", "I understand."),
    ]

