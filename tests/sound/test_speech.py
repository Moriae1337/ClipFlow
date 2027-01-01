import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from clipflow.sound.speech.transcripts import (
    SpeechAnalysis,
    SpeechSegment,
    WordTimestamp,
    open_transcripts,
    recognize_speech,
    save_transcript,
    transcript_snapshot,
)


@pytest.fixture
def connection(tmp_path):
    with open_transcripts(tmp_path / "library.sqlite3") as catalog:
        yield catalog


@pytest.fixture
def analysis():
    return SpeechAnalysis(
        file_path="source.mp4",
        language="en",
        duration=10,
        segments=[
            SpeechSegment(
                text="I will return.",
                start=1,
                end=2,
                words=[
                    WordTimestamp(word="I", start=1, end=1.2, probability=0.8),
                    WordTimestamp(word=" will return.", start=1.3, end=2, probability=0.9),
                ],
            ),
            SpeechSegment(text="I will wait.", start=4.25, end=5.75),
        ],
    )


def test_changed_words_create_a_new_revision_and_retain_the_original(connection, analysis):
    first = save_transcript(connection, "source", analysis)
    revised = analysis.model_copy(deep=True)
    revised.segments[0].text = "We will return."
    revised.segments[0].words[0].word = "We"
    revised.segments[0].words[1].word = " will return."
    second = save_transcript(connection, "source", revised)
    assert second != first
    rows = connection.execute("SELECT transcript_id,original_json FROM transcripts").fetchall()
    assert {key: json.loads(value) for key, value in rows} == {
        first: analysis.model_dump(mode="json"),
        second: revised.model_dump(mode="json"),
    }
    assert transcript_snapshot(connection, "source") == (second, revised)


def test_transcription_preserves_words_on_the_source_clock(tmp_path, monkeypatch):
    from clipflow.sound.speech import transcripts
    from clipflow.sound.speech.transcripts import transcribe_document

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

    monkeypatch.setattr(transcripts, "run_checked", extract)
    monkeypatch.setattr(transcripts, "_cuda_visible", lambda: False)
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(
        WhisperModel=lambda name, **settings: SimpleNamespace(transcribe=recognize)))
    first = transcribe_document(video)
    assert first.file_path == str(video.resolve()) and first.segments[0].text == "Hello."
    word, = first.segments[0].words
    assert (word.word, word.start, word.end) == ("Hello.", 1.2, 1.8)
    assert len(commands) == 1 and commands[0][4] == str(video.resolve())


@pytest.mark.parametrize("readable", [False, True])
def test_transcription_distinguishes_missing_audio_from_a_failed_model(tmp_path, monkeypatch, readable):
    from clipflow.sound.speech import transcripts
    from clipflow.sound.speech.transcripts import transcribe_document

    video = tmp_path / "video.mp4"
    video.touch()

    def extract(command):
        if not readable:
            raise RuntimeError("no audio stream")

    def recognize(path):
        raise RuntimeError("recognition failure")

    monkeypatch.setattr(transcripts, "run_checked", extract)
    monkeypatch.setattr(transcripts, "recognize_speech", recognize)
    error, message = (RuntimeError, "recognition failure") if readable else (ValueError, "no readable dialogue audio")
    with pytest.raises(error, match=message):
        transcribe_document(video)


def _whisper_backend(monkeypatch, model):
    from clipflow.sound.speech import transcripts as speech

    monkeypatch.setattr(speech, "_configure_cuda_libraries", lambda: None)
    monkeypatch.setitem(sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 1))
    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=model))


@pytest.mark.parametrize("cpu_fails", [True, False])
def test_whisper_cuda_initialization_retries_cpu_once(monkeypatch, cpu_fails, caplog):
    devices = []

    def model(name, *, device, compute_type):
        devices.append((device, compute_type))
        if device == "cuda":
            raise RuntimeError("Library cublas64_12.dll is not found or cannot be loaded")
        if cpu_fails:
            raise RuntimeError("CPU initialization failed")
        return SimpleNamespace(transcribe=lambda *args, **options: ([], SimpleNamespace(language="en", duration=1)))

    _whisper_backend(monkeypatch, model)
    if cpu_fails:
        with pytest.raises(RuntimeError, match="CPU initialization failed"):
            recognize_speech(Path("source.wav"))
    else:
        recognize_speech(Path("source.wav"))
    assert devices == [("cuda", "float16"), ("cpu", "int8")]
    assert "CPU fallback" in caplog.text
