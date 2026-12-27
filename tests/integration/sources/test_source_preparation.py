import threading

import pytest

from clipflow.core.contracts.media import CandidateSegment
from clipflow.core.contracts.sound.speech import SpeechAnalysis, SpeechSegment
from clipflow.source import preparation
from clipflow.source.catalog.catalog_store import SourceCatalog
from clipflow.source.dialogue import whisper
from clipflow.source.dialogue.transcript_store import get_transcript, latest_transcript_id
from clipflow.source.scenes.shot_windows import window_version


@pytest.fixture
def indexed(tmp_path):
    video, catalog = tmp_path / "v.mp4", tmp_path / "catalog.sqlite3"
    video.write_bytes(b"video")
    shots = [CandidateSegment(asset_id="v", file_path=str(video), source_start=i, source_end=i + 1)
             for i in range(3)]
    with SourceCatalog(catalog) as database:
        source_id = database.import_source(video, shots, analysis_version=window_version())
    return video, catalog, source_id


def test_prepare_source_keeps_shots_of_a_source_without_speech(monkeypatch, indexed):
    video, catalog, _ = indexed

    def silent(*args, **kwargs):
        raise ValueError("Source has no readable dialogue audio")

    monkeypatch.setattr(preparation, "transcribe_document", silent)
    result = preparation.prepare_source(video, catalog)
    assert (result["shots"], result["lines"], result["transcript"]) == (3, 0, "Source has no readable dialogue audio")
    assert set(result["seconds"]) == {"shots", "transcript"}


def test_prepare_source_caches_beside_the_catalog_and_stores_speech(monkeypatch, indexed):
    video, catalog, source_id = indexed
    analysis = SpeechAnalysis(file_path=str(video), duration=3, segments=[
        SpeechSegment(start=0, end=1, text="Hi."), SpeechSegment(start=1, end=2, text=" ")
    ])

    def transcribe(path, *, cache_dir):
        assert cache_dir == catalog.parent / "speech-cache"
        return analysis

    monkeypatch.setattr(preparation, "transcribe_document", transcribe)
    assert preparation.prepare_source(video, catalog)["lines"] == 1
    with SourceCatalog(catalog) as database:
        revision = latest_transcript_id(database.connection, source_id)
        assert get_transcript(database.connection, revision) == analysis


def test_lines_report_a_preparing_transcript_instead_of_failing(monkeypatch, tmp_path):
    # Live 3702022: lines calls made while Whisper ran failed and cost two model turns.
    from clipflow.agent.jobs import EditJobs
    from clipflow.core.workspace import Workspace
    from clipflow.editing.dialogue import line_placement

    (tmp_path / "v.mp4").write_bytes(b"v")
    release = threading.Event()

    def slow(video, catalog):
        release.wait(5)
        return dict(shots=3, lines=0, transcript="ready", seconds=dict(shots=1.0, transcript=2.0))

    def missing(*args, **kwargs):
        raise ValueError("v.mp4 has no transcript; use source bounds or call prepare_source first")

    monkeypatch.setattr(preparation, "prepare_source", slow)
    monkeypatch.setattr(line_placement, "find_lines", missing)
    jobs = EditJobs(Workspace(tmp_path))
    jobs.prepare_source("v.mp4")
    report = jobs.find_lines("v.mp4", 0, 10)
    assert (report["state"], report["transcript"], report["lines"]) == ("preparing", "preparing", [])
    with pytest.raises(ValueError, match="no transcript"):
        jobs.find_lines("v.mp4", 0, 10, selections=[dict(start=0, end=1)])
    release.set()
    for _ in range(100):
        if jobs.prepare_source("v.mp4")["state"] != "preparing":
            break
        threading.Event().wait(0.05)
    with pytest.raises(ValueError, match="no transcript"):
        jobs.find_lines("v.mp4", 0, 10)


def test_jobs_prepare_source_retries_after_a_failure(monkeypatch, tmp_path):
    from clipflow.agent.jobs import EditJobs
    from clipflow.core.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    results = [ValueError("decode failed"), dict(shots=1, lines=0, transcript="ready", seconds={})]

    def flaky(video, catalog):
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(preparation, "prepare_source", flaky)
    jobs = EditJobs(Workspace(tmp_path))

    def settle():
        for _ in range(100):
            state = jobs.prepare_source("v.mp4")
            if state["state"] != "preparing":
                return state
            threading.Event().wait(0.05)

    assert settle() == dict(state="failed", video=str((tmp_path / "v.mp4").resolve()), error="ValueError: decode failed")
    assert settle()["state"] == "done"


@pytest.mark.parametrize("card", [True, False])
def test_speech_is_recognized_beside_the_shots_only_on_a_card(tmp_path, monkeypatch, card):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"video")
    heard, order = threading.Event(), []

    def transcribe(path, *, cache_dir):
        order.append("speech")
        heard.set()
        raise RuntimeError("an early problem must not stop the shots")

    def shots(path):
        if card:
            assert heard.wait(10)
        order.append("shots")
        return {"duration_seconds": 2.0}

    monkeypatch.setattr(whisper.FasterWhisperEngine, "has_cuda", lambda self: card)
    monkeypatch.setattr(preparation, "transcribe_document", transcribe)
    monkeypatch.setattr(preparation, "probe_video", shots)
    from clipflow.core.contracts.media import SourceAnalysis, SourceMotionProfile

    measured = SourceAnalysis(
        [CandidateSegment(asset_id="v", file_path=str(video), source_start=i, source_end=i + 1) for i in range(2)],
        [SourceMotionProfile(i, i + 1, 30, (), True) for i in range(2)], complete=True,
    )
    monkeypatch.setattr(preparation, "analyze_source_any_rate", lambda *_: measured)
    monkeypatch.setattr(preparation, "ensure_transcript", lambda *_: 1)

    result = preparation.prepare_source(video, tmp_path / "catalog.sqlite")
    assert (result["shots"], result["lines"]) == (2, 1)
    assert order == (["speech", "shots"] if card else ["shots"])
