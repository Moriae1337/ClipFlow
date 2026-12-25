import threading

import pytest

# Imported before any test patches clipflow.source.catalog: these modules bind SourceCatalog at import time.
from clipflow.source import preparation
from clipflow.source.dialogue import whisper


class FakeCatalog:
    snapshots: dict = {}
    saved: list = []

    def __init__(self, path):
        self.connection = object()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def get_source_analysis(self, source_id, version):
        return self.snapshots.get(source_id)


@pytest.fixture
def catalog(monkeypatch, tmp_path):
    FakeCatalog.snapshots, FakeCatalog.saved = {}, []
    monkeypatch.setattr("clipflow.source.catalog.catalog_store.SourceCatalog", FakeCatalog)
    monkeypatch.setattr("clipflow.source.catalog.catalog_cache.fingerprint_source", lambda path: "src")
    path = tmp_path / "catalog.sqlite3"
    path.write_bytes(b"")
    return path


def test_ensure_shots_reuses_the_catalog_and_indexes_only_a_new_source(monkeypatch, catalog):
    from clipflow.source import preparation as indexing

    calls = []

    def index(video, path):
        calls.append(video)
        FakeCatalog.snapshots["src"] = dict(shots=[1, 2])

    monkeypatch.setattr(indexing, "index_source", index)
    assert preparation.ensure_shots("v.mp4", catalog) == dict(shots=[1, 2]) and calls == ["v.mp4"]
    assert preparation.ensure_shots("v.mp4", catalog) == dict(shots=[1, 2]) and calls == ["v.mp4"]


def test_prepare_source_keeps_shots_of_a_source_without_speech(monkeypatch, catalog):
    from clipflow.source import preparation as dialogue_generation

    FakeCatalog.snapshots["src"] = dict(shots=[1, 2, 3])

    def silent(*args, **kwargs):
        raise ValueError("Source has no readable dialogue audio")

    monkeypatch.setattr(dialogue_generation, "transcribe_document", silent)
    result = preparation.prepare_source("v.mp4", catalog)
    assert (result["shots"], result["lines"], result["transcript"]) == (3, 0, "Source has no readable dialogue audio")
    assert set(result["seconds"]) == {"shots", "transcript"}


def test_ensure_transcript_caches_beside_the_catalog_and_stores_it(monkeypatch, catalog):
    from clipflow.source import preparation as dialogue_generation

    seen = {}
    document = dict(segments=[dict(start=0.0, end=1.0, text="hi", words=[])], language="uk", duration=5.0)

    def transcribe(video, *, cache_dir):
        seen.update(cache_dir=cache_dir)
        return document

    monkeypatch.setattr(dialogue_generation, "transcribe_document", transcribe)
    monkeypatch.setattr("clipflow.core.contracts.sound.speech.SpeechAnalysis.model_validate", lambda doc: doc)
    monkeypatch.setattr("clipflow.source.preparation.validate_transcript", lambda analysis: None)
    monkeypatch.setattr("clipflow.source.dialogue.transcript_store.save_transcript", lambda connection, source_id, analysis: "src:t")
    assert preparation.ensure_transcript("v.mp4", catalog) == (document, "src:t")
    assert seen == dict(cache_dir=catalog.resolve().parent / "speech-cache")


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

    def shots(path, catalog):
        if card:
            assert heard.wait(10)
        order.append("shots")
        return {"shots": [1, 2]}

    monkeypatch.setattr(whisper.FasterWhisperEngine, "has_cuda", lambda self: card)
    monkeypatch.setattr(preparation, "transcribe_document", transcribe)
    monkeypatch.setattr(preparation, "ensure_shots", shots)
    monkeypatch.setattr(preparation, "ensure_transcript", lambda *_: ({"segments": [{"text": "Go."}]}, "id"))

    result = preparation.prepare_source(video, tmp_path / "catalog.sqlite")
    assert (result["shots"], result["lines"]) == (2, 1)
    assert order == (["speech", "shots"] if card else ["shots"])
