import threading

import pytest

# Imported before any test patches clipflow.catalog: these modules bind SourceCatalog at import time.
from clipflow.application.editing import dialogue_generation  # noqa: F401
from clipflow.application.sources import indexing, preparation  # noqa: F401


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
    monkeypatch.setattr("clipflow.catalog.SourceCatalog", FakeCatalog)
    monkeypatch.setattr("clipflow.catalog.fingerprint_source", lambda path: "src")
    path = tmp_path / "catalog.sqlite3"
    path.write_bytes(b"")
    return path


def test_ensure_shots_reuses_the_catalog_and_indexes_only_a_new_source(monkeypatch, catalog):
    from clipflow.application.sources import indexing

    calls = []

    def index(video, path):
        calls.append(video)
        FakeCatalog.snapshots["src"] = dict(shots=[1, 2])

    monkeypatch.setattr(indexing, "index_source", index)
    assert preparation.ensure_shots("v.mp4", catalog) == dict(shots=[1, 2]) and calls == ["v.mp4"]
    assert preparation.ensure_shots("v.mp4", catalog) == dict(shots=[1, 2]) and calls == ["v.mp4"]


def test_prepare_source_keeps_shots_of_a_source_without_speech(monkeypatch, catalog):
    from clipflow.application.editing import dialogue_generation

    FakeCatalog.snapshots["src"] = dict(shots=[1, 2, 3])

    def silent(*args, **kwargs):
        raise ValueError("Source has no readable dialogue audio")

    monkeypatch.setattr(dialogue_generation, "load_or_transcribe_dialogue_document", silent)
    result = preparation.prepare_source("v.mp4", catalog)
    assert (result["shots"], result["lines"], result["transcript"]) == (3, 0, "Source has no readable dialogue audio")
    assert set(result["seconds"]) == {"shots", "transcript"}


def test_ensure_transcript_caches_beside_the_catalog_and_stores_it(monkeypatch, catalog):
    from clipflow.application.editing import dialogue_generation

    seen = {}
    document = dict(segments=[dict(start=0.0, end=1.0, text="hi", words=[])], language="uk", duration=5.0)

    def transcribe(video, transcript_path, *, cache_dir, source_path_str):
        seen.update(cache_dir=cache_dir, source=source_path_str)
        return document

    monkeypatch.setattr(dialogue_generation, "load_or_transcribe_dialogue_document", transcribe)
    monkeypatch.setattr("clipflow.contracts.speech.SpeechAnalysis.model_validate", lambda doc: doc)
    monkeypatch.setattr("clipflow.dialogue.preparation.validation.validate_transcript", lambda analysis: None)
    monkeypatch.setattr("clipflow.dialogue.store.save_transcript", lambda connection, source_id, analysis: "src:t")
    assert preparation.ensure_transcript("v.mp4", catalog) == (document, "src:t")
    assert seen == dict(cache_dir=catalog.resolve().parent / "speech-cache", source="src")


def test_jobs_prepare_source_runs_in_background(monkeypatch, tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    release = threading.Event()
    calls = []

    def slow(video, catalog):
        calls.append(video)
        release.wait(5)
        return dict(shots=3, lines=2, transcript="ready", seconds=dict(shots=1.0, transcript=2.0))

    monkeypatch.setattr(preparation, "prepare_source", slow)
    jobs = EditJobs(Workspace(tmp_path), operations=object())
    assert jobs.prepare_source("v.mp4")["state"] == "preparing"
    assert jobs.prepare_source("v.mp4")["state"] == "preparing"
    release.set()
    for _ in range(100):
        state = jobs.prepare_source("v.mp4")
        if state["state"] != "preparing":
            break
        threading.Event().wait(0.05)
    assert state["state"] == "done" and (state["shots"], state["lines"]) == (3, 2) and len(calls) == 1


def test_jobs_prepare_source_retries_after_a_failure(monkeypatch, tmp_path):
    from clipflow.application.mcp.jobs import EditJobs
    from clipflow.application.mcp.workspace import Workspace

    (tmp_path / "v.mp4").write_bytes(b"v")
    results = [ValueError("decode failed"), dict(shots=1, lines=0, transcript="ready", seconds={})]

    def flaky(video, catalog):
        result = results.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(preparation, "prepare_source", flaky)
    jobs = EditJobs(Workspace(tmp_path), operations=object())

    def settle():
        for _ in range(100):
            state = jobs.prepare_source("v.mp4")
            if state["state"] != "preparing":
                return state
            threading.Event().wait(0.05)

    assert settle() == dict(state="failed", video=str((tmp_path / "v.mp4").resolve()), error="ValueError: decode failed")
    assert settle()["state"] == "done"
