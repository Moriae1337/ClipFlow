"""Dialogue jobs persist validated transcripts before model selection."""

import json
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import pytest
from tests.helpers.catalog_fixtures import library as library
from tests.e2e.test_editing_dialogue_generation import Provider
from tests.e2e.test_editing_dialogue_generation import generation as generation
from tests.integration.dialogue.test_editing_dialogue_timing import prepared as prepared

from clipflow.contracts.speech import SpeechAnalysis


def read_rows(path, sql, parameters=()):
    with closing(sqlite3.connect(path)) as connection:
        return connection.execute(sql, parameters).fetchall()


def test_resume_reuses_transcript_id_and_search_rows_without_model_calls(generation):
    run, args, _ = generation
    provider = Provider()
    state_path = args["output_path"].with_suffix(".catalog-job") / "state.json"

    first = run(**args, provider=provider, max_model_dispatches=0)
    state = json.loads(state_path.read_text())
    assert first["status"] == "budget_exhausted"
    assert "transcript_id" in state
    transcript_id = state["transcript_id"]
    expected = json.loads(args["transcript_path"].read_text())
    stored = read_rows(args["catalog_path"], "SELECT transcript_id,original_json FROM transcripts")
    assert [(key, json.loads(document)) for key, document in stored] == [(transcript_id, expected)]
    assert state["identity"]["version"] == 3
    before = read_rows(args["catalog_path"], "SELECT * FROM speech_search ORDER BY rowid")
    assert len(before) == len(expected["segments"])

    again = run(**args, provider=provider, max_model_dispatches=0)

    assert again["new_model_dispatches"] == 0 and not provider.requests
    assert json.loads(state_path.read_text())["transcript_id"] == transcript_id
    assert read_rows(args["catalog_path"], "SELECT count(*) FROM transcripts") == [(1,)]
    assert read_rows(args["catalog_path"], "SELECT * FROM speech_search ORDER BY rowid") == before


def test_transcript_is_committed_and_save_connection_closed_before_model_call(generation, monkeypatch):
    from clipflow.application.editing import dialogue_generation as coordinator

    run, args, _ = generation
    connections = []
    original_save = coordinator.save_transcript

    def save(connection, source_id, analysis):
        connections.append(connection)
        return original_save(connection, source_id, analysis)

    class InspectingProvider(Provider):
        def generate(self, request, repair_hint=None):
            assert request.response_schema.__name__ == "DialogueMomentSelection"
            assert connections
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                connections[-1].execute("SELECT 1")
            assert read_rows(args["catalog_path"], "SELECT count(*) FROM transcripts") == [(1,)]
            assert read_rows(
                args["catalog_path"],
                "SELECT segment_index FROM speech_search WHERE speech_search MATCH ?",
                ("fight",),
            ) == [(2,)]
            self.requests.append(request)
            return json.dumps(dict(status="insufficient_context", moments=[]))

    from clipflow.application import generate

    monkeypatch.setattr(coordinator, "save_transcript", save)
    monkeypatch.setattr(generate, "catalog_edit", lambda *a, **k: dict(
        status="planned", model_dispatches=0, new_model_dispatches=0))
    provider = InspectingProvider()
    result = run(**args, provider=provider, max_model_dispatches=8)
    assert result["music_only"]["dialogue"]["status"] == "no_usable_voice"
    assert len(provider.requests) == 1


@pytest.mark.parametrize("corruption", ["duration", "segment_order", "word_bounds", "probability"])
def test_invalid_transcript_fails_before_storage_or_model_calls(generation, corruption):
    run, args, _ = generation
    analysis = SpeechAnalysis.model_validate_json(args["transcript_path"].read_text())
    if corruption == "duration":
        analysis.duration = 0
    elif corruption == "segment_order":
        analysis.segments[1].start = 0.5
    elif corruption == "word_bounds":
        analysis.segments[0].words[0].end = 3
    else:
        analysis.segments[0].words[0].probability = 2
    args["transcript_path"].write_text(analysis.model_dump_json())
    provider = Provider()

    with pytest.raises(ValueError, match="timestamp|bounds"):
        run(**args, provider=provider, max_model_dispatches=8)

    assert not provider.requests
    for table in ("transcripts", "speech_segments", "speech_search"):
        assert read_rows(args["catalog_path"], f"SELECT count(*) FROM {table}") == [(0,)]


def test_database_failure_prevents_model_calls_and_rolls_back_new_rows(generation):
    run, args, _ = generation
    with closing(sqlite3.connect(args["catalog_path"])) as connection:
        connection.execute(
            """CREATE TRIGGER reject_ingestion BEFORE INSERT ON speech_segments
               WHEN new.segment_index=1 BEGIN SELECT RAISE(ABORT, 'ingestion rejected'); END"""
        )
        connection.commit()
    provider = Provider()

    with pytest.raises(sqlite3.IntegrityError, match="ingestion rejected"):
        run(**args, provider=provider, max_model_dispatches=8)

    assert not provider.requests
    for table in ("transcripts", "speech_segments", "speech_search"):
        assert read_rows(args["catalog_path"], f"SELECT count(*) FROM {table}") == [(0,)]


def test_fresh_recognition_is_saved_without_an_imported_transcript(generation, monkeypatch):
    run, args, _ = generation
    analysis = SpeechAnalysis.model_validate_json(args["transcript_path"].read_text())
    args = {key: value for key, value in args.items() if key != "transcript_path"}
    calls = []
    service = SimpleNamespace(
        transcribe_sources=lambda paths: calls.append(paths) or {str(args["video_path"]): analysis},
        close=lambda: calls.append("closed"),
    )
    monkeypatch.setattr("clipflow.bootstrap.create_dialogue_preparation_service", lambda cache: service)

    result = run(**args, provider=Provider(), max_model_dispatches=0)

    assert result["status"] == "budget_exhausted"
    assert calls == [[args["video_path"]], "closed"]
    stored = read_rows(args["catalog_path"], "SELECT original_json FROM transcripts")
    assert len(stored) == 1 and json.loads(stored[0][0]) == analysis.model_dump(mode="json")


def test_resume_after_state_write_failure_reuses_committed_transcript(generation, monkeypatch):
    from clipflow.application.editing.job import CatalogJob

    run, args, _ = generation
    original_save = CatalogJob.save
    interrupted = False

    def save(job):
        nonlocal interrupted
        if job.state.get("transcript_id") and not interrupted:
            interrupted = True
            raise OSError("interrupted transcript manifest")
        return original_save(job)

    monkeypatch.setattr(CatalogJob, "save", save)
    provider = Provider()
    with pytest.raises(OSError, match="interrupted transcript manifest"):
        run(**args, provider=provider, max_model_dispatches=0)
    before = read_rows(args["catalog_path"], "SELECT transcript_id FROM transcripts")
    assert len(before) == 1

    result = run(**args, provider=provider, max_model_dispatches=0)

    assert result["status"] == "budget_exhausted" and not provider.requests
    assert read_rows(args["catalog_path"], "SELECT transcript_id FROM transcripts") == before
    assert read_rows(args["catalog_path"], "SELECT count(*) FROM speech_search") == [(4,)]


def test_mismatched_saved_revision_blocks_resume(generation):
    run, args, _ = generation
    provider = Provider()
    run(**args, provider=provider, max_model_dispatches=0)
    state_path = args["output_path"].with_suffix(".catalog-job") / "state.json"
    state = json.loads(state_path.read_text())
    state["transcript_id"] = "different-revision"
    state_path.write_text(json.dumps(state))

    with pytest.raises(ValueError, match="Stored transcript revision changed"):
        run(**args, provider=provider, max_model_dispatches=8)
    assert not provider.requests


def test_old_job_version_is_rejected_without_rewriting_state(generation):
    run, args, _ = generation
    provider = Provider()
    run(**args, provider=provider, max_model_dispatches=0)
    state_path = args["output_path"].with_suffix(".catalog-job") / "state.json"
    state = json.loads(state_path.read_text())
    state["identity"]["version"] = 2
    state_path.write_text(json.dumps(state))
    before = state_path.read_bytes()

    with pytest.raises(ValueError, match="inputs changed; use a new output"):
        run(**args, provider=provider, max_model_dispatches=8)
    assert state_path.read_bytes() == before
    assert not provider.requests
