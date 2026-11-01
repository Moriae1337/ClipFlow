"""Speech search preserves source identities and follows transactional writes."""

import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest

from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.dialogue.storage.store import save_transcript
from clipflow.infrastructure.migrations import MIGRATIONS, migrate


@pytest.fixture
def analysis():
    return SpeechAnalysis(
        file_path="source.mp4",
        language="en",
        duration=30,
        segments=[
            SpeechSegment(text="She's probably dead.", start=1, end=2.5),
            SpeechSegment(text="Я повернуся.", start=3, end=4),
        ],
    )


@pytest.fixture
def database(tmp_path):
    with closing(sqlite3.connect(tmp_path / "library.sqlite3")) as connection:
        migrate(connection)
        yield connection


def hits(connection, query):
    return connection.execute(
        """SELECT s.transcript_id, s.segment_index, s.text, s.start, s.end
           FROM speech_search
           JOIN speech_segments AS s
             ON s.transcript_id=speech_search.transcript_id
            AND s.segment_index=speech_search.segment_index
           WHERE speech_search MATCH ?
           ORDER BY s.transcript_id, s.segment_index""",
        (query,),
    ).fetchall()


def index_rows(connection):
    return connection.execute(
        "SELECT transcript_id,segment_index,text FROM speech_search ORDER BY transcript_id,segment_index"
    ).fetchall()


def test_v5_backfill_preserves_original_transcript_and_segment_rows(tmp_path, analysis):
    with closing(sqlite3.connect(tmp_path / "v5.sqlite3")) as connection:
        for version in range(1, 6):
            migration = MIGRATIONS[version]
            for statement in migration.statements:
                connection.execute(statement)
            if migration.after is not None:
                migration.after(connection)
        connection.execute("PRAGMA user_version=5")
        connection.commit()
        transcript_id = save_transcript(connection, "source", analysis)
        before = {
            table: connection.execute(f"SELECT * FROM {table}").fetchall()
            for table in ("transcripts", "speech_segments")
        }

        migrate(connection)

        assert connection.execute("PRAGMA user_version").fetchone() == (6,)
        assert {table: connection.execute(f"SELECT * FROM {table}").fetchall() for table in before} == before
        assert hits(connection, "dead") == [(transcript_id, 0, "She's probably dead.", 1.0, 2.5)]
        assert len(index_rows(connection)) == 2


def test_new_and_duplicate_saves_are_searchable_without_duplicate_rows(database, analysis):
    transcript_id = save_transcript(database, "source", analysis)
    assert save_transcript(database, "source", analysis) == transcript_id
    assert hits(database, "DEAD") == [(transcript_id, 0, "She's probably dead.", 1.0, 2.5)]
    assert hits(database, "ПОВЕРНУСЯ") == [(transcript_id, 1, "Я повернуся.", 3.0, 4.0)]
    assert len(index_rows(database)) == 2


@pytest.mark.parametrize("change", ["text", "segment_index", "transcript_id", "delete"])
def test_triggers_follow_segment_changes_and_rollback(database, analysis, change):
    transcript_id = save_transcript(database, "source", analysis)
    other = analysis.model_copy(update={"segments": []})
    other_id = save_transcript(database, "other", other)
    before = index_rows(database)

    database.execute("BEGIN")
    if change == "delete":
        database.execute(
            "DELETE FROM speech_segments WHERE transcript_id=? AND segment_index=0", (transcript_id,)
        )
    else:
        value = {"text": "Still alive.", "segment_index": 8, "transcript_id": other_id}[change]
        database.execute(
            f"UPDATE speech_segments SET {change}=? WHERE transcript_id=? AND segment_index=0",
            (value, transcript_id),
        )
    assert (
        index_rows(database)
        == database.execute(
            "SELECT transcript_id,segment_index,text FROM speech_segments ORDER BY transcript_id,segment_index"
        ).fetchall()
    )
    if change in ("text", "delete"):
        assert hits(database, "dead") == []
    if change == "text":
        assert hits(database, "alive") == [(transcript_id, 0, "Still alive.", 1.0, 2.5)]
    database.rollback()

    assert index_rows(database) == before
    assert hits(database, "dead") == [(transcript_id, 0, "She's probably dead.", 1.0, 2.5)]


def test_failed_segment_save_rolls_back_transcript_segments_and_index(database, analysis):
    database.execute(
        """CREATE TRIGGER reject_second_segment BEFORE INSERT ON speech_segments
           WHEN new.segment_index=1 BEGIN SELECT RAISE(ABORT, 'segment rejected'); END"""
    )
    with pytest.raises(sqlite3.IntegrityError, match="segment rejected"):
        save_transcript(database, "source", analysis)
    assert database.execute("SELECT count(*) FROM transcripts").fetchone() == (0,)
    assert database.execute("SELECT count(*) FROM speech_segments").fetchone() == (0,)
    assert index_rows(database) == []
    assert not database.in_transaction


def test_nested_save_and_index_preserve_the_callers_transaction(database, analysis):
    database.execute("BEGIN")
    save_transcript(database, "source", analysis)
    assert database.in_transaction
    assert len(hits(database, "dead")) == 1
    database.rollback()
    assert index_rows(database) == []
    assert database.execute("SELECT count(*) FROM transcripts").fetchone() == (0,)


def test_failed_v6_migration_restores_schema_rows_and_version(tmp_path, analysis, monkeypatch):
    with closing(sqlite3.connect(tmp_path / "v5.sqlite3")) as connection:
        for version in range(1, 6):
            migration = MIGRATIONS[version]
            for statement in migration.statements:
                connection.execute(statement)
            if migration.after is not None:
                migration.after(connection)
        connection.execute("PRAGMA user_version=5")
        connection.commit()
        save_transcript(connection, "source", analysis)
        before = connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()
        rows = connection.execute("SELECT * FROM speech_segments").fetchall()
        monkeypatch.setitem(
            MIGRATIONS, 6, replace(MIGRATIONS[6], statements=(*MIGRATIONS[6].statements, "INVALID SQL"))
        )

        with pytest.raises(sqlite3.OperationalError):
            migrate(connection)

        assert connection.execute("PRAGMA user_version").fetchone() == (5,)
        assert (
            connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()
            == before
        )
        assert connection.execute("SELECT * FROM speech_segments").fetchall() == rows
        assert not connection.in_transaction


def test_reopen_does_not_write_or_duplicate_search_rows(database, analysis):
    save_transcript(database, "source", analysis)
    before = index_rows(database)
    trace = []
    database.set_trace_callback(trace.append)
    migrate(database)
    assert not any(sql.startswith(("BEGIN", "CREATE", "INSERT", "PRAGMA user_version=")) for sql in trace)
    assert index_rows(database) == before


def test_vacuum_retains_composite_source_references(database, analysis):
    transcript_id = save_transcript(database, "source", analysis)
    database.execute("DELETE FROM speech_segments WHERE segment_index=0")
    database.commit()
    database.execute("VACUUM")
    assert hits(database, "повернуся") == [(transcript_id, 1, "Я повернуся.", 3.0, 4.0)]
    assert hits(database, "dead") == []
