"""One migration head preserves visual evidence and adds transcript storage."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest


def prepare_version(connection, version):
    from clipflow.infrastructure.migrations import MIGRATIONS

    for target in range(1, version + 1):
        for statement in MIGRATIONS[target].statements:
            connection.execute(statement)
    connection.execute(f"PRAGMA user_version={version}")
    connection.commit()


def test_catalog_and_transcript_share_one_file_and_migration_head(tmp_path):
    from clipflow.catalog import SourceCatalog
    from clipflow.contracts.media import CandidateSegment
    from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
    from clipflow.dialogue.storage.store import save_transcript

    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    path = tmp_path / "catalog.sqlite3"
    with SourceCatalog(path) as catalog:
        snapshot = catalog.import_source(
            source,
            [CandidateSegment(asset_id="s", file_path=str(source), source_start=0, source_end=2)],
            analysis_version="v1",
        )
        analysis = SpeechAnalysis(
            file_path=str(source),
            duration=2,
            segments=[SpeechSegment(text="Original words.", start=0, end=1)],
        )
        transcript_id = save_transcript(catalog.connection, snapshot["source_id"], analysis)
    with SourceCatalog(path) as reopened:
        assert reopened.connection.execute("PRAGMA user_version").fetchone() == (6,)
        assert reopened.get_analysis(snapshot["source_id"], "v1") == snapshot
        stored = reopened.connection.execute(
            "SELECT original_json FROM transcripts WHERE transcript_id=?", (transcript_id,)
        ).fetchone()[0]
        assert json.loads(stored) == analysis.model_dump(mode="json")


def test_v4_upgrade_preserves_all_existing_catalog_rows(tmp_path):
    from clipflow.infrastructure.migrations import migrate

    with closing(sqlite3.connect(tmp_path / "old.sqlite3")) as connection:
        prepare_version(connection, 4)
        connection.execute("INSERT INTO sources VALUES ('s','source.mp4')")
        connection.execute("INSERT INTO analyses VALUES ('a','s','v1')")
        connection.execute("INSERT INTO shots VALUES ('shot','a',0,2,'{}','{\"saved\":true}')")
        connection.execute("INSERT INTO description_recipes VALUES ('recipe','{}')")
        connection.execute(
            "INSERT INTO shot_descriptions(shot_id,recipe_id,evidence_id,evidence_json,status,raw_response) "
            "VALUES ('shot','recipe','e','{}','pending','retained raw')"
        )
        connection.execute("INSERT INTO embedding_models VALUES ('model','{}')")
        connection.execute("INSERT INTO text_embeddings VALUES ('model','text',2,'[1,0]')")
        connection.commit()
        tables = (
            "sources",
            "analyses",
            "shots",
            "description_recipes",
            "shot_descriptions",
            "embedding_models",
            "text_embeddings",
            "description_search",
        )
        before = {
            table: connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() for table in tables
        }
        migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (6,)
        assert {
            table: connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() for table in tables
        } == before
        assert connection.execute("SELECT count(*) FROM transcripts").fetchone() == (0,)
        assert connection.execute("SELECT count(*) FROM speech_segments").fetchone() == (0,)


def test_failed_v5_upgrade_rolls_back_new_tables_and_version(tmp_path, monkeypatch):
    from clipflow.infrastructure import migrations

    with closing(sqlite3.connect(tmp_path / "old.sqlite3")) as connection:
        prepare_version(connection, 4)
        connection.execute("INSERT INTO sources VALUES ('s','keep.mp4')")
        connection.commit()
        monkeypatch.setitem(
            migrations.MIGRATIONS,
            5,
            replace(
                migrations.MIGRATIONS[5],
                statements=(*migrations.MIGRATIONS[5].statements, "INVALID SQL"),
            ),
        )
        with pytest.raises(sqlite3.OperationalError):
            migrations.migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (4,)
        assert connection.execute("SELECT * FROM sources").fetchall() == [("s", "keep.mp4")]
        assert not connection.execute(
            "SELECT name FROM sqlite_master WHERE name IN ('transcripts','speech_segments')"
        ).fetchall()


@pytest.mark.parametrize("version", [1, 2, 3, 4, 5, 6])
def test_foreign_versioned_database_is_rejected_without_changes(version):
    from clipflow.infrastructure.migrations import migrate

    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE precious(value TEXT)")
        connection.execute("INSERT INTO precious VALUES ('keep')")
        connection.execute(f"PRAGMA user_version={version}")
        connection.commit()
        before = connection.execute("SELECT type,name,sql FROM sqlite_master").fetchall()
        with pytest.raises(ValueError, match="required catalog tables"):
            migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (version,)
        assert connection.execute("SELECT * FROM precious").fetchall() == [("keep",)]
        assert connection.execute("SELECT type,name,sql FROM sqlite_master").fetchall() == before


@pytest.mark.parametrize("missing_table", ["transcripts", "speech_segments"])
def test_current_version_requires_both_transcript_tables(missing_table):
    from clipflow.infrastructure.migrations import migrate

    with closing(sqlite3.connect(":memory:")) as connection:
        prepare_version(connection, 5)
        connection.execute(f"DROP TABLE {missing_table}")
        connection.commit()
        with pytest.raises(ValueError, match="required catalog tables"):
            migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (5,)


@pytest.mark.parametrize("version", [4, 5, 6])
def test_migration_rejects_active_transactions_before_configuring_connection(version):
    from clipflow.infrastructure.migrations import migrate

    with closing(sqlite3.connect(":memory:")) as connection:
        prepare_version(connection, version)
        connection.execute("PRAGMA foreign_keys=OFF")
        connection.execute("INSERT INTO sources VALUES ('pending','keep.mp4')")
        trace = []
        connection.set_trace_callback(trace.append)
        with pytest.raises(ValueError, match="Finish the current transaction"):
            migrate(connection)
        assert trace == []
        assert connection.in_transaction
        assert connection.execute("PRAGMA foreign_keys").fetchone() == (0,)
        assert connection.execute("SELECT * FROM sources").fetchall() == [("pending", "keep.mp4")]
        connection.rollback()


def test_new_migration_declares_its_tables_and_callback_without_runner_changes(monkeypatch):
    from clipflow.infrastructure.migrations import MIGRATIONS, Migration, migrate

    def after(connection):
        connection.execute("INSERT INTO extra VALUES ('callback ran')")

    future_version = max(MIGRATIONS) + 1
    monkeypatch.setitem(
        MIGRATIONS,
        future_version,
        Migration(
            statements=("CREATE TABLE extra(value TEXT)",),
            tables=("extra",),
            after=after,
        ),
    )
    with closing(sqlite3.connect(":memory:")) as connection:
        migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (future_version,)
        assert connection.execute("SELECT * FROM extra").fetchall() == [("callback ran",)]
        connection.execute("DROP TABLE extra")
        connection.commit()
        with pytest.raises(ValueError, match="required catalog tables"):
            migrate(connection)
