"""One migration head preserves visual evidence and adds transcript storage."""

import sqlite3
from contextlib import closing
from dataclasses import replace

import pytest


def prepare_version(connection, version):
    from clipflow.core.migrations import MIGRATIONS

    for target in range(1, version + 1):
        for statement in MIGRATIONS[target].statements:
            connection.execute(statement)
    connection.execute(f"PRAGMA user_version={version}")
    connection.commit()


def test_failed_v5_upgrade_rolls_back_new_tables_and_version(tmp_path, monkeypatch):
    from clipflow.core import migrations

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


@pytest.mark.parametrize("version", [1])
def test_foreign_versioned_database_is_rejected_without_changes(version):
    from clipflow.core.migrations import migrate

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


@pytest.mark.parametrize("version", [5])
def test_migration_rejects_active_transactions_before_configuring_connection(version):
    from clipflow.core.migrations import migrate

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


def test_populated_v1_migrates_without_losing_source_evidence(tmp_path):
    from clipflow.core.migrations import MIGRATIONS
    from clipflow.source.catalog.catalog_store import SourceCatalog

    path = tmp_path / "old.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        prepare_version(connection, 1)
        connection.execute("INSERT INTO sources VALUES ('source', 'video.mp4')")
        connection.execute("INSERT INTO analyses VALUES ('analysis', 'source', 'v1')")
        connection.execute("INSERT INTO shots VALUES ('shot', 'analysis', 0, 2, '{}', '{\"saved\":true}')")
        connection.commit()
    with SourceCatalog(path) as catalog:
        assert catalog.connection.execute("PRAGMA user_version").fetchone()[0] == max(MIGRATIONS)
        assert catalog.connection.execute("SELECT shot_id,motion_json FROM shots").fetchone() == (
            "shot", '{"saved":true}')
        assert catalog.connection.execute("SELECT count(*) FROM shot_descriptions").fetchone()[0] == 0
