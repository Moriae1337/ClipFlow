"""Only an empty database can become a new catalog."""

import sqlite3
from contextlib import closing

import pytest

from clipflow.source.catalog.catalog_store import initialize_catalog


def _schema(connection):
    return connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()


def test_schema_is_created_once_and_reopens_idempotently():
    with closing(sqlite3.connect(":memory:")) as connection:
        trace = []
        connection.set_trace_callback(trace.append)
        initialize_catalog(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (9,)
        assert [sql for sql in trace if sql.startswith("PRAGMA user_version=")] == ["PRAGMA user_version=9"]
        tables = {
            name for kind, name, _ in _schema(connection)
            if kind == "table" and not name.startswith("speech_search_")
        }
        assert tables == {"transcripts", "speech_segments", "speech_search"}
        connection.execute("CREATE TABLE unrelated(value TEXT)")
        before = _schema(connection)
        trace.clear()
        initialize_catalog(connection)
        assert not any(sql.startswith(("CREATE ", "PRAGMA user_version=")) for sql in trace)
        assert _schema(connection) == before


def test_current_schema_opens_while_another_connection_holds_a_write_transaction(tmp_path):
    path = tmp_path / "catalog.sqlite3"
    with closing(sqlite3.connect(path)) as setup:
        initialize_catalog(setup)
    with closing(sqlite3.connect(path)) as writer, closing(sqlite3.connect(path, timeout=0)) as reader:
        writer.execute("BEGIN IMMEDIATE")
        try:
            trace = []
            reader.set_trace_callback(trace.append)
            initialize_catalog(reader)
            assert reader.execute("SELECT count(*) FROM transcripts").fetchone() == (0,)
            assert not reader.in_transaction
            assert not any(sql.startswith("BEGIN") for sql in trace)
        finally:
            writer.rollback()


@pytest.mark.parametrize("version", range(10))
def test_unrelated_database_is_rejected_without_changes(version):
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE unrelated(value TEXT)")
        connection.execute("INSERT INTO unrelated VALUES ('keep')")
        connection.execute(f"PRAGMA user_version={version}")
        connection.commit()
        before = _schema(connection)
        with pytest.raises(ValueError, match="required catalog tables" if version == 9 else "version"):
            initialize_catalog(connection)
        assert connection.execute("SELECT * FROM unrelated").fetchall() == [("keep",)]
        assert connection.execute("PRAGMA user_version").fetchone() == (version,)
        assert _schema(connection) == before
        assert not connection.in_transaction


def test_failed_initialization_rolls_back_the_entire_schema(monkeypatch):
    from clipflow.source.catalog import catalog_store

    with closing(sqlite3.connect(":memory:")) as connection:
        monkeypatch.setattr(catalog_store, "_SCHEMA", (*catalog_store._SCHEMA, "INVALID SQL"))
        with pytest.raises(sqlite3.OperationalError):
            initialize_catalog(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (0,)
        assert _schema(connection) == []
        assert not connection.in_transaction


def test_initialization_preserves_an_active_transaction():
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("PRAGMA foreign_keys=OFF")
        connection.execute("CREATE TABLE pending(value TEXT)")
        connection.execute("INSERT INTO pending VALUES ('keep')")
        with pytest.raises(ValueError, match="Finish the current transaction"):
            initialize_catalog(connection)
        assert connection.in_transaction
        assert connection.execute("PRAGMA foreign_keys").fetchone() == (0,)
        assert connection.execute("SELECT * FROM pending").fetchall() == [("keep",)]
