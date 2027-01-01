import sqlite3
from contextlib import closing

import pytest

from clipflow.sound.speech.transcripts import initialize_catalog


def _schema(connection):
    return connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()


def test_schema_is_created_once_and_reopens_idempotently():
    with closing(sqlite3.connect(":memory:")) as connection:
        trace = []
        connection.set_trace_callback(trace.append)
        initialize_catalog(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (9,)
        assert [sql for sql in trace if sql.startswith("PRAGMA user_version=")] == ["PRAGMA user_version=9"]
        assert {name for kind, name, _ in _schema(connection) if kind == "table"} == {"transcripts"}
        connection.execute("CREATE TABLE unrelated(value TEXT)")
        before = _schema(connection)
        trace.clear()
        initialize_catalog(connection)
        assert not any(sql.startswith(("CREATE ", "PRAGMA user_version=")) for sql in trace)
        assert _schema(connection) == before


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
