"""Shared SQLite connections enforce references and clean up failed setup."""

import sqlite3
from contextlib import closing

import pytest


def test_connection_enforces_foreign_keys(tmp_path):
    from clipflow.infrastructure.sqlite import connect_sqlite

    with closing(connect_sqlite(tmp_path / "database.sqlite3")) as connection:
        assert connection.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert not connection.in_transaction
        connection.execute("CREATE TABLE parent(id TEXT PRIMARY KEY)")
        connection.execute("CREATE TABLE child(parent_id TEXT REFERENCES parent(id))")
        with pytest.raises(sqlite3.IntegrityError):
            with connection:
                connection.execute("INSERT INTO child VALUES ('missing')")


def test_connection_is_closed_when_configuration_fails(tmp_path, monkeypatch):
    from clipflow.infrastructure import sqlite as storage
    from clipflow.infrastructure.sqlite import connect_sqlite

    class Connection:
        closed = False

        def execute(self, sql):
            raise RuntimeError("configuration failed")

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(storage.sqlite3, "connect", lambda path, timeout: connection)
    with pytest.raises(RuntimeError, match="configuration failed"):
        connect_sqlite(tmp_path / "database.sqlite3")
    assert connection.closed
