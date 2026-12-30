"""Check database connection cleanup."""

import pytest


def test_connection_is_closed_when_configuration_fails(tmp_path, monkeypatch):
    from clipflow.core import sqlite as storage

    class Connection:
        closed = False

        def execute(self, sql):
            raise RuntimeError("configuration failed")

        def close(self):
            self.closed = True

    connection = Connection()
    monkeypatch.setattr(storage.sqlite3, "connect", lambda path, timeout: connection)
    with pytest.raises(RuntimeError, match="configuration failed"):
        storage.connect_sqlite(tmp_path / "database.sqlite3")
    assert connection.closed
