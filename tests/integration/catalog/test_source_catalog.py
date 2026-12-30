"""Protect incompatible databases when opening a transcript catalog."""

import sqlite3
from contextlib import closing

import pytest

from clipflow.sound.transcripts import open_transcripts


@pytest.mark.parametrize("version, reason", [(1, "version"), (9, "required catalog tables"), (99, "version")])
def test_unknown_database_is_not_modified(tmp_path, version, reason):
    path = tmp_path / "unknown.sqlite3"
    with closing(sqlite3.connect(path)) as connection:
        connection.execute(f"PRAGMA user_version={version}")
        connection.execute("CREATE TABLE precious(value TEXT)")
        connection.execute("INSERT INTO precious VALUES ('keep')")
        connection.commit()
    with pytest.raises(ValueError, match=reason):
        with open_transcripts(path):
            pytest.fail("Opened an incompatible transcript database")
    with closing(sqlite3.connect(path)) as connection:
        assert connection.execute("SELECT value FROM precious").fetchone() == ("keep",)
        assert connection.execute("PRAGMA user_version").fetchone() == (version,)
