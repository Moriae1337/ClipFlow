"""Schema ownership and upgrade ordering remain independent of stored user data."""

import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest


def test_migration_runner_uses_the_canonical_schema_object():
    from clipflow.catalog.storage.store import migrate
    from clipflow.infrastructure import migrations

    assert migrate is migrations.migrate
    assert list(migrations.MIGRATIONS) == [1, 2, 3, 4, 5, 6]


def test_schema_import_does_not_initialize_storage_or_search():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from clipflow.infrastructure.migrations import MIGRATIONS
assert not any(name in sys.modules for name in (
    'sqlite3', 'clipflow.catalog.storage.migrations', 'clipflow.catalog.storage.store',
    'clipflow.catalog.retrieval.lexical', 'numpy', 'torch',
))
""",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("version", range(7))
def test_every_known_schema_upgrades_once_and_reopens_idempotently(version):
    from clipflow.infrastructure.migrations import MIGRATIONS, migrate

    with closing(sqlite3.connect(":memory:")) as connection:
        for target in range(1, version + 1):
            for statement in MIGRATIONS[target].statements:
                connection.execute(statement)
        connection.execute(f"PRAGMA user_version={version}")
        connection.commit()
        trace = []
        connection.set_trace_callback(trace.append)
        migrate(connection)
        assert connection.execute("PRAGMA user_version").fetchone() == (6,)
        assert [sql for sql in trace if sql.startswith("PRAGMA user_version=")] == [
            f"PRAGMA user_version={target}" for target in range(version + 1, 7)
        ]
        before = connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()
        trace.clear()
        migrate(connection)
        assert not any(sql.startswith(("CREATE ", "PRAGMA user_version=")) for sql in trace)
        assert (
            connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()
            == before
        )


def test_current_schema_opens_while_another_connection_holds_a_write_transaction(tmp_path):
    from clipflow.infrastructure.migrations import migrate

    path = tmp_path / "catalog.sqlite3"
    with closing(sqlite3.connect(path)) as setup:
        migrate(setup)
    with closing(sqlite3.connect(path)) as writer, closing(sqlite3.connect(path, timeout=0)) as reader:
        writer.execute("BEGIN IMMEDIATE")
        try:
            trace = []
            reader.set_trace_callback(trace.append)
            migrate(reader)
            assert reader.execute("SELECT count(*) FROM sources").fetchone() == (0,)
            assert not reader.in_transaction
            assert not any(sql.startswith("BEGIN") for sql in trace)
        finally:
            writer.rollback()


def test_unrelated_database_with_current_version_is_rejected_without_changes():
    from clipflow.infrastructure.migrations import migrate

    with closing(sqlite3.connect(":memory:")) as connection:
        connection.execute("CREATE TABLE unrelated(value TEXT)")
        connection.execute("INSERT INTO unrelated VALUES ('keep')")
        connection.execute("PRAGMA user_version=6")
        connection.commit()
        before = connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()
        with pytest.raises(ValueError, match="required catalog tables"):
            migrate(connection)
        assert connection.execute("SELECT value FROM unrelated").fetchone() == ("keep",)
        assert connection.execute("PRAGMA user_version").fetchone() == (6,)
        assert (
            connection.execute("SELECT type,name,sql FROM sqlite_master ORDER BY type,name").fetchall()
            == before
        )
        assert not connection.in_transaction
