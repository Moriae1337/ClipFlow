"""Shared SQLite connection setup and caller-aware atomic writes."""

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


def connect_sqlite(path: Path) -> sqlite3.Connection:
    """Open a connection with foreign-key enforcement enabled."""
    connection = sqlite3.connect(path, timeout=5.0)
    try:
        connection.execute("PRAGMA foreign_keys=ON")
    except BaseException:
        connection.close()
        raise
    return connection


@contextmanager
def atomic_write(connection):
    """Write atomically without committing an existing transaction."""
    name = "cf_" + uuid4().hex
    connection.execute(f"SAVEPOINT {name}")
    try:
        yield
        connection.execute(f"RELEASE SAVEPOINT {name}")
    except BaseException:
        if connection.in_transaction:
            connection.execute(f"ROLLBACK TO SAVEPOINT {name}")
            connection.execute(f"RELEASE SAVEPOINT {name}")
        raise
