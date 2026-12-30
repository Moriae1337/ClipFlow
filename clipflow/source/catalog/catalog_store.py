"""Open the versioned source database for dialogue revisions."""

from __future__ import annotations

from pathlib import Path
from sqlite3 import Connection
from typing import Union

from clipflow.core.sqlite import atomic_write, connect_sqlite

_VERSION = 9
_TABLES = {"transcripts", "speech_segments", "speech_search"}
_SCHEMA = (
    """CREATE TABLE transcripts(
        transcript_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
        transcript_sha256 TEXT NOT NULL, original_json TEXT NOT NULL,
        UNIQUE(source_id, transcript_sha256))""",
    """CREATE TABLE speech_segments(
        transcript_id TEXT NOT NULL REFERENCES transcripts(transcript_id),
        segment_index INTEGER NOT NULL CHECK(segment_index >= 0),
        start REAL NOT NULL CHECK(start >= 0), end REAL NOT NULL CHECK(end > start),
        text TEXT NOT NULL, PRIMARY KEY(transcript_id, segment_index))""",
    """CREATE VIRTUAL TABLE speech_search USING fts5(
        transcript_id UNINDEXED, segment_index UNINDEXED, text, tokenize='unicode61')""",
    """CREATE TRIGGER speech_search_insert AFTER INSERT ON speech_segments BEGIN
        INSERT INTO speech_search(transcript_id, segment_index, text)
        VALUES (new.transcript_id, new.segment_index, new.text);
    END""",
    """CREATE TRIGGER speech_search_delete AFTER DELETE ON speech_segments BEGIN
        DELETE FROM speech_search WHERE transcript_id=old.transcript_id AND segment_index=old.segment_index;
    END""",
    """CREATE TRIGGER speech_search_update AFTER UPDATE OF transcript_id, segment_index, text
    ON speech_segments BEGIN
        DELETE FROM speech_search WHERE transcript_id=old.transcript_id AND segment_index=old.segment_index;
        INSERT INTO speech_search(transcript_id, segment_index, text)
        VALUES (new.transcript_id, new.segment_index, new.text);
    END""",
)


def initialize_catalog(connection: Connection) -> None:
    """Create an empty catalog atomically or validate an existing one without changing it."""
    if connection.in_transaction:
        raise ValueError("Finish the current transaction before opening the catalog")
    connection.execute("PRAGMA foreign_keys=ON")
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        # Another writer may have initialized the database while we waited for the lock.
        with atomic_write(connection):
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if connection.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("Unsupported catalog database version")
                for statement in _SCHEMA:
                    connection.execute(statement)
                connection.execute(f"PRAGMA user_version={_VERSION}")
                return
    if version != _VERSION:
        raise ValueError("Unsupported catalog database version")
    tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not _TABLES <= tables:
        raise ValueError("Database is missing required catalog tables")


class SourceCatalog:
    """Keep transcript revisions outside cache eviction."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = connect_sqlite(self.path)
        try:
            initialize_catalog(self.connection)
        except BaseException:
            self.connection.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.connection.close()
