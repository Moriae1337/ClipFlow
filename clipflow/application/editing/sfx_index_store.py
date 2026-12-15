"""Persist local sound retrieval indexes in SQLite."""

from contextlib import closing, contextmanager

from clipflow.infrastructure.sqlite import atomic_write, connect_sqlite


@contextmanager
def open_index(ws):
    """Open the workspace sound index and initialize its schema."""
    path = ws.cache_path("clap", "index-v1")
    path.parent.mkdir(parents=True, exist_ok=True)

    with closing(connect_sqlite(path)) as db:
        with atomic_write(db):
            db.execute("""
                CREATE TABLE IF NOT EXISTS sfx_scopes (
                    scope TEXT PRIMARY KEY NOT NULL,
                    generation INTEGER NOT NULL DEFAULT 0,
                    updated_ns INTEGER NOT NULL DEFAULT 0
                )
            """)

            db.execute("""
                CREATE TABLE IF NOT EXISTS sfx_entries (
                    scope TEXT NOT NULL,
                    path TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    vector BLOB,
                    error TEXT,
                    PRIMARY KEY (scope, path),
                    FOREIGN KEY (scope)
                        REFERENCES sfx_scopes(scope)
                        ON DELETE CASCADE,
                    CHECK (
                        (vector IS NOT NULL AND error IS NULL)
                        OR
                        (vector IS NULL AND error IS NOT NULL)
                    )
                )
            """)

        yield db
