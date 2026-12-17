"""Persist local sound retrieval indexes in SQLite."""

from contextlib import closing, contextmanager
from time import time_ns

import numpy as np

from clipflow.infrastructure.data_paths import cache_root
from clipflow.infrastructure.sqlite import atomic_write, connect_sqlite


@contextmanager
def shared_vectors(enabled):
    """Reuse validated shared-library audio across projects without sharing job state."""
    root = cache_root() if enabled else None
    if root is None:
        yield None
        return
    path = root / "clap" / "shared-v1"
    if not path.is_absolute() or path.resolve() != path:
        raise ValueError("Use a direct absolute shared cache path.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect_sqlite(path)) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS vectors ("
            "model TEXT NOT NULL, signature TEXT NOT NULL, vector BLOB NOT NULL,"
            "PRIMARY KEY(model,signature))"
        )
        yield db


@contextmanager
def open_index(ws):
    """Open the workspace sound index and initialize its schema."""
    path = ws.cache_path("clap", "index-v1")
    path.parent.mkdir(parents=True, exist_ok=True)

    with closing(connect_sqlite(path)) as db:
        with atomic_write(db):
            db.execute("""
                CREATE TABLE IF NOT EXISTS sfx_workers (
                    scope TEXT PRIMARY KEY NOT NULL,
                    desired TEXT NOT NULL,
                    request INTEGER NOT NULL DEFAULT 1,
                    completed INTEGER NOT NULL DEFAULT 0,
                    pid INTEGER,
                    heartbeat REAL,
                    child INTEGER
                )
            """)
            db.execute("""
                CREATE TABLE IF NOT EXISTS sfx_progress (
                    scope TEXT PRIMARY KEY NOT NULL,
                    folders TEXT NOT NULL,
                    state TEXT NOT NULL,
                    total INTEGER,
                    indexed INTEGER NOT NULL,
                    skipped INTEGER NOT NULL,
                    windows INTEGER NOT NULL,
                    reused INTEGER NOT NULL,
                    error TEXT
                )
            """)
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


def encode_vector(vector: np.ndarray, dim: int) -> bytes:
    """Serialize a finite nonzero vector as little-endian float32."""
    values = np.asarray(vector, dtype="<f4")
    if dim <= 0 or values.shape != (dim,) or not np.isfinite(values).all() or not np.any(values):
        raise ValueError("Invalid CLAP vector.")
    return values.tobytes()


def decode_vector(data: bytes, dim: int) -> np.ndarray:
    """Restore a validated float32 vector from an index entry."""
    if not isinstance(data, bytes) or dim <= 0 or len(data) != dim * 4:
        raise ValueError("Invalid CLAP vector size.")
    values = np.frombuffer(data, dtype="<f4")
    if not np.isfinite(values).all() or not np.any(values):
        raise ValueError("Invalid CLAP vector.")
    return values


def version(db, scope):
    """Return the generation and publication time in Unix nanoseconds."""
    return db.execute(
        "SELECT generation, updated_ns FROM sfx_scopes WHERE scope=?", (scope,)
    ).fetchone() or (0, 0)


def read_entries(db, scope, dim, decode=decode_vector):
    """Read one consistent snapshot and mark invalid vectors for repair."""
    entries = {}
    with atomic_write(db):
        stamp = version(db, scope)
        for path, sig, blob, error in db.execute(
            "SELECT path, signature, vector, error FROM sfx_entries WHERE scope=?", (scope,)
        ):
            vector = None
            if error is None:
                try:
                    vector = decode(blob, dim)
                except ValueError:
                    error = "InvalidVector"
            entries[path] = (sig, vector, error)
    return stamp, entries


def publish(db, scope, expected, updates, removed):
    """Publish a prepared delta only if the base generation is still current."""
    with atomic_write(db):
        db.execute("INSERT OR IGNORE INTO sfx_scopes(scope) VALUES (?)", (scope,))
        stamp = (expected + 1, time_ns())
        cursor = db.execute(
            "UPDATE sfx_scopes SET generation=?, updated_ns=? WHERE scope=? AND generation=?",
            (*stamp, scope, expected),
        )
        if cursor.rowcount != 1:
            raise RuntimeError("SFX index changed during refresh. Retry the request.")
        db.executemany(
            "DELETE FROM sfx_entries WHERE scope=? AND path=?",
            ((scope, path) for path in removed),
        )
        db.executemany(
            "INSERT OR REPLACE INTO sfx_entries(scope,path,signature,vector,error) VALUES (?,?,?,?,?)",
            ((scope, *row) for row in updates),
        )
    return stamp
