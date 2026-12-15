"""Verify workspace sound index persistence."""

import sqlite3

import numpy as np
import pytest

from clipflow.application.editing.sfx_index_store import (
    decode_vector,
    encode_vector,
    open_index,
    publish,
    read_entries,
    version,
)
from clipflow.application.mcp.workspace import Workspace


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.delenv("CLIPFLOW_CACHE_DIR", raising=False)
    monkeypatch.delenv("CLIPFLOW_DATA_DIR", raising=False)
    return Workspace(tmp_path)


def test_index_survives_reopen(workspace):
    with open_index(workspace) as db:
        db.execute(
            "INSERT INTO sfx_scopes(scope) VALUES (?)",
            ("library",),
        )
        db.commit()

    with open_index(workspace) as db:
        row = db.execute(
            "SELECT generation FROM sfx_scopes WHERE scope = ?",
            ("library",),
        ).fetchone()

    assert row == (0,)


def test_entry_requires_vector_or_error(workspace):
    with open_index(workspace) as db:
        db.execute(
            "INSERT INTO sfx_scopes(scope) VALUES (?)",
            ("library",),
        )

        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO sfx_entries(scope, path, signature) "
                "VALUES (?, ?, ?)",
                ("library", "wind.wav", "abc"),
            )


def test_vector_round_trip(workspace):
    vector = np.array([0.6, 0.8], dtype=np.float32)
    data = encode_vector(vector, 2)
    assert len(data) == 8
    with open_index(workspace) as db:
        stamp = publish(db, "library", 0, [("wind.wav", "abc", data, None)], [])
    with open_index(workspace) as db:
        stored, entries = read_entries(db, "library", 2)
    assert stamp == stored and stamp[0] == 1
    np.testing.assert_array_equal(entries["wind.wav"][1], vector)


@pytest.mark.parametrize("values", [[0, 0], [np.nan, 1], [np.inf, 1], [1], [1, 2, 3]])
def test_invalid_vectors(values):
    vector = np.asarray(values, dtype="<f4")
    with pytest.raises(ValueError):
        encode_vector(vector, 2)
    with pytest.raises(ValueError):
        decode_vector(vector.tobytes(), 2)


def test_atomic_delta_and_stale_writer(workspace):
    with open_index(workspace) as db, open_index(workspace) as other:
        row = ("wind.wav", "abc", None, "ValueError")
        publish(db, "a", 0, [row], [])
        publish(other, "b", 0, [row], [])
        with pytest.raises(RuntimeError, match="changed"):
            publish(other, "a", 0, [], ["wind.wav"])
        with pytest.raises(sqlite3.IntegrityError):
            publish(db, "a", 1, [("bad", "s", b"x", "both")], ["wind.wav"])
        assert version(db, "a")[0] == 1
        assert read_entries(db, "a", 2)[1]["wind.wav"][2] == "ValueError"
        publish(db, "a", 1, [], ["wind.wav"])
        assert read_entries(other, "a", 2)[1] == {}
        assert "wind.wav" in read_entries(other, "b", 2)[1]
        assert other.execute("PRAGMA integrity_check").fetchone() == ("ok",)
