"""Verify workspace sound index persistence."""

import sqlite3

import pytest

from clipflow.application.editing.sfx_index_store import open_index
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
