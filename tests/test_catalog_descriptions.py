"""Migration and durable description state boundaries."""

import sqlite3
from dataclasses import replace

import pytest

from clipflow.catalog import SourceCatalog
from clipflow.contracts.media import CandidateSegment


def indexed(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    catalog = SourceCatalog(tmp_path / "catalog.sqlite3")
    snapshot = catalog.import_source(source, [CandidateSegment(asset_id="s", file_path=str(source),
                                     source_start=0, source_end=2)], analysis_version="v1")
    return catalog, snapshot["shots"][0]["shot_id"]


def evidence():
    return {"sha256": "a" * 64, "sample_times": [.1, 1.8], "source_range": [0, 2],
            "mime_type": "image/jpeg", "image": "assets/" + "a" * 64 + ".jpg"}


def test_populated_v1_migrates_without_losing_source_evidence(tmp_path):
    from clipflow.infrastructure.migrations import MIGRATIONS

    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as connection:
        for statement in MIGRATIONS[1].statements:
            connection.execute(statement)
        connection.execute("PRAGMA user_version=1")
        connection.execute("INSERT INTO sources VALUES ('source', 'video.mp4')")
        connection.execute("INSERT INTO analyses VALUES ('analysis', 'source', 'v1')")
        connection.execute("INSERT INTO shots VALUES ('shot', 'analysis', 0, 2, '{}', '{\"saved\":true}')")
    with SourceCatalog(path) as catalog:
        assert catalog.connection.execute("PRAGMA user_version").fetchone()[0] == 6
        assert catalog.connection.execute("SELECT shot_id,motion_json FROM shots").fetchone() == (
            "shot", '{"saved":true}')
        assert catalog.connection.execute("SELECT count(*) FROM shot_descriptions").fetchone()[0] == 0


def test_migration_failure_rolls_back_version_and_partial_ddl(tmp_path, monkeypatch):
    from clipflow.infrastructure import migrations as schema

    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as connection:
        for statement in schema.MIGRATIONS[1].statements:
            connection.execute(statement)
        connection.execute("PRAGMA user_version=1")
    monkeypatch.setitem(schema.MIGRATIONS, 2, replace(
        schema.MIGRATIONS[2], statements=("CREATE TABLE must_rollback(x)", "INVALID SQL"),
    ))
    with pytest.raises(sqlite3.OperationalError):
        SourceCatalog(path)
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert not connection.execute("SELECT name FROM sqlite_master WHERE name='must_rollback'").fetchall()


def test_description_reuse_failure_retry_and_raw_response(tmp_path):
    catalog, shot_id = indexed(tmp_path)
    with catalog:
        row = catalog.prepare_description(shot_id, {"model": "test"}, evidence())
        key = row["key"]
        assert row["status"] == "pending"
        catalog.save_description_response(key, "bad response")
        catalog.finish_description(key, error="invalid schema")
        assert catalog.get_description(key)["raw_response"] == "bad response"
        assert catalog.get_description(key)["status"] == "failed"
        retry = catalog.prepare_description(shot_id, {"model": "test"}, evidence())
        assert retry["key"] == key and retry["status"] == "pending"
        catalog.finish_description(key, description={"subject": "A person"})
        again = catalog.prepare_description(shot_id, {"model": "test"}, evidence())
        assert again["status"] == "ready"
        with pytest.raises(ValueError, match="ready"):
            catalog.finish_description(key, error="late failure")


def test_ready_constraint_and_recipe_invalidation(tmp_path):
    catalog, shot_id = indexed(tmp_path)
    with catalog:
        first = catalog.prepare_description(shot_id, {"model": "one"}, evidence())
        other = catalog.prepare_description(shot_id, {"model": "two"}, evidence())
        third = catalog.prepare_description(shot_id, {"model": "one"}, {**evidence(), "sha256": "b" * 64})
        assert len({tuple(r["key"]) for r in (first, other, third)}) == 3
        with pytest.raises(sqlite3.IntegrityError):
            with catalog.connection:
                catalog.connection.execute("UPDATE shot_descriptions SET status='ready' WHERE shot_id=?", (shot_id,))
        assert catalog.get_description(first["key"])["status"] == "pending"
