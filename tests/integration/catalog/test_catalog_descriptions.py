"""Migration and durable description state boundaries."""

import sqlite3

from clipflow.source.catalog.catalog_store import SourceCatalog


def test_populated_v1_migrates_without_losing_source_evidence(tmp_path):
    from clipflow.core.migrations import MIGRATIONS

    path = tmp_path / "old.sqlite3"
    with sqlite3.connect(path) as connection:
        for statement in MIGRATIONS[1].statements:
            connection.execute(statement)
        connection.execute("PRAGMA user_version=1")
        connection.execute("INSERT INTO sources VALUES ('source', 'video.mp4')")
        connection.execute("INSERT INTO analyses VALUES ('analysis', 'source', 'v1')")
        connection.execute("INSERT INTO shots VALUES ('shot', 'analysis', 0, 2, '{}', '{\"saved\":true}')")
    with SourceCatalog(path) as catalog:
        assert catalog.connection.execute("PRAGMA user_version").fetchone()[0] == 9
        assert catalog.connection.execute("SELECT shot_id,motion_json FROM shots").fetchone() == (
            "shot", '{"saved":true}')
        assert catalog.connection.execute("SELECT count(*) FROM shot_descriptions").fetchone()[0] == 0
