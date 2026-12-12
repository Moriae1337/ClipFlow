"""Catalog writes preserve caller-owned work through success and nested failures."""

import pytest

from clipflow.catalog import SourceCatalog
from clipflow.contracts.media import CandidateSegment

pytestmark = pytest.mark.core


@pytest.mark.parametrize("operation", ["prepare", "raw", "finish", "rebuild", "import"])
def test_catalog_write_does_not_commit_outer_transaction(tmp_path, operation):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    candidate = CandidateSegment(asset_id="s", file_path=str(source), source_start=0, source_end=2)
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        snapshot = catalog.import_source(source, [candidate], analysis_version="v1")
        shot_id = snapshot["shots"][0]["shot_id"]
        key = catalog.prepare_description(shot_id, {"model": "one"}, {})["key"]
        if operation == "rebuild":
            catalog.finish_description(key, description={"subject": "Retained subject"})
        connection = catalog.connection
        tables = (
            "sources",
            "analyses",
            "shots",
            "description_recipes",
            "shot_descriptions",
            "description_search",
        )
        before = {
            table: connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() for table in tables
        }
        connection.execute("INSERT INTO sources VALUES ('outer','pending.mp4')")
        if operation == "prepare":
            catalog.prepare_description(shot_id, {"model": "two"}, {})
        elif operation == "raw":
            catalog.save_description_responses([key], "raw response")
        elif operation == "finish":
            catalog.finish_description(key, description={"subject": "New subject"})
        elif operation == "rebuild":
            connection.execute("DELETE FROM description_search")
            catalog.rebuild_search_index()
            assert catalog.check_search_index()["consistent"]
        else:
            catalog.import_source(source, [candidate], analysis_version="v2")
        assert connection.in_transaction
        connection.rollback()
        assert {
            table: connection.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() for table in tables
        } == before


def test_failed_raw_batch_preserves_callers_work_and_undoes_partial_response(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"source")
    with SourceCatalog(tmp_path / "catalog.sqlite3") as catalog:
        snapshot = catalog.import_source(
            source,
            [CandidateSegment(asset_id="s", file_path=str(source), source_start=0, source_end=2)],
            analysis_version="v1",
        )
        key = catalog.prepare_description(snapshot["shots"][0]["shot_id"], {"model": "one"}, {})["key"]
        connection = catalog.connection
        connection.execute("INSERT INTO sources VALUES ('outer','pending.mp4')")
        with pytest.raises(ValueError, match="pending description"):
            catalog.save_description_responses([key, ["missing", "recipe", "evidence"]], "raw response")
        assert connection.in_transaction
        assert connection.execute("SELECT path FROM sources WHERE source_id='outer'").fetchone() == (
            "pending.mp4",
        )
        assert catalog.get_description(key)["raw_response"] is None
        connection.rollback()
