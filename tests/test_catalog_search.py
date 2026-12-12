"""Lexical search keeps source scope, observation identity and atomic publication."""

import json
import sqlite3
from dataclasses import replace

import pytest

from clipflow.application.sources.constants import SOURCE_ANALYSIS_VERSION
from clipflow.catalog import SourceCatalog
from clipflow.catalog.cache import save_evidence_image
from clipflow.contracts.media import CandidateSegment


def caption(subject="Blond man", action="Raises hand", final="Hand beside goggles"):
    return dict(subject=subject, action=action, final_visible_state=final,
                action_completion="uncertain", uncertainty="")


@pytest.fixture
def library(tmp_path):
    source, database = tmp_path / "source.mp4", tmp_path / "catalog.sqlite3"
    source.write_bytes(b"source")
    catalog = SourceCatalog(database)
    candidates = [CandidateSegment(asset_id="s", file_path=str(source), source_start=i*3,
                                  source_end=i*3+2) for i in range(4)]
    snapshot = catalog.import_source(source, candidates, analysis_version=SOURCE_ANALYSIS_VERSION)

    def publish(index, description, recipe="one", evidence_version=0):
        evidence = {**save_evidence_image(tmp_path, f"image-{index}-{evidence_version}".encode()),
                    "source_range": [index*3,index*3+2], "sample_times": [index*3+.1], "mime_type":"image/jpeg"}
        row = catalog.prepare_description(snapshot["shots"][index]["shot_id"], {"model":recipe}, evidence)
        catalog.finish_description(row["key"], description=description)
        return row["key"]

    first = publish(0, caption(action="Goggles close-up"))
    second = publish(1, caption(subject="Injured man", action="Stands in doorway", final="Blood on face"))
    yield catalog, snapshot, publish, source, database, first, second
    catalog.connection.close()


def search(library, query, **kwargs):
    from clipflow.catalog.search import search_descriptions
    return search_descriptions(library[0].connection, library[1]["analysis_id"], query, **kwargs)


def test_exact_hits_have_stable_identity_ranges_and_terms(library):
    hits = search(library, "goggles")
    assert len(hits) == 1 and hits[0]["description_key"] == library[5]
    assert hits[0]["source_start"] == 0 and hits[0]["duration"] == 2
    assert hits[0]["matched_terms"] == ["goggles"]
    assert isinstance(hits[0]["rank"], float)


@pytest.mark.parametrize("query", ['close-up', '"close-up"', "GOggles", "goggles OR goggles", "'); DROP TABLE shots;--", "поранений", "☀"])
def test_plain_queries_cannot_inject_fts_syntax(library, query):
    hits = search(library, query)
    assert isinstance(hits, list)
    assert library[0].connection.execute("SELECT count(*) FROM shots").fetchone()[0] == 4


def test_empty_and_oversized_queries_are_rejected(library):
    for query in ["", "  ", "word "*200]:
        with pytest.raises(ValueError):
            search(library, query)


def test_unicode_exact_query_uses_sqlite_tokenizer_case_rules(library):
    key = library[2](2,caption(subject="Straße",action="Walking",final="Street"))
    assert search(library,"Straße")[0]["description_key"] == key


def test_only_latest_ready_per_shot_is_searchable_with_optional_recipe(library):
    publish = library[2]
    publish(0, caption(subject="Different subject", action="Sleeps", final="Eyes closed"), recipe="two")
    assert not search(library, "goggles")
    assert search(library, "sleeps")[0]["shot_id"] == library[5][0]
    assert search(library, "goggles", recipe_id=library[5][1])[0]["description_key"] == library[5]
    publish(0, caption(action="Goggles close-up"), evidence_version=1)
    assert len(search(library, "goggles")) == 1


def test_pending_failed_and_other_analyses_do_not_leak(library):
    catalog, snapshot = library[:2]
    row = catalog.prepare_description(snapshot["shots"][2]["shot_id"], {"model":"one"}, {})
    catalog.finish_description(row["key"], error="failed")
    other = catalog.import_source(library[3], [CandidateSegment(asset_id="s", file_path=str(library[3]),
                    source_start=0,source_end=2)], analysis_version="other")
    row = catalog.prepare_description(other["shots"][0]["shot_id"], {"model":"one"}, {})
    catalog.finish_description(row["key"], description=caption(subject="Unique spaceship"))
    assert not search(library, "spaceship")
    assert not search(library, "failed")
    assert not search(library, "goggles", min_duration=3)


def test_index_and_description_publish_atomically(library, monkeypatch):
    import clipflow.catalog.store as store
    catalog, snapshot = library[:2]
    row = catalog.prepare_description(snapshot["shots"][2]["shot_id"], {"model":"one"}, {})

    def broken(*args):
        raise RuntimeError("index unavailable")

    monkeypatch.setattr(store, "index_ready_description", broken)
    with pytest.raises(RuntimeError):
        catalog.finish_description(row["key"], description=caption())
    assert catalog.get_description(row["key"])["status"] == "pending"


def test_rebuild_repairs_missing_index_rows(library):
    catalog = library[0]
    catalog.connection.execute("DELETE FROM description_search")
    catalog.connection.commit()
    assert not search(library, "goggles")
    assert not catalog.check_search_index()["consistent"]
    catalog.rebuild_search_index()
    assert catalog.check_search_index()["consistent"]
    assert search(library, "goggles")


def test_populated_v2_migration_backfills_and_preserves_evidence(tmp_path):
    from clipflow.infrastructure.migrations import MIGRATIONS
    database = tmp_path / "old.sqlite3"
    with sqlite3.connect(database) as c:
        for version in (1,2):
            for sql in MIGRATIONS[version].statements:
                c.execute(sql)
        c.execute("PRAGMA user_version=2")
        c.execute("INSERT INTO sources VALUES('s','source.mp4')")
        c.execute("INSERT INTO analyses VALUES('a','s','v1')")
        c.execute("INSERT INTO shots VALUES('shot','a',0,2,'{}','{\"saved\":true}')")
        c.execute("INSERT INTO description_recipes VALUES('r','{}')")
        c.execute("INSERT INTO shot_descriptions(shot_id,recipe_id,evidence_id,evidence_json,status,description_json) VALUES('shot','r','e','{}','ready',?)",(json.dumps(caption()),))
    with SourceCatalog(database) as catalog:
        from clipflow.catalog.search import search_descriptions
        assert catalog.connection.execute("PRAGMA user_version").fetchone()[0] == 9
        assert search_descriptions(catalog.connection,"a","goggles")[0]["description_key"] == ["shot","r","e"]
        assert catalog.connection.execute("SELECT motion_json FROM shots").fetchone()[0] == '{"saved":true}'


def test_search_review_groups_queries_and_preserves_unknown_coverage(library, tmp_path):
    from clipflow.application.sources.search import search_source
    output = tmp_path / "results.json"
    result = search_source(library[3],library[4],["goggles","injured","spaceship"],output_path=output,limit=2)
    report = json.loads(output.read_text())
    assert result["selected"] == 2
    assert report["coverage"]["ready_shots"] == 2 and report["coverage"]["undescribed_shots"] == 2
    assert [len(q["hits"]) for q in report["queries"]] == [1,1,0]
    assert report["results"][0]["neighbors"]
    assert "spaceship" in result["review"].read_text()
    with pytest.raises(ValueError,match="exists"):
        search_source(library[3],library[4],["goggles"],output_path=output)


def test_result_budget_does_not_let_first_query_take_everything(library, tmp_path):
    from clipflow.application.sources.search import search_source
    library[2](2,caption(action="Goggles close-up"))
    library[2](3,caption(action="Goggles close-up"))
    output = tmp_path / "balanced.json"
    search_source(library[3],library[4],["goggles","injured"],output_path=output,max_results=2)
    report = json.loads(output.read_text())
    assert any(s["shot_id"] == library[6][0] for s in report["results"])
    assert report["budget_truncated"] is True


def test_v3_failure_rolls_back_fts_table_and_version(tmp_path, monkeypatch):
    from clipflow.infrastructure import migrations as schema
    database = tmp_path / "v2.sqlite3"
    with sqlite3.connect(database) as c:
        for version in (1,2):
            for statement in schema.MIGRATIONS[version].statements:
                c.execute(statement)
        c.execute("PRAGMA user_version=2")
    monkeypatch.setitem(schema.MIGRATIONS, 3, replace(
        schema.MIGRATIONS[3], statements=(*schema.MIGRATIONS[3].statements, "INVALID SQL"),
    ))
    with pytest.raises(sqlite3.OperationalError):
        SourceCatalog(database)
    with sqlite3.connect(database) as c:
        assert c.execute("PRAGMA user_version").fetchone()[0] == 2
        assert not c.execute("SELECT name FROM sqlite_master WHERE name='description_search'").fetchall()


def test_search_cli_has_no_provider(library, tmp_path, monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("Offline operation attempted inference")

    monkeypatch.setattr("http.client.HTTPConnection.connect", forbidden)
    monkeypatch.setattr("http.client.HTTPSConnection.connect", forbidden)
    from clipflow.interfaces import cli
    output = tmp_path / "cli.json"
    assert cli.main(["search-source","--video",str(library[3]),"--catalog",str(library[4]),
                     "--query","goggles","--output",str(output)]) == 0
    assert json.loads(capsys.readouterr().out)["selected"] == 1


def test_a_retired_description_leaves_search_and_waits_to_be_described_again(library):
    from clipflow.catalog.search import search_descriptions

    catalog, snapshot, _, _, _, first, _ = library
    assert search_descriptions(catalog.connection, snapshot["analysis_id"], "goggles")
    assert catalog.retire_description(first) is True
    assert search_descriptions(catalog.connection, snapshot["analysis_id"], "goggles") == []
    record = catalog.get_description(first)
    assert record["status"] == "pending" and record["description"] is None and record["raw_response"] is None
    assert catalog.retire_description(first) is False
    catalog.check_search_index()
