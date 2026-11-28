"""A still shot loses a little rank in hybrid search, never its place in the results."""

import json
import sqlite3


def test_equal_hits_put_the_moving_shot_first(monkeypatch):
    from clipflow.catalog import search

    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE shots(shot_id TEXT PRIMARY KEY, candidate_json TEXT NOT NULL)")
    for sid, motion in (("a-still", 0.01), ("b-moving", 0.6)):
        connection.execute("INSERT INTO shots VALUES (?, ?)", (sid, json.dumps(dict(motion_score=motion))))
    # Each list ranks a different shot first, so lexical and semantic votes tie.
    lexical = [dict(shot_id="a-still", rank=1, matched_terms=[]), dict(shot_id="b-moving", rank=2, matched_terms=[])]
    semantic = [dict(shot_id="b-moving", semantic_similarity=0.9), dict(shot_id="a-still", semantic_similarity=0.8)]
    monkeypatch.setattr(search, "search_descriptions", lambda *a, **k: lexical)
    monkeypatch.setattr(search, "semantic_search", lambda *a, **k: semantic)
    hits = search.hybrid_search(connection, "analysis", "query", encoder=None)
    assert [h["shot_id"] for h in hits] == ["b-moving", "a-still"]


def test_a_shot_found_by_both_methods_keeps_its_place_even_when_still(monkeypatch):
    from clipflow.catalog import search

    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE shots(shot_id TEXT PRIMARY KEY, candidate_json TEXT NOT NULL)")
    for sid, motion in (("still", 0.0), ("moving", 1.0)):
        connection.execute("INSERT INTO shots VALUES (?, ?)", (sid, json.dumps(dict(motion_score=motion))))
    monkeypatch.setattr(search, "search_descriptions", lambda *a, **k: [dict(shot_id="still", rank=1, matched_terms=[])])
    monkeypatch.setattr(search, "semantic_search", lambda *a, **k: [
        dict(shot_id="still", semantic_similarity=0.9), dict(shot_id="moving", semantic_similarity=0.5)])
    hits = search.hybrid_search(connection, "analysis", "query", encoder=None)
    assert [h["shot_id"] for h in hits] == ["still", "moving"]


def test_equal_hits_put_the_quiet_shot_before_the_talking_one(monkeypatch):
    from clipflow.catalog import search

    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE shots(shot_id TEXT PRIMARY KEY, candidate_json TEXT NOT NULL)")
    for sid in ("a-talking", "b-quiet"):
        connection.execute("INSERT INTO shots VALUES (?, ?)", (sid, json.dumps(dict(motion_score=0.5))))
    lexical = [dict(shot_id="a-talking", rank=1, matched_terms=[]), dict(shot_id="b-quiet", rank=2, matched_terms=[])]
    semantic = [dict(shot_id="b-quiet", semantic_similarity=0.9), dict(shot_id="a-talking", semantic_similarity=0.8)]
    monkeypatch.setattr(search, "search_descriptions", lambda *a, **k: lexical)
    monkeypatch.setattr(search, "semantic_search", lambda *a, **k: semantic)
    hits = search.hybrid_search(connection, "analysis", "query", None, demote={"a-talking": 0.9, "b-quiet": 0.0})
    assert [h["shot_id"] for h in hits] == ["b-quiet", "a-talking"]
