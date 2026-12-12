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


def test_a_line_s_own_speaking_shot_ranks_a_little_above_a_quiet_one(monkeypatch):
    from clipflow.catalog import search

    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE shots(shot_id TEXT PRIMARY KEY, candidate_json TEXT NOT NULL)")
    for sid in ("a-quiet", "b-own-line"):
        connection.execute("INSERT INTO shots VALUES (?, ?)", (sid, json.dumps(dict(motion_score=0.5))))
    lexical = [dict(shot_id="a-quiet", rank=1, matched_terms=[]), dict(shot_id="b-own-line", rank=2, matched_terms=[])]
    semantic = [dict(shot_id="b-own-line", semantic_similarity=0.9), dict(shot_id="a-quiet", semantic_similarity=0.8)]
    monkeypatch.setattr(search, "search_descriptions", lambda *a, **k: lexical)
    monkeypatch.setattr(search, "semantic_search", lambda *a, **k: semantic)
    # dialogue_timing gives a script line's own moment a negative talking share.
    hits = search.hybrid_search(connection, "analysis", "query", None, demote={"a-quiet": 0.0, "b-own-line": -0.9})
    assert [h["shot_id"] for h in hits] == ["b-own-line", "a-quiet"]


def test_action_needs_weigh_movement_more_and_calm_needs_not_at_all(monkeypatch):
    from clipflow.catalog import search

    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE shots(shot_id TEXT PRIMARY KEY, candidate_json TEXT NOT NULL)")
    for sid, motion in (("a-still", 0.01), ("b-moving", 0.6)):
        connection.execute("INSERT INTO shots VALUES (?, ?)", (sid, json.dumps(dict(motion_score=motion))))
    lexical = [dict(shot_id="a-still", rank=1, matched_terms=[]), dict(shot_id="b-moving", rank=2, matched_terms=[])]
    semantic = [dict(shot_id="b-moving", semantic_similarity=0.9), dict(shot_id="a-still", semantic_similarity=0.8)]
    monkeypatch.setattr(search, "search_descriptions", lambda *a, **k: lexical)
    monkeypatch.setattr(search, "semantic_search", lambda *a, **k: semantic)

    def lead(motion):
        hits = {h["shot_id"]: h["fusion_score"] for h in search.hybrid_search(connection, "a", "q", None, motion=motion)}
        return hits["b-moving"] - hits["a-still"]

    assert lead("action") > lead("any") > 0
    assert abs(lead("calm")) < 1e-12  # the two lists tie and movement no longer counts


def test_a_quiet_shot_beats_a_slightly_better_talking_one(monkeypatch):
    from clipflow.catalog import search

    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE shots(shot_id TEXT PRIMARY KEY, candidate_json TEXT NOT NULL)")
    for sid in ("a-talking", "b-quiet"):
        connection.execute("INSERT INTO shots VALUES (?, ?)", (sid, json.dumps(dict(motion_score=0.5))))
    # The talking shot leads one list by one place; at the old half vote it stayed first.
    lexical = [dict(shot_id="a-talking", rank=1, matched_terms=[]), dict(shot_id="b-quiet", rank=2, matched_terms=[])]
    semantic = []
    monkeypatch.setattr(search, "search_descriptions", lambda *a, **k: lexical)
    monkeypatch.setattr(search, "semantic_search", lambda *a, **k: semantic)
    hits = search.hybrid_search(connection, "analysis", "query", None, demote={"a-talking": 0.9, "b-quiet": 0.0})
    assert [h["shot_id"] for h in hits] == ["b-quiet", "a-talking"]


def test_a_moving_shot_below_the_text_top_reaches_an_action_need_only(monkeypatch):
    from clipflow.catalog import search

    connection = sqlite3.connect(":memory:")
    connection.execute("CREATE TABLE shots(shot_id TEXT PRIMARY KEY, candidate_json TEXT NOT NULL)")
    ids = [f"s{i}" for i in range(7)]
    for i, sid in enumerate(ids):
        connection.execute("INSERT INTO shots VALUES (?, ?)", (sid, json.dumps(dict(motion_score=0.9 if i == 6 else 0.5 - i / 20))))
    asked = []

    def ranked(kind):
        def find(*a, limit, **k):
            asked.append(limit)
            hits = [dict(shot_id=s, rank=i, matched_terms=[]) if kind == "lexical"
                    else dict(shot_id=s, semantic_similarity=0.9 - i / 100) for i, s in enumerate(ids)]
            return hits[:limit]
        return find

    monkeypatch.setattr(search, "search_descriptions", ranked("lexical"))
    monkeypatch.setattr(search, "semantic_search", ranked("semantic"))
    action = search.hybrid_search(connection, "analysis", "query", None, limit=6, motion="action")
    calm = search.hybrid_search(connection, "analysis", "query", None, limit=6, motion="calm")
    assert set(asked) == {6 * search.SEARCH_WIDTH} and len(action) == 6
    assert "s6" in [h["shot_id"] for h in action] and "s6" not in [h["shot_id"] for h in calm]


def test_one_shot_serves_only_the_two_needs_that_rank_it_highest():
    from clipflow.application.editing.retrieval import spread_hits

    def hits(*ids):
        return [dict(shot_id=i) for i in ids]

    ranked = [hits("junk", "a1", "a2"), hits("b1", "junk", "b2"), hits("c1", "c2", "junk", "c3"),
              hits("junk", "d1", "d2")]
    kept = [[h["shot_id"] for h in g] for g in spread_hits(ranked, keep=2)]
    assert kept == [["junk", "a1"], ["b1", "b2"], ["c1", "c2"], ["junk", "d1"]]


def test_a_capped_shot_still_fills_a_need_with_nothing_else():
    from clipflow.application.editing.retrieval import spread_hits

    ranked = [[dict(shot_id="only")] for _ in range(4)]
    assert [[h["shot_id"] for h in g] for g in spread_hits(ranked, keep=2)] == [["only"]] * 4
