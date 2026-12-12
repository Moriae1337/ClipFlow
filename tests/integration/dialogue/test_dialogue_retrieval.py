"""Keyword search keeps original segment evidence inside explicit revision scopes."""

import math
from copy import deepcopy

import pytest
from tests.integration.dialogue.test_dialogue_fts import analysis as analysis
from tests.integration.dialogue.test_dialogue_fts import database as database

from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.dialogue.store import save_transcript


def search(connection, transcript_ids, query, **kwargs):
    from clipflow.dialogue.retrieval.lexical import search_segments

    return search_segments(connection, transcript_ids, query, **kwargs)


def test_search_returns_original_text_time_and_source_identity(database, analysis):
    transcript_id = save_transcript(database, "source", analysis)
    rows = search(database, [transcript_id], "DEAD!")
    assert len(rows) == 1
    rank = rows[0].pop("lexical_rank")
    assert isinstance(rank, float) and math.isfinite(rank)
    assert rows == [
        dict(
            transcript_id=transcript_id,
            source_id="source",
            segment_index=0,
            start=1.0,
            end=2.5,
            text="She's probably dead.",
        )
    ]


def test_transcript_scope_is_applied_before_top_k(database, analysis):
    selected = save_transcript(database, "selected", analysis)
    other = SpeechAnalysis(
        file_path="other.mp4",
        duration=21,
        segments=[SpeechSegment(text="dead " * 10, start=i, end=i + 0.8) for i in range(20)],
    )
    foreign = save_transcript(database, "foreign", other)
    assert database.execute(
        "SELECT transcript_id FROM speech_search WHERE speech_search MATCH 'dead' "
        "ORDER BY bm25(speech_search) LIMIT 1"
    ).fetchone() == (foreign,)
    rows = search(database, [selected], "dead", limit=1)
    assert len(rows) == 1 and rows[0]["transcript_id"] == selected


def test_only_selected_revision_is_searched(database, analysis):
    old = save_transcript(database, "source", analysis)
    revised = analysis.model_copy(deep=True)
    revised.segments[0].text = "She's probably alive."
    new = save_transcript(database, "source", revised)
    assert search(database, [new], "dead") == []
    assert search(database, [old], "alive") == []
    assert search(database, [new], "alive")[0]["transcript_id"] == new


def test_multiple_scopes_and_duplicate_ids_do_not_duplicate_hits(database, analysis):
    first = save_transcript(database, "a", analysis)
    second = save_transcript(database, "b", analysis)
    rows = search(database, [second, first, first], "dead")
    assert [row["transcript_id"] for row in rows] == [first, second]
    assert rows == search(database, (first, second), "dead")


def test_unicode_or_search_and_nonmatching_keywords(database, analysis):
    transcript_id = save_transcript(database, "source", analysis)
    rows = search(database, [transcript_id], "DEAD ПОВЕРНУСЯ")
    assert {row["segment_index"] for row in rows} == {0, 1}
    assert search(database, [transcript_id], "spaceship") == []


@pytest.mark.parametrize("query", ['"dead" NOT "повернуся"', 'dead OR "', "text:dead*"])
def test_fts_operators_are_treated_as_literal_words(database, analysis, query):
    transcript_id = save_transcript(database, "source", analysis)
    rows = search(database, [transcript_id], query)
    assert 0 in {row["segment_index"] for row in rows}
    if "повернуся" in query:
        assert {row["segment_index"] for row in rows} == {0, 1}


def test_unknown_revision_is_an_error_even_when_another_revision_matches(database, analysis):
    transcript_id = save_transcript(database, "source", analysis)
    with pytest.raises(ValueError, match="revision does not exist"):
        search(database, [transcript_id, "missing"], "dead")


def test_existing_revision_with_no_segments_is_valid(database, analysis):
    empty = analysis.model_copy(update={"segments": []})
    transcript_id = save_transcript(database, "source", empty)
    assert search(database, [transcript_id], "dead") == []


@pytest.mark.parametrize(
    "scope", [None, "transcript", b"transcript", [], (), [""], [" "], [None], [1], {"id"}]
)
def test_invalid_scope_fails_before_sql(scope):
    with pytest.raises(ValueError, match="transcript"):
        search(None, scope, "dead")


@pytest.mark.parametrize("limit", [True, False, 0, -1, 51, 1.0, "1", None])
def test_invalid_limit_fails_before_sql(limit):
    with pytest.raises(ValueError, match="limit"):
        search(None, ["transcript"], "dead", limit=limit)


@pytest.mark.parametrize(
    "query", [None, 1, "", " ", "?!_*", "x" * 65, "x" * 513, " ".join(f"term{i}" for i in range(17))]
)
def test_invalid_query_fails_before_sql(query):
    with pytest.raises(ValueError, match="query|keyword"):
        search(None, ["transcript"], query)


def test_search_preserves_callers_transaction_and_pending_writes(database, analysis):
    database.execute("BEGIN")
    transcript_id = save_transcript(database, "source", analysis)
    trace = []
    database.set_trace_callback(trace.append)
    assert len(search(database, [transcript_id], "dead")) == 1
    assert database.in_transaction
    assert not any(sql.startswith(("BEGIN", "COMMIT", "SAVEPOINT", "RELEASE", "ROLLBACK")) for sql in trace)
    database.rollback()
    assert database.execute("SELECT count(*) FROM transcripts").fetchone() == (0,)
    assert database.execute("SELECT count(*) FROM speech_search").fetchone() == (0,)


def test_search_does_not_start_a_transaction(database, analysis):
    transcript_id = save_transcript(database, "source", analysis)
    assert not database.in_transaction
    assert search(database, [transcript_id], "dead")
    assert not database.in_transaction


@pytest.mark.parametrize("batches", [[], [[]], [[], []]])
def test_merge_search_hits_accepts_empty_batches(batches):
    from clipflow.dialogue.retrieval.lexical import merge_search_hits

    assert merge_search_hits(batches) == []


def test_merge_search_hits_interleaves_uneven_batches_without_mutating_inputs():
    from clipflow.dialogue.retrieval.lexical import merge_search_hits

    first = [dict(transcript_id="source:revision", segment_index=i) for i in (1, 2, 3)]
    second = [dict(transcript_id="source:revision", segment_index=i) for i in (4, 2)]
    batches = [first, [], second]
    before = deepcopy(batches)

    result = merge_search_hits(batches)

    assert result == [first[0], second[0], first[1], first[2]]
    assert all(
        actual is expected for actual, expected in zip(result, [first[0], second[0], first[1], first[2]])
    )
    assert batches == before


def test_merge_search_hits_keeps_first_duplicate_within_and_across_batches():
    from clipflow.dialogue.retrieval.lexical import merge_search_hits

    first = dict(transcript_id="source:revision", segment_index=1, lexical_rank=-2.0)
    duplicate = dict(first, lexical_rank=-1.0)

    result = merge_search_hits([[first, duplicate], [duplicate]])

    assert result == [first]
    assert result[0] is first


def test_merge_search_hits_keeps_equal_indexes_from_distinct_revisions():
    from clipflow.dialogue.retrieval.lexical import merge_search_hits

    first = dict(transcript_id="source:first", segment_index=1)
    revised = dict(transcript_id="source:second", segment_index=1)
    foreign = dict(transcript_id="other:first", segment_index=1)

    assert merge_search_hits([[first, revised], [foreign]]) == [first, foreign, revised]
