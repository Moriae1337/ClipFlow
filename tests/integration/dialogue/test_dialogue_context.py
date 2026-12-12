"""Context windows preserve nearby source evidence without selecting extra audio."""

import pytest
from tests.integration.dialogue.test_dialogue_fts import database as database

from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment
from clipflow.dialogue.store import save_transcript


@pytest.fixture
def transcript():
    return SpeechAnalysis(
        file_path="source.mp4",
        duration=20,
        segments=[SpeechSegment(text=f"Original line {i}.", start=i * 2, end=i * 2 + 1) for i in range(10)],
    )


def window(connection, transcript_id, segment_index):
    from clipflow.dialogue.retrieval.context import get_context_window

    return get_context_window(connection, transcript_id, segment_index)


def test_context_keeps_search_hit_separate_from_neighbors(database, transcript):
    transcript.segments[4].text = "Oh, that maid."
    transcript.segments[5].text = "She's probably dead."
    transcript_id = save_transcript(database, "source", transcript)

    result = window(database, transcript_id, 5)

    assert result["transcript_id"] == transcript_id
    assert result["match_segment_indexes"] == [5]
    assert result["context_segment_indexes"] == [3, 4, 6, 7]
    assert result["segments"] == [
        dict(segment_index=i, text=s.text, start=s.start, end=s.end)
        for i, s in enumerate(transcript.segments)
        if 3 <= i < 8
    ]
    assert result["clipped_before"] and result["clipped_after"]


@pytest.mark.parametrize(
    "index,indexes,before,after",
    [
        (0, [0, 1, 2], False, True),
        (1, [0, 1, 2, 3], False, True),
        (2, [0, 1, 2, 3, 4], False, True),
        (3, [1, 2, 3, 4, 5], True, True),
        (7, [5, 6, 7, 8, 9], True, False),
        (8, [6, 7, 8, 9], True, False),
        (9, [7, 8, 9], True, False),
    ],
)
def test_clipping_flags_reflect_source_boundaries(database, transcript, index, indexes, before, after):
    transcript_id = save_transcript(database, "source", transcript)
    result = window(database, transcript_id, index)
    assert [row["segment_index"] for row in result["segments"]] == indexes
    assert result["clipped_before"] is before
    assert result["clipped_after"] is after
    assert len(result["segments"]) <= 5


def test_single_segment_has_no_neighbors_or_clipped_context(database, transcript):
    transcript.segments = transcript.segments[:1]
    transcript_id = save_transcript(database, "source", transcript)
    result = window(database, transcript_id, 0)
    assert result["match_segment_indexes"] == [0]
    assert result["context_segment_indexes"] == []
    assert len(result["segments"]) == 1
    assert not result["clipped_before"] and not result["clipped_after"]


def test_context_does_not_mix_sources_or_revisions(database, transcript):
    original_id = save_transcript(database, "source", transcript)
    other = transcript.model_copy(deep=True)
    for segment in other.segments:
        segment.text = "Different evidence."
    revised_id = save_transcript(database, "source", other)
    foreign_id = save_transcript(database, "other-source", other)

    original = window(database, original_id, 5)
    assert all(row["text"].startswith("Original") for row in original["segments"])
    for transcript_id in (revised_id, foreign_id):
        result = window(database, transcript_id, 5)
        assert result["transcript_id"] == transcript_id
        assert all(row["text"] == "Different evidence." for row in result["segments"])


def test_missing_match_fails_even_when_neighbor_rows_exist(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    database.execute(
        "DELETE FROM speech_segments WHERE transcript_id=? AND segment_index=5", (transcript_id,)
    )
    with pytest.raises(ValueError, match="segment does not exist"):
        window(database, transcript_id, 5)


@pytest.mark.parametrize("kind", ["missing_revision", "empty_revision", "past_end"])
def test_missing_segments_are_explicit_errors(database, transcript, kind):
    if kind == "empty_revision":
        transcript.segments = []
    transcript_id = save_transcript(database, "source", transcript)
    if kind == "missing_revision":
        transcript_id = "missing"
    with pytest.raises(ValueError, match="segment does not exist"):
        window(database, transcript_id, 10 if kind == "past_end" else 0)


@pytest.mark.parametrize("transcript_id", [None, 1, "", " "])
def test_invalid_transcript_id_fails_before_sql(transcript_id):
    with pytest.raises(ValueError, match="transcript ID"):
        window(None, transcript_id, 0)


@pytest.mark.parametrize("index", [-1, True, False, 1.0, "1", None])
def test_invalid_index_fails_before_sql(index):
    with pytest.raises(ValueError, match="integer segment index"):
        window(None, "source", index)


def test_context_preserves_pending_transaction_and_does_not_start_one(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    assert not database.in_transaction
    window(database, transcript_id, 5)
    assert not database.in_transaction

    database.execute("BEGIN")
    pending_id = save_transcript(database, "pending", transcript)
    trace = []
    database.set_trace_callback(trace.append)
    assert window(database, pending_id, 5)["match_segment_indexes"] == [5]
    assert database.in_transaction
    assert not any(sql.startswith(("BEGIN", "COMMIT", "SAVEPOINT", "RELEASE", "ROLLBACK")) for sql in trace)
    database.rollback()
    assert database.execute("SELECT transcript_id FROM transcripts").fetchall() == [(transcript_id,)]


def test_modifying_returned_context_does_not_change_stored_text(database, transcript):
    transcript_id = save_transcript(database, "source", transcript)
    result = window(database, transcript_id, 5)
    result["segments"][0]["text"] = "Rewritten."
    assert window(database, transcript_id, 5)["segments"][0]["text"] == "Original line 3."


def _timed(starts_and_ends):
    return SpeechAnalysis(
        file_path="source.mp4",
        duration=200,
        segments=[SpeechSegment(text=f"Line {i}.", start=a, end=b) for i, (a, b) in enumerate(starts_and_ends)],
    )


def test_window_finishes_a_phrase_cut_at_its_edge(database):
    # Like Zabuza 42-44: the window would stop at 3, but 4 and 5 follow with sub-second pauses.
    spans = [(0, 1), (3, 4), (6, 7), (9, 10), (10.3, 11), (11.3, 12), (15, 16), (19, 20)]
    transcript_id = save_transcript(database, "source", _timed(spans))
    result = window(database, transcript_id, 1)
    assert [row["segment_index"] for row in result["segments"]] == [0, 1, 2, 3, 4, 5]
    assert result["clipped_after"] is True


def test_phrase_extension_is_bounded_and_symmetric(database):
    spans = [(i * 0.5, i * 0.5 + 0.4) for i in range(20)]
    transcript_id = save_transcript(database, "source", _timed(spans))
    result = window(database, transcript_id, 10)
    assert [row["segment_index"] for row in result["segments"]] == list(range(4, 17))
    assert result["clipped_before"] and result["clipped_after"]


def test_phrase_extension_stops_at_transcript_edges(database):
    spans = [(i * 0.5, i * 0.5 + 0.4) for i in range(5)]
    transcript_id = save_transcript(database, "source", _timed(spans))
    result = window(database, transcript_id, 2)
    assert [row["segment_index"] for row in result["segments"]] == [0, 1, 2, 3, 4]
    assert not result["clipped_before"] and not result["clipped_after"]
