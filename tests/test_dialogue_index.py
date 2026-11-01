"""Transcript storage retains original speech and atomic revision boundaries."""

import json
import sqlite3
from contextlib import closing

import pytest

from clipflow.contracts.speech import SpeechAnalysis, SpeechSegment, WordTimestamp


@pytest.fixture
def database(tmp_path):
    from clipflow.infrastructure.migrations import migrate
    from clipflow.infrastructure.sqlite import connect_sqlite

    path = tmp_path / "library.sqlite3"
    with closing(connect_sqlite(path)) as connection:
        migrate(connection)
        yield connection, path


@pytest.fixture
def analysis():
    return SpeechAnalysis(
        file_path="source.mp4",
        language="uk",
        duration=10,
        segments=[
            SpeechSegment(
                text="Я повернуся.",
                start=1,
                end=2,
                words=[
                    WordTimestamp(word="Я", start=1, end=1.2, probability=0.8),
                    WordTimestamp(word=" повернуся.", start=1.3, end=2, probability=0.9),
                ],
            ),
            SpeechSegment(text="Чекатиму.", start=4.25, end=5.75),
        ],
    )


def test_transcript_and_original_segments_are_committed_exactly(database, analysis):
    from clipflow.dialogue.speakers import transcript_digest
    from clipflow.dialogue.storage.store import save_transcript

    connection, path = database
    before = analysis.model_dump(mode="json")
    transcript_id = save_transcript(connection, "source", analysis)
    with closing(sqlite3.connect(path)) as reader:
        source, digest, original = reader.execute(
            "SELECT source_id,transcript_sha256,original_json FROM transcripts WHERE transcript_id=?",
            (transcript_id,),
        ).fetchone()
        assert source == "source" and digest == transcript_digest(analysis)
        assert json.loads(original) == before
        assert reader.execute(
            "SELECT segment_index,start,end,text FROM speech_segments WHERE transcript_id=? ORDER BY segment_index",
            (transcript_id,),
        ).fetchall() == [(i, s.start, s.end, s.text) for i, s in enumerate(analysis.segments)]
    assert analysis.model_dump(mode="json") == before
    assert not connection.in_transaction


def test_duplicate_import_reuses_the_revision_without_duplicating_segments(database, analysis):
    from clipflow.dialogue.storage.store import save_transcript

    connection, _ = database
    first = save_transcript(connection, "source", analysis)
    assert save_transcript(connection, "source", analysis) == first
    assert connection.execute("SELECT count(*) FROM transcripts").fetchone() == (1,)
    assert connection.execute("SELECT count(*) FROM speech_segments").fetchone() == (2,)


def test_changed_words_create_a_new_revision_and_retain_the_original(database, analysis):
    from clipflow.dialogue.storage.store import save_transcript

    connection, _ = database
    first = save_transcript(connection, "source", analysis)
    revised = analysis.model_copy(deep=True)
    revised.segments[0].text = "Ми повернемося."
    revised.segments[0].words[0].word = "Ми"
    revised.segments[0].words[1].word = " повернемося."
    second = save_transcript(connection, "source", revised)
    assert second != first
    rows = connection.execute("SELECT transcript_id,original_json FROM transcripts").fetchall()
    assert {key: json.loads(value) for key, value in rows} == {
        first: analysis.model_dump(mode="json"),
        second: revised.model_dump(mode="json"),
    }
    assert connection.execute("SELECT count(*) FROM speech_segments").fetchone() == (4,)


def test_segment_write_failure_rolls_back_the_entire_new_revision(database, analysis):
    from clipflow.dialogue.storage.store import save_transcript

    connection, _ = database
    connection.execute(
        "CREATE TRIGGER reject_second_segment BEFORE INSERT ON speech_segments "
        "WHEN NEW.segment_index=1 BEGIN SELECT RAISE(ABORT, 'segment rejected'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="segment rejected"):
        save_transcript(connection, "source", analysis)
    assert connection.execute("SELECT count(*) FROM transcripts").fetchone() == (0,)
    assert connection.execute("SELECT count(*) FROM speech_segments").fetchone() == (0,)
    assert not connection.in_transaction


def test_transcript_save_preserves_the_outer_transaction(database, analysis):
    from clipflow.dialogue.storage.store import save_transcript

    connection, _ = database
    connection.execute("BEGIN")
    save_transcript(connection, "source", analysis)
    assert connection.in_transaction
    connection.rollback()
    assert connection.execute("SELECT count(*) FROM transcripts").fetchone() == (0,)
    assert connection.execute("SELECT count(*) FROM speech_segments").fetchone() == (0,)


@pytest.mark.parametrize("source_id", ["", "  ", None])
def test_missing_source_identity_is_rejected_before_writing(database, analysis, source_id):
    from clipflow.dialogue.storage.store import save_transcript

    connection, _ = database
    with pytest.raises(ValueError, match="Source identity"):
        save_transcript(connection, source_id, analysis)
    assert connection.execute("SELECT count(*) FROM transcripts").fetchone() == (0,)


def test_get_transcript_restores_the_requested_revision_after_reopening(database, analysis):
    from clipflow.dialogue.storage.store import get_transcript, save_transcript

    connection, path = database
    first = save_transcript(connection, "source", analysis)
    revised = analysis.model_copy(deep=True)
    revised.segments[1].text = "Інші слова."
    second = save_transcript(connection, "source", revised)
    with closing(sqlite3.connect(path)) as reader:
        assert get_transcript(reader, first) == analysis
        assert get_transcript(reader, second) == revised


@pytest.mark.parametrize(
    "start,stop,indexes",
    [
        (0, 1, [0]),
        (1, 2, [1]),
        (0, 10, [0, 1]),
        (2, 6, []),
        (1, 1, []),
    ],
)
def test_get_segments_preserves_original_indexes_and_half_open_bounds(
    database, analysis, start, stop, indexes
):
    from clipflow.dialogue.storage.store import get_segments, save_transcript

    connection, _ = database
    transcript_id = save_transcript(connection, "source", analysis)
    other = analysis.model_copy(deep=True)
    other.segments[0].text = "Unrelated source."
    save_transcript(connection, "other", other)
    assert get_segments(connection, transcript_id, start, stop) == [
        dict(
            segment_index=i,
            start=analysis.segments[i].start,
            end=analysis.segments[i].end,
            text=analysis.segments[i].text,
        )
        for i in indexes
    ]


def test_missing_transcript_returns_none_and_no_segments(database):
    from clipflow.dialogue.storage.store import get_segments, get_transcript

    connection, _ = database
    assert get_transcript(connection, "missing") is None
    assert get_segments(connection, "missing", 0, 10) == []


@pytest.mark.parametrize("start,stop", [(True, 2), (0, False), ("0", 1), (0, 1.5), (-1, 1), (2, 1)])
def test_invalid_segment_range_is_rejected_before_querying(database, start, stop):
    from clipflow.dialogue.storage.store import get_segments

    connection, _ = database
    trace = []
    connection.set_trace_callback(trace.append)
    with pytest.raises(ValueError, match="nonnegative ordered integer indexes"):
        get_segments(connection, "missing", start, stop)
    assert trace == []


@pytest.mark.parametrize("outer_transaction", [False, True])
def test_transcript_reads_do_not_write_or_finish_a_transaction(database, analysis, outer_transaction):
    from clipflow.dialogue.storage.store import get_segments, get_transcript, save_transcript

    connection, _ = database
    transcript_id = save_transcript(connection, "source", analysis)
    if outer_transaction:
        connection.execute("INSERT INTO sources VALUES ('pending','pending.mp4')")
    trace = []
    connection.set_trace_callback(trace.append)
    assert get_transcript(connection, transcript_id) == analysis
    assert len(get_segments(connection, transcript_id, 0, 2)) == 2
    assert trace and all(sql.startswith("SELECT") for sql in trace)
    assert connection.in_transaction == outer_transaction
    connection.rollback()
    assert connection.execute("SELECT count(*) FROM sources WHERE source_id='pending'").fetchone() == (0,)
