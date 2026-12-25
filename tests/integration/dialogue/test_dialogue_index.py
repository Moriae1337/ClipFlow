"""Transcript storage retains original speech and atomic revision boundaries."""

import json
import sqlite3
from contextlib import closing

import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis, SpeechSegment, WordTimestamp


@pytest.fixture
def database(tmp_path):
    from clipflow.core.migrations import migrate
    from clipflow.core.sqlite import connect_sqlite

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


def test_duplicate_import_reuses_the_revision_without_duplicating_segments(database, analysis):
    from clipflow.source.dialogue.transcript_store import save_transcript

    connection, _ = database
    first = save_transcript(connection, "source", analysis)
    assert save_transcript(connection, "source", analysis) == first
    assert connection.execute("SELECT count(*) FROM transcripts").fetchone() == (1,)
    assert connection.execute("SELECT count(*) FROM speech_segments").fetchone() == (2,)


def test_changed_words_create_a_new_revision_and_retain_the_original(database, analysis):
    from clipflow.source.dialogue.transcript_store import save_transcript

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
    from clipflow.source.dialogue.transcript_store import save_transcript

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


def test_missing_transcript_returns_none(database):
    from clipflow.source.dialogue.transcript_store import get_transcript

    connection, _ = database
    assert get_transcript(connection, "missing") is None
