"""Transcript storage retains original speech and atomic revision boundaries."""

import json
import sqlite3

import pytest

from clipflow.core.contracts.sound.speech import SpeechAnalysis, SpeechSegment, WordTimestamp
from clipflow.sound.transcripts import open_transcripts, save_transcript, transcript_snapshot


@pytest.fixture
def connection(tmp_path):
    with open_transcripts(tmp_path / "library.sqlite3") as catalog:
        yield catalog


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


def test_duplicate_import_reuses_the_revision(connection, analysis):
    first = save_transcript(connection, "source", analysis)
    assert save_transcript(connection, "source", analysis) == first
    assert connection.execute("SELECT count(*) FROM transcripts").fetchone() == (1,)
    assert transcript_snapshot(connection, "source") == (first, analysis)


def test_changed_words_create_a_new_revision_and_retain_the_original(connection, analysis):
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
    assert transcript_snapshot(connection, "source") == (second, revised)


def test_write_failure_rolls_back_the_entire_new_revision(connection, analysis):
    connection.execute(
        "CREATE TRIGGER reject_revision AFTER INSERT ON transcripts "
        "BEGIN SELECT RAISE(ABORT, 'revision rejected'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="revision rejected"):
        save_transcript(connection, "source", analysis)
    assert connection.execute("SELECT count(*) FROM transcripts").fetchone() == (0,)
    assert not connection.in_transaction


def test_missing_transcript_returns_none(connection):
    assert transcript_snapshot(connection, "missing") == (None, None)
