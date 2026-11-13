"""Store original transcript revisions and their source-clock segments."""

import json
from typing import Optional

from clipflow.contracts.speech import SpeechAnalysis
from clipflow.dialogue.speakers import transcript_digest
from clipflow.infrastructure.sqlite import atomic_write


def save_transcript(connection, source_id: str, analysis: SpeechAnalysis) -> str:
    """Store a transcript revision and its original segments atomically."""
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Source identity is required")

    digest = transcript_digest(analysis)
    transcript_id = f"{source_id}:{digest}"
    original = json.dumps(analysis.model_dump(mode="json"), allow_nan=False)

    with atomic_write(connection):
        inserted = connection.execute(
            """INSERT INTO transcripts
               (transcript_id, source_id, transcript_sha256, original_json)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(source_id, transcript_sha256) DO NOTHING""",
            (transcript_id, source_id, digest, original),
        )
        if inserted.rowcount:
            connection.executemany(
                """INSERT INTO speech_segments
                   (transcript_id, segment_index, start, end, text)
                   VALUES (?, ?, ?, ?, ?)""",
                [
                    (transcript_id, i, segment.start, segment.end, segment.text)
                    for i, segment in enumerate(analysis.segments)
                ],
            )

    return transcript_id


def get_transcript(connection, transcript_id: str) -> Optional[SpeechAnalysis]:
    """Restore original speech, or return None when the revision is absent."""
    row = connection.execute(
        "SELECT original_json FROM transcripts WHERE transcript_id=?",
        (transcript_id,),
    ).fetchone()

    if row is None:
        return None

    return SpeechAnalysis.model_validate_json(row[0])


def get_transcript_record(connection, transcript_id: str) -> tuple[str, SpeechAnalysis]:
    """Read one explicit revision with its retained source identity."""
    row = connection.execute(
        "SELECT source_id,original_json FROM transcripts WHERE transcript_id=?", (transcript_id,)
    ).fetchone()
    if row is None:
        raise ValueError("A selected transcript revision does not exist")
    return row[0], SpeechAnalysis.model_validate_json(row[1])


def get_segments(
    connection,
    transcript_id: str,
    start_index: int,
    stop_index: int,
) -> list[dict]:
    """Read ordered segments in the half-open index range [start, stop)."""
    if type(start_index) is not int or type(stop_index) is not int or not 0 <= start_index <= stop_index:
        raise ValueError("Provide nonnegative ordered integer indexes")

    rows = connection.execute(
        """SELECT segment_index, start, end, text
           FROM speech_segments
           WHERE transcript_id=?
             AND segment_index>=? AND segment_index<?
           ORDER BY segment_index""",
        (transcript_id, start_index, stop_index),
    ).fetchall()

    return [dict(segment_index=index, start=start, end=end, text=text) for index, start, end, text in rows]


def latest_transcript_id(connection, source_id: str) -> Optional[str]:
    """Return the most recently stored transcript revision of a source, or None."""
    row = connection.execute(
        "SELECT transcript_id FROM transcripts WHERE source_id=? ORDER BY rowid DESC LIMIT 1",
        (source_id,),
    ).fetchone()
    return row[0] if row else None


def find_segment_rows(
    connection,
    transcript_ids: tuple[str, ...],
    match: str,
    *,
    limit: int,
) -> list[dict]:
    """Execute a prepared FTS query without changing transaction boundaries."""
    placeholders = ",".join("?" for _ in transcript_ids)
    found = connection.execute(
        f"""SELECT count(*) FROM transcripts
            WHERE transcript_id IN ({placeholders})""",
        transcript_ids,
    ).fetchone()[0]
    if found != len(transcript_ids):
        raise ValueError("A selected transcript revision does not exist")

    rows = connection.execute(
        f"""SELECT s.transcript_id, t.source_id, s.segment_index,
                   s.start, s.end, s.text,
                   bm25(speech_search) AS lexical_rank
            FROM speech_search
            JOIN speech_segments AS s
              ON s.transcript_id=speech_search.transcript_id
             AND s.segment_index=speech_search.segment_index
            JOIN transcripts AS t ON t.transcript_id=s.transcript_id
            WHERE speech_search MATCH ?
              AND s.transcript_id IN ({placeholders})
            ORDER BY lexical_rank, s.transcript_id, s.segment_index
            LIMIT ?""",
        (match, *transcript_ids, limit),
    ).fetchall()

    fields = (
        "transcript_id",
        "source_id",
        "segment_index",
        "start",
        "end",
        "text",
        "lexical_rank",
    )
    return [dict(zip(fields, row)) for row in rows]
