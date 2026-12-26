"""Store original transcript revisions and their source-clock segments."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Optional

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.sqlite import atomic_write


def transcript_digest(analysis: SpeechAnalysis) -> str:
    """Hash the unchanged recognition document, including original word timestamps."""
    raw = json.dumps(analysis.model_dump(mode="json"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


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


def latest_transcript_id(connection, source_id: str) -> Optional[str]:
    """Return the most recently stored transcript revision of a source, or None."""
    row = connection.execute(
        "SELECT transcript_id FROM transcripts WHERE source_id=? ORDER BY rowid DESC LIMIT 1",
        (source_id,),
    ).fetchone()
    return row[0] if row else None


def segment_preview(catalog: Path, source_id: str, start: float, end: float) -> list[dict]:
    """Read up to three overlapping segments in source seconds without loading the full transcript."""
    with closing(sqlite3.connect(catalog.as_uri() + "?mode=ro", uri=True, timeout=0.1)) as connection:
        revision = latest_transcript_id(connection, source_id)
        rows = connection.execute(
            """SELECT start, end, substr(text, 1, 161) FROM speech_segments
               WHERE transcript_id=? AND end>? AND start<? ORDER BY segment_index LIMIT 3""",
            (revision, start, end),
        )
        return [dict(start=round(a, 3), end=round(b, 3), text=text if len(text) <= 160 else text[:157] + "...")
                for a, b, text in rows]
