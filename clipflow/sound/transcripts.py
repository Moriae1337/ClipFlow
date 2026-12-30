"""Recognize dialogue on demand and keep original transcript revisions on the source clock."""

import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from sqlite3 import Connection

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.sqlite import atomic_write, connect_sqlite

_VERSION = 9
_SCHEMA = """CREATE TABLE transcripts(
        transcript_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
        transcript_sha256 TEXT NOT NULL, original_json TEXT NOT NULL,
        UNIQUE(source_id, transcript_sha256))"""


def initialize_catalog(connection: Connection) -> None:
    """Create an empty catalog atomically or validate an existing one without changing it."""
    if connection.in_transaction:
        raise ValueError("Finish the current transaction before opening the catalog")
    connection.execute("PRAGMA foreign_keys=ON")
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version == 0:
        # Another writer may have initialized the database while we waited for the lock.
        with atomic_write(connection):
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                if connection.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
                    raise ValueError("Unsupported catalog database version")
                connection.execute(_SCHEMA)
                connection.execute(f"PRAGMA user_version={_VERSION}")
                return
    if version != _VERSION:
        raise ValueError("Unsupported catalog database version")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(transcripts)")}
    if not {"transcript_id", "source_id", "transcript_sha256", "original_json"} <= columns:
        raise ValueError("Database is missing required catalog tables or columns")


@contextmanager
def open_transcripts(path: Path) -> Iterator[Connection]:
    """Open the transcript database and close it even if validation fails."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect_sqlite(path)) as connection:
        initialize_catalog(connection)
        yield connection


def transcript_snapshot(connection: Connection, source_id: str) -> tuple[str | None, SpeechAnalysis | None]:
    """Read the latest revision identifier and its words in one query."""
    row = connection.execute(
        "SELECT transcript_id, original_json FROM transcripts WHERE source_id=? ORDER BY rowid DESC LIMIT 1",
        (source_id,),
    ).fetchone()
    if row is None:
        return None, None
    return row[0], SpeechAnalysis.model_validate_json(row[1])


def save_transcript(connection: Connection, source_id: str, analysis: SpeechAnalysis) -> str:
    """Store a transcript revision with its original words atomically."""
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Source identity is required")

    document = analysis.model_dump(mode="json")
    digest = hashlib.sha256(json.dumps(document, sort_keys=True, allow_nan=False).encode()).hexdigest()
    transcript_id = f"{source_id}:{digest}"
    original = json.dumps(document, allow_nan=False)

    with atomic_write(connection):
        connection.execute(
            """INSERT INTO transcripts
               (transcript_id, source_id, transcript_sha256, original_json)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(source_id, transcript_sha256) DO NOTHING""",
            (transcript_id, source_id, digest, original),
        )
    return transcript_id


def transcribe_document(video: Path) -> SpeechAnalysis:
    """Recognize the first audio stream and keep the original video path."""
    from clipflow.sound.whisper import FasterWhisperEngine

    source = video.resolve()
    with closing(FasterWhisperEngine()) as engine:
        analysis = engine.transcribe_video(source)
    if analysis is None:
        raise ValueError("Source has no readable dialogue audio")
    analysis.file_path = str(source)
    return analysis


def validate_transcript(analysis: SpeechAnalysis) -> None:
    """Reject invalid source clocks, ordering and word confidence bounds."""
    if not math.isfinite(analysis.duration) or analysis.duration <= 0:
        raise ValueError("Invalid transcript duration/timestamps")

    previous = previous_end = -1.0
    for segment in analysis.segments:
        if (
            not all(math.isfinite(t) for t in (segment.start, segment.end))
            or not 0 <= segment.start < segment.end <= analysis.duration
            or segment.start < previous
            or segment.end < previous_end
        ):
            raise ValueError("Invalid or unordered transcript timestamps")

        previous = segment.start
        previous_end = segment.end
        word_start = segment.start
        word_end = segment.start

        for word in segment.words:
            if (
                not all(math.isfinite(t) for t in (word.start, word.end, word.probability))
                or not word_start <= word.start <= word.end <= segment.end
                or word.end < word_end
                or not 0 <= word.probability <= 1
            ):
                raise ValueError("Invalid word timestamps or confidence bounds")

            word_start = word.start
            word_end = word.end
