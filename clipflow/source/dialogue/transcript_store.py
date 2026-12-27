"""Cache recognition results and store transcript revisions on the source clock."""

import hashlib
import json
import logging
import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from threading import Lock
from typing import Callable, Optional

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.files import digest_json, source_signature
from clipflow.core.sqlite import atomic_write
from clipflow.source.catalog.catalog_cache import fingerprint_source

logger = logging.getLogger(__name__)
_CACHE_FORMAT = 1
_PUBLICATION_LOCK = Lock()


class SpeechCache:
    """Reuse transcripts across runs and file moves within a bounded disk budget."""

    def __init__(self, directory: Path, max_bytes: int = 1024**3):
        if max_bytes <= 0:
            raise ValueError("Cache size limit must be positive.")
        self.directory = Path(directory)
        self.max_bytes = max_bytes

    def _publish(self, entry: Path, content: bytes) -> None:
        """Replace one transcript atomically and evict the least recently used entries."""
        self.directory.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(prefix="cf-tmp-", suffix=".tmp", dir=self.directory)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(content)
            with _PUBLICATION_LOCK:
                os.replace(temporary, entry)
                files = [(p, p.stat()) for p in self.directory.glob("cf-speech-*.json") if p.is_file()]
                total = sum(stat.st_size for _, stat in files)
                for path, stat in sorted(files, key=lambda item: item[1].st_mtime_ns):
                    if total <= self.max_bytes:
                        break
                    path.unlink(missing_ok=True)
                    total -= stat.st_size
        finally:
            Path(temporary).unlink(missing_ok=True)

    def speech_for(
        self, video_path: Path, settings: dict, transcribe: Callable[[], Optional[SpeechAnalysis]]
    ) -> Optional[SpeechAnalysis]:
        """Read either cache key, saving new transcripts under the content hash."""
        source = Path(video_path).resolve()
        schema = SpeechAnalysis.model_json_schema()

        def entry_for(identity) -> Path:
            key = digest_json(dict(format=_CACHE_FORMAT, source=identity, settings=settings, schema=schema))
            return self.directory / f"cf-speech-{key}.json"

        legacy = entry_for(source_signature(source))
        current = entry_for(fingerprint_source(source))
        for entry in (legacy, current):
            try:
                analysis = SpeechAnalysis.model_validate_json(entry.read_bytes())
            except (OSError, ValueError, TypeError):
                continue
            analysis.file_path = str(source)
            try:
                os.utime(entry, None)
            except OSError:
                pass
            return analysis

        fresh = transcribe()
        if fresh is not None:
            # The extracted WAV was temporary. Only the source video survives recognition.
            fresh.file_path = str(source)
            try:
                self._publish(current, fresh.model_dump_json().encode("utf-8"))
            except OSError as error:
                logger.warning("Could not save speech analysis cache: %s", error)
        return fresh


def save_transcript(connection, source_id: str, analysis: SpeechAnalysis) -> str:
    """Store a transcript revision and its original segments atomically."""
    if not isinstance(source_id, str) or not source_id.strip():
        raise ValueError("Source identity is required")

    document = analysis.model_dump(mode="json")
    digest = hashlib.sha256(json.dumps(document, sort_keys=True, allow_nan=False).encode()).hexdigest()
    transcript_id = f"{source_id}:{digest}"
    original = json.dumps(document, allow_nan=False)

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
