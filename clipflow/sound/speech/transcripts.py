"""Recognize speech with Faster-Whisper and keep transcript revisions in source seconds."""

import hashlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from sqlite3 import Connection
from typing import cast

from pydantic import BaseModel, Field

from clipflow.core.hardware import is_cuda_runtime_failure
from clipflow.core.processes import run_checked
from clipflow.core.sqlite import atomic_write, connect_sqlite
from clipflow.sound.audio import AUDIO_SAMPLE_RATE

logger = logging.getLogger(__name__)
DEFAULT_ASR_MODEL = "turbo"

_VERSION = 9
_SCHEMA = """CREATE TABLE transcripts(
        transcript_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
        transcript_sha256 TEXT NOT NULL, original_json TEXT NOT NULL,
        UNIQUE(source_id, transcript_sha256))"""


class WordTimestamp(BaseModel):
    """One word with its times in source seconds and a confidence from 0 to 1."""

    word: str
    start: float
    end: float
    probability: float = 1.0


class SpeechSegment(BaseModel):
    """One phrase with its times in source seconds."""

    text: str
    start: float
    end: float
    words: list[WordTimestamp] = Field(default_factory=list)


class SpeechAnalysis(BaseModel):
    """The transcript of one file, whose `duration` is in seconds."""

    file_path: str
    language: str = "en"
    duration: float
    segments: list[SpeechSegment] = Field(default_factory=list)


def _configure_cuda_libraries() -> None:
    """Expose Windows CUDA 12 DLLs bundled with the optional PyTorch installation."""
    if os.name != "nt":
        return
    try:
        library_dir = cast(Path, distribution("torch").locate_file("torch/lib"))
    except PackageNotFoundError:
        return
    # CTranslate2 loads CUDA DLLs by name; the NVIDIA driver alone does not supply them.
    if not (library_dir / "cublas64_12.dll").is_file():
        return
    paths = os.environ.get("PATH", "").split(os.pathsep)
    if str(library_dir) not in paths:
        os.environ["PATH"] = os.pathsep.join([str(library_dir), *paths])


def _recognize(audio: Path, device: str) -> SpeechAnalysis:
    """Load the model on one device and read the whole file."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as error:
        raise RuntimeError("Speech recognition needs the faster-whisper package.") from error
    model = WhisperModel(DEFAULT_ASR_MODEL, device=device, compute_type="float16" if device == "cuda" else "int8")
    found, info = model.transcribe(str(audio), language=None, word_timestamps=True, beam_size=5, vad_filter=True)
    segments = [
        SpeechSegment(text=segment.text.strip(), start=float(segment.start), end=float(segment.end), words=[
            WordTimestamp(word=word.word.strip(), start=float(word.start), end=float(word.end),
                          probability=float(word.probability)) for word in segment.words or ()])
        for segment in found  # Recognition runs while this is read.
    ]
    return SpeechAnalysis(file_path=str(audio), language=info.language, duration=float(info.duration), segments=segments)


def _cuda_visible() -> bool:
    """Ask the inference library itself, since PyTorch may see another set of devices."""
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except ImportError:
        return False


def recognize_speech(audio: Path) -> SpeechAnalysis:
    """Recognize words on the clock of the file, on CUDA when it works and otherwise on the processor.

    Raises:
        RuntimeError: The recognition package is missing or the model failed.
    """
    _configure_cuda_libraries()
    if _cuda_visible():
        try:
            return _recognize(audio, "cuda")
        except Exception as error:
            if not is_cuda_runtime_failure(error):
                raise
            reason = str(error)
        # Outside the handler, so its traceback no longer keeps the model in graphics memory.
        logger.warning("Faster-Whisper CPU fallback: %s", reason)
    return _recognize(audio, "cpu")


def initialize_catalog(connection: Connection) -> None:
    """Create an empty catalog in one step, or check an existing one without changing it.

    Raises:
        ValueError: The database has another version or shape, or a transaction is open.
    """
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
    """Open the transcript database, creating it if needed, and close it afterwards."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(connect_sqlite(path)) as connection:
        initialize_catalog(connection)
        yield connection


def transcript_snapshot(connection: Connection, source_id: str) -> tuple[str | None, SpeechAnalysis | None]:
    """Return the ID and words of a source's latest transcript, or two `None` values."""
    row = connection.execute(
        "SELECT transcript_id, original_json FROM transcripts WHERE source_id=? ORDER BY rowid DESC LIMIT 1",
        (source_id,),
    ).fetchone()
    if row is None:
        return None, None
    return row[0], SpeechAnalysis.model_validate_json(row[1])


def save_transcript(connection: Connection, source_id: str, analysis: SpeechAnalysis) -> str:
    """Store a transcript as the source's new revision, unless the same one exists.

    Returns:
        The transcript's ID.
    """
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
    """Recognize the first audio track of a file, on the clock of that file.

    Raises:
        ValueError: The file has no readable audio track.
        RuntimeError: Recognition failed.
    """
    source = video.resolve()
    with tempfile.TemporaryDirectory(prefix="clipflow_dialogue_") as directory:
        audio = Path(directory) / "source.wav"
        try:
            run_checked([
                "ffmpeg", "-nostdin", "-y", "-i", str(source), "-map", "0:a:0", "-vn",
                "-ac", "2", "-ar", str(AUDIO_SAMPLE_RATE), str(audio),
            ])
        except RuntimeError as error:
            raise ValueError("Source has no readable dialogue audio") from error
        analysis = recognize_speech(audio)
    analysis.file_path = str(source)
    return analysis


def validate_transcript(analysis: SpeechAnalysis) -> None:
    """Check that times are ordered, stay inside the file and confidences lie from 0 to 1.

    Raises:
        ValueError: A time or a confidence is invalid.
    """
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
