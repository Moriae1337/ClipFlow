"""Reuse complete transcripts across runs within one bounded disk cache."""

import logging
import os
import tempfile
from pathlib import Path
from threading import RLock
from typing import Callable, List, Optional

from clipflow.core.contracts.sound.speech import SpeechAnalysis
from clipflow.core.files import digest_json, source_signature

DEFAULT_MAX_BYTES = 1024 * 1024 * 1024
CACHE_ENTRY_FORMATS = {
    "candidates": "json",
    "cards": "zip",
    "descriptions": "json",
    "speech": "json",
    "focus": "json",
}
CACHE_FILE_PATTERNS = tuple(f"cf-{kind}-*.{suffix}" for kind, suffix in CACHE_ENTRY_FORMATS.items())


class DiskCacheStore:
    """Store validated entries within one atomic-write/LRU budget."""

    def __init__(self, directory: Path, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError("Cache size limit must be positive.")
        self.directory = Path(directory)
        self.max_bytes = max_bytes
        self._publication_lock = RLock()

    def _path(self, kind: str, key: str, suffix: str) -> Path:
        """Format an internal entry path without validating its key."""
        return self.directory / f"cf-{kind}-{key}.{suffix}"

    def _touch(self, path: Path) -> None:
        """Update LRU time, ignoring unavailable files or metadata writes."""
        try:
            os.utime(path, None)
        except OSError:
            pass

    def _write_atomic(self, destination: Path, content: bytes) -> None:
        """Replace an entry from a same-directory temporary file, then prune."""
        with self._publication_lock:
            self.directory.mkdir(parents=True, exist_ok=True)
            descriptor, temporary_name = tempfile.mkstemp(prefix="cf-tmp-", suffix=".tmp", dir=self.directory)
            try:
                with os.fdopen(descriptor, "wb") as temporary:
                    temporary.write(content)
                os.replace(temporary_name, destination)
                self.prune()
            finally:
                if os.path.exists(temporary_name):
                    os.unlink(temporary_name)

    def _cache_files(self) -> List[Path]:
        """List cache-owned formats only; durable project assets are excluded."""
        if not self.directory.is_dir():
            return []
        return [
            path for pattern in CACHE_FILE_PATTERNS for path in self.directory.glob(pattern) if path.is_file()
        ]

    def prune(self) -> None:
        """Evict oldest entries until the byte budget is met; log I/O failures."""
        with self._publication_lock:
            try:
                files = [(path, path.stat()) for path in self._cache_files()]
                total = sum(stat.st_size for _, stat in files)
                for path, stat in sorted(files, key=lambda item: item[1].st_mtime_ns):
                    if total <= self.max_bytes:
                        break
                    path.unlink(missing_ok=True)
                    total -= stat.st_size
            except OSError as error:
                logger.warning("Could not prune video cache: %s", error)

    def clear(self) -> int:
        """Delete cache-owned entries while preserving durable assets.

        Returns:
            Number of removed files.

        Raises:
            OSError: If an entry cannot be removed.
        """
        removed = 0
        for path in self._cache_files():
            path.unlink()
            removed += 1
        return removed


logger = logging.getLogger(__name__)
_CACHE_FORMAT = 1


class SpeechCache(DiskCacheStore):
    """Key transcripts by file signature, recognition settings and schema.

    Args:
        identify: Content hash of a video; with it a moved or copied file reuses its transcript.
    """

    def __init__(self, *args, identify: Optional[Callable[[Path], str]] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._identify = identify

    def speech_for(
        self,
        video_path: Path,
        settings: dict,
        transcribe: Callable[[], Optional[SpeechAnalysis]],
    ) -> Optional[SpeechAnalysis]:
        """Reuse a transcript or transcribe once, retaining the durable source path.

        Args:
            transcribe: Called only on a miss; exceptions and cancellation propagate.

        Returns:
            Transcript, or `None` when the callback reports unreadable audio.
        """
        source = Path(video_path).resolve()

        def entry_for(identity) -> Path:
            key = digest_json(
                {
                    "format": _CACHE_FORMAT,
                    "source": identity,
                    "settings": settings,
                    "schema": SpeechAnalysis.model_json_schema(),
                }
            )
            return self._path("speech", key, "json")

        entry = entry_for(source_signature(source))
        entries = [entry, entry_for(self._identify(source))] if self._identify else [entry]
        for entry in entries:
            try:
                analysis = SpeechAnalysis.model_validate_json(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                continue
            # The extracted WAV was temporary; retain a durable source reference.
            analysis.file_path = str(source)
            self._touch(entry)
            logger.info("Speech analysis cache hit: %s (%d segments)", source.name, len(analysis.segments))
            return analysis

        logger.info("Speech analysis cache miss: %s; running Whisper", source.name)
        analysis = transcribe()
        if analysis is None:
            return None
        analysis.file_path = str(source)
        try:
            # The last entry follows the content, so it outlives a move of the file.
            self._write_atomic(entries[-1], analysis.model_dump_json().encode("utf-8"))
        except OSError as error:
            logger.warning("Could not save speech analysis cache: %s", error)
        return analysis
