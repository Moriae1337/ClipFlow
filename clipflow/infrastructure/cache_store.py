"""Atomic bounded disk entries; independent of media analysis and schemas."""

import logging
import os
import tempfile
from pathlib import Path
from threading import RLock
from typing import List, Optional

from clipflow.infrastructure.data_paths import cache_root

logger = logging.getLogger("clipflow.infrastructure.cache")
DEFAULT_MAX_BYTES = 1024 * 1024 * 1024
CACHE_ENTRY_FORMATS = {
    "candidates": "json",
    "cards": "zip",
    "descriptions": "json",
    "speech": "json",
    "focus": "json",
}
CACHE_FILE_PATTERNS = tuple(f"cf-{kind}-*.{suffix}" for kind, suffix in CACHE_ENTRY_FORMATS.items())
CACHE_KEY_CHARACTERS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")


def default_cache_dir() -> Path:
    """Resolve the shared cache directory from override or user-level defaults."""
    configured = cache_root()
    if configured is not None:
        return configured
    if os.name == "nt":
        return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "ClipFlow" / "Cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "clipflow"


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

    def _entry_path(self, kind: str, key: str, suffix: str) -> Path:
        """Validate entry format and ASCII key before constructing a path.

        :raises ValueError: For unsupported formats or unsafe/empty keys.
        """
        if CACHE_ENTRY_FORMATS.get(kind) != suffix:
            raise ValueError("Unsupported cache entry format.")
        if (
            not isinstance(key, str)
            or not key
            or any(character not in CACHE_KEY_CHARACTERS for character in key)
        ):
            raise ValueError("Invalid cache entry key.")
        return self._path(kind, key, suffix)

    def read_entry(self, kind: str, key: str, suffix: str) -> Optional[bytes]:
        """Read an entry and touch its LRU timestamp after a successful read.

        :returns: Bytes, or ``None`` for missing/unreadable entries.
        :raises ValueError: For unsupported formats or unsafe keys.
        """
        path = self._entry_path(kind, key, suffix)
        try:
            content = path.read_bytes()
        except OSError:
            return None
        self._touch(path)
        return content

    def write_entry(self, kind: str, key: str, suffix: str, content: bytes) -> None:
        """Atomically publish bytes and enforce the shared disk budget.

        :raises ValueError: For unsupported formats or unsafe keys.
        :raises OSError: If publication or temporary-file cleanup fails.
        """
        self._write_atomic(self._entry_path(kind, key, suffix), content)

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

        :returns: Number of removed files.
        :raises OSError: If an entry cannot be removed.
        """
        removed = 0
        for path in self._cache_files():
            path.unlink()
            removed += 1
        return removed

    def size_bytes(self) -> int:
        """Return the total bytes of cache-owned entries."""
        return sum(path.stat().st_size for path in self._cache_files())

    def entry_count(self) -> int:
        """Return the number of cache-owned files."""
        return len(self._cache_files())
