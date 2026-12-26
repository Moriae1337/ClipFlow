"""Content-addressed source/image assets and a process-scoped writer lock."""

import os
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Union, cast

from clipflow.core.files import file_digest


def _lock_path(catalog_path, purpose):
    return Path(catalog_path).with_suffix(".describe.lock" if purpose == "description" else f".{purpose}.lock")


def _take(path, purpose):
    """Take the operating-system lock and return its open handle.

    Raises:
        RuntimeError: Another holder has the lock.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                posix_lock = cast(Any, fcntl)
                posix_lock.flock(handle.fileno(), posix_lock.LOCK_EX | posix_lock.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another {purpose} job is already using this catalog") from error
    except BaseException:
        handle.close()
        raise
    return handle


def _release(handle):
    try:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            posix_lock = cast(Any, fcntl)
            posix_lock.flock(handle.fileno(), posix_lock.LOCK_UN)
    finally:
        handle.close()


@contextmanager
def catalog_lock(catalog_path, purpose):
    """Reject overlapping writers; the operating system releases the lock on exit."""
    handle = _take(_lock_path(catalog_path, purpose), purpose)
    try:
        yield
    finally:
        _release(handle)


def source_signature(path):
    """Cheap detectable-mutation guard; content identity still comes from full hashing."""
    stat = Path(path).stat()
    return {name: getattr(stat, name) for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}


_FINGERPRINTS: dict[tuple, str] = {}
_FINGERPRINTS_GUARD = Lock()
_FINGERPRINTS_LIMIT = 256


def _fingerprint_key(path: Path, stat: os.stat_result) -> tuple:
    return (str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def cached_fingerprint(path: Path) -> str | None:
    """Return a known source identity without hashing an entire file for a short review."""
    key = _fingerprint_key(path, path.stat())
    with _FINGERPRINTS_GUARD:
        return _FINGERPRINTS.get(key)


def fingerprint_source(path: Union[str, Path]) -> str:
    """Hash complete source bytes, rejecting detectable mutation during reading.

    A file whose `source_signature` fields are unchanged reuses its digest from earlier in this
    process. Preparation and every source look re-read a whole episode.
    """
    path = Path(path)
    before = path.stat()
    key = _fingerprint_key(path, before)
    with _FINGERPRINTS_GUARD:
        known = _FINGERPRINTS.get(key)
    if known is not None:
        return known
    result = file_digest(path)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("Source changed while hashing")
    with _FINGERPRINTS_GUARD:
        if len(_FINGERPRINTS) >= _FINGERPRINTS_LIMIT:
            _FINGERPRINTS.pop(next(iter(_FINGERPRINTS)))
        _FINGERPRINTS[key] = result
    return result
