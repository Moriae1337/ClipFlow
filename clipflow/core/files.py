"""Write files safely, lock them between processes and identify them by content."""

import hashlib
import json
import logging
import os
import shutil
import stat
import sys
import tempfile
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from functools import lru_cache, wraps
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO
from uuid import uuid4


def direct(path: Path, kind: str = "file") -> Path:
    """Return an absolute path unless a link or junction leads it elsewhere.

    Args:
        kind: What the path is for, named in the error.

    Raises:
        ValueError: For a relative or redirected path.
    """
    if path.resolve() != path:
        raise ValueError(f"Expected a direct absolute {kind} path without links: {path.name}")
    return path


def _force_remove(function: Callable[[str], Any], path: str,
                  error: tuple[type[BaseException], BaseException, TracebackType]) -> Any:
    """Retry an entry that Windows refuses to delete because it is read-only or still in use."""
    if isinstance(error[1], FileNotFoundError):
        return
    os.chmod(path, stat.S_IWRITE)
    for attempt in range(8):
        try:
            return function(path)
        except PermissionError as error:
            # A renderer that was just stopped still holds its working folder for a moment.
            if getattr(error, "winerror", None) != 32 or attempt == 7:
                raise
            time.sleep(0.05 * 2 ** attempt)


def move_settled(move: Callable[..., None], staged: str | Path, target: str | Path) -> None:
    """Call `os.replace` or `os.rename`, waiting out Windows readers and scanners that briefly deny it."""
    for attempt in range(4):
        try:
            return move(staged, target)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32) or attempt == 3:
                raise
            time.sleep(0.02 * (attempt + 1))


def publish_new(staged: str | Path, target: str | Path) -> None:
    """Give a finished file its final name in one step, never replacing an existing one.

    The staged name is gone afterwards. A sandboxed client was denied hard links, and
    renaming on Windows needs none while still refusing an existing target.

    Raises:
        FileExistsError: If the target exists.
    """
    if os.name == "nt":
        move_settled(os.rename, staged, target)
        return
    try:
        os.link(staged, target)
    except FileExistsError:
        raise
    except OSError:
        # exFAT and some network drives have no hard links: claim the name, then move over the claim.
        os.close(os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        try:
            os.replace(staged, target)
        except OSError:
            os.unlink(target)
            raise
    else:
        os.unlink(staged)  # Several readers refuse a file that still has a second name.


class StagingDirectory:
    """Create a scratch directory that inherits the access rights of its parent.

    `tempfile.TemporaryDirectory` makes a private directory. On Windows, recent Python versions restrict it
    to the owner and administrators, and a file renamed out of it keeps that restriction. A
    sandboxed client could not read a finished MP4, so its delivery was refused.

    Use it for anything moved into a workspace. Keep `tempfile` for scratch data that is only deleted.
    """

    def __init__(self, dir: str | Path, prefix: str = "tmp") -> None:
        self.name = str(Path(dir) / f"{prefix}{uuid4().hex[:12]}")
        os.mkdir(self.name)

    def __enter__(self) -> str:
        return self.name

    def __exit__(self, *_: object) -> None:
        self.cleanup()

    def cleanup(self) -> None:
        """Delete the directory. A directory that was itself moved away is not an error."""
        if os.path.lexists(self.name):
            shutil.rmtree(self.name, onerror=_force_remove)


logger = logging.getLogger(__name__)


def canonical_json_dumps(value: Any) -> str:
    """Serialize value to compact canonical JSON with sorted keys and no NaN."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def digest_json(value: Any) -> str:
    """Compute sha256 hex digest of the canonical JSON representation of value."""
    return hashlib.sha256(canonical_json_dumps(value).encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, value: Any, *, ensure_ascii: bool = True, overwrite: bool = True) -> None:
    """Replace JSON through a same-directory temporary file.

    Raises:
        ValueError: For non-finite numbers; partial JSON is never published.
        FileExistsError: If overwrite is disabled and the destination exists.
        OSError: If publication fails; cleanup failures are logged separately.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=".clipflow-json-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(value, output, indent=2, allow_nan=False, ensure_ascii=ensure_ascii)
        if overwrite:
            move_settled(os.replace, temporary, path)
        else:
            publish_new(temporary, path)
    finally:
        try:
            Path(temporary).unlink(missing_ok=True)
        except OSError as error:
            logger.warning("Temporary JSON cleanup failed for %s: %s", temporary, error)


_FINGERPRINT_BYTES = 65536


def cached_by_file(read: Callable[..., Any]) -> Callable[..., Any]:
    """Remember what `read(path)` returned until the file's size or modification time changes.

    Failures are not remembered. Callers share the result and must not change it.
    """
    @lru_cache(maxsize=512)
    def known(path, size, modified):
        return read(path)

    @wraps(read)
    def cached(path):
        try:
            info = os.stat(path)
        except OSError:
            return read(path)
        return known(path, info.st_size, info.st_mtime_ns)

    return cached


def file_digest(path: Path) -> str:
    """Hash a complete file in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_identity(path: Path) -> tuple[int, ...]:
    """Return the numbers that change when a file is replaced or rewritten."""
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=256)
def _stable_digest(path: Path, identity: tuple[int, ...]) -> str:
    digest = file_digest(path)
    if _file_identity(path) != identity:
        raise ValueError("Source changed while hashing")
    return digest


def fingerprint_source(path: str | Path) -> str:
    """Reuse a full content hash until the source identity or metadata changes."""
    source = Path(path).resolve()
    return _stable_digest(source, _file_identity(source))


def source_signature(path: Path, name: str | None = None) -> str:
    """Hash absolute path, size/mtime and bounded head/tail file samples.

    Args:
        name: Stands in for the absolute path, so moving the file's folder keeps the signature.
    """
    stat = path.stat()
    fingerprint = hashlib.sha256()
    fingerprint.update((name or str(path.resolve())).encode("utf-8"))
    fingerprint.update(f"{stat.st_size}:{stat.st_mtime_ns}".encode("ascii"))
    with path.open("rb") as source:
        fingerprint.update(source.read(_FINGERPRINT_BYTES))
        if stat.st_size > _FINGERPRINT_BYTES:
            source.seek(max(0, stat.st_size - _FINGERPRINT_BYTES))
            fingerprint.update(source.read(_FINGERPRINT_BYTES))
    return fingerprint.hexdigest()


def _take_lock(path: Path, purpose: str) -> BinaryIO:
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
            if sys.platform == "win32":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another {purpose} job is already using this file") from error
    except BaseException:
        handle.close()
        raise
    return handle


def _release_lock(handle: BinaryIO) -> None:
    """Unlock and close a handle from `_take_lock`."""
    try:
        handle.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


@contextmanager
def file_lock(target: str | Path, purpose: str, *, wait_seconds: float = 0) -> Iterator[None]:
    """Let one process at a time work on `target`, through a `.<purpose>.lock` file beside it.

    Args:
        purpose: Kind of work; different kinds do not block each other.
        wait_seconds: How long to retry before giving up.

    Raises:
        RuntimeError: Another process still holds the lock.
    """
    path = Path(target).with_suffix(f".{purpose}.lock")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            handle = _take_lock(path, purpose)
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)
    try:
        yield
    finally:
        _release_lock(handle)
