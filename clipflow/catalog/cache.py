"""Content-addressed source/image assets and a process-scoped writer lock."""

import hashlib
import os
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from threading import Lock
from typing import Any, Optional, cast


_SHARED: ContextVar[Optional[dict]] = ContextVar("shared_catalog_locks", default=None)
_SHARED_GUARD = Lock()


@contextmanager
def shared_catalog_locks():
    """Let threads started inside share each catalog lock that one of them takes.

    Song chapters run side by side in one job; another process is still rejected.
    """
    token = _SHARED.set({})
    try:
        yield
    finally:
        _SHARED.reset(token)


def _lock_path(catalog_path, purpose):
    return Path(catalog_path).with_suffix(".describe.lock" if purpose == "description" else f".{purpose}.lock")


def _take(path, purpose):
    """Take the operating-system lock and return its open handle.

    :raises RuntimeError: Another holder has the lock.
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
    path = _lock_path(catalog_path, purpose)
    shared = _SHARED.get()
    if shared is None:
        handle = _take(path, purpose)
        try:
            yield
        finally:
            _release(handle)
        return
    key = str(path.resolve())
    with _SHARED_GUARD:
        if key not in shared:
            shared[key] = [0, _take(path, purpose)]
        shared[key][0] += 1
    try:
        yield
    finally:
        with _SHARED_GUARD:
            shared[key][0] -= 1
            if shared[key][0] == 0:
                _release(shared.pop(key)[1])


def description_lock(catalog_path):
    """Preserve the existing description-job lock path and error contract."""
    return catalog_lock(catalog_path, "description")


def _image_path(root, digest):
    root = Path(root).resolve()
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid evidence image digest")
    path = root / "assets" / f"{digest}.jpg"
    if path.resolve().parent != root / "assets" or path.is_symlink():
        raise ValueError("Evidence image must remain inside catalog assets")
    return path


def read_evidence_image(root, evidence):
    """Read verified image bytes; missing or corrupt assets require regeneration."""
    digest = evidence["sha256"]
    path = _image_path(root, digest)
    if evidence["image"] != f"assets/{digest}.jpg":
        raise ValueError("Evidence image path does not match its digest")
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    return data if hashlib.sha256(data).hexdigest() == digest else None


def save_evidence_image(root, data):
    """Publish a sampled JPEG atomically and return its content identity."""
    digest = hashlib.sha256(data).hexdigest()
    path = _image_path(root, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        descriptor, temporary = tempfile.mkstemp(prefix="image-", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as output:
                output.write(data)
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return {"sha256": digest, "image": f"assets/{digest}.jpg"}


def source_signature(path):
    """Cheap detectable-mutation guard; content identity still comes from full hashing."""
    stat = Path(path).stat()
    return {name: getattr(stat, name) for name in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}


def fingerprint_source(path: Path) -> str:
    """Hash complete source bytes, rejecting detectable mutation during reading."""
    path = Path(path)
    before = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ValueError("Source changed while hashing")
    return digest.hexdigest()
