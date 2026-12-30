"""Serialize concurrent writers across processes."""

import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast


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
            raise RuntimeError(f"Another {purpose} job is already using this file") from error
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
def file_lock(target, purpose, *, wait_seconds=0):
    """Serialize writers, failing immediately unless a wait limit is given."""
    path = Path(target).with_suffix(f".{purpose}.lock")
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            handle = _take(path, purpose)
            break
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)
    try:
        yield
    finally:
        _release(handle)
