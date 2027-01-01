"""Coordinate the Live player, watched folders and short writes across processes."""

import ctypes
import hashlib
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path
from typing import Any

from clipflow.core.project_folder import settings_file


def _function(library: str, name: str, result: Any, *arguments) -> Any:
    if sys.platform != "win32":
        raise OSError("Expected Windows")
    function = getattr(ctypes.WinDLL(library, use_last_error=True), name)
    function.restype = result
    function.argtypes = arguments
    return function


def _identity(folder: Path) -> str:
    return hashlib.sha256(os.fsencode(os.path.normcase(str(folder)))).hexdigest()


def _name(folder: Path) -> str:
    return "Local\\ClipFlow.Live." + _identity(folder)


def _lock_file(folder: Path, role: str) -> Path:
    """Name a lock outside Windows. It stays out of the project, so copying or deleting an edit never meets it."""
    return settings_file().parent / "players" / f"{_identity(folder)}.{role}.lock"


@contextmanager
def _locked(path: Path, shared: bool = False, wait: float = 0.0) -> Iterator[bool]:
    """Hold a lock that the system drops when its process ends; yields False if others keep it past `wait` seconds."""
    import fcntl

    posix: Any = fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    limit = time.monotonic() + wait
    with path.open("ab") as handle:
        while True:
            try:
                posix.flock(handle.fileno(), (posix.LOCK_SH if shared else posix.LOCK_EX) | posix.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= limit:
                    yield False
                    return
                time.sleep(0.01)
        yield True  # Closing the file releases the lock.


def _create_mutex(name: str) -> Any:
    create = _function(
        "kernel32", "CreateMutexW", wintypes.HANDLE, ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR
    )
    return create(None, False, name)


@contextmanager
def listener(folder: Path) -> Iterator[None]:
    """Keep an OS-owned registration alive only while the viewer is open."""
    if sys.platform != "win32":
        # The wait outlasts another process asking whether the folder is open.
        with _locked(_lock_file(folder, "open"), shared=True, wait=1):
            yield
        return
    handle = _create_mutex(_name(folder))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        _close(handle)


def _close(handle: Any) -> None:
    _function("kernel32", "CloseHandle", wintypes.BOOL, wintypes.HANDLE)(handle)


@contextmanager
def writer(folder: Path) -> Iterator[bool]:
    """Let one process at a time publish to a folder; yields False when another one holds it for too long."""
    with _exclusive(folder, "writer", 500) as acquired:
        yield acquired


def player_name() -> str:
    """Use one local endpoint per settings profile, independent of the project or executable."""
    return "clipflow-" + _identity(settings_file().resolve())[:24]


@contextmanager
def player() -> Iterator[bool]:
    """Claim the window before construction, releasing it even if the process dies."""
    with _exclusive(settings_file().resolve(), "player", 50) as acquired:
        yield acquired


def player_open() -> bool:
    """Tell an agent whether a player is already running for any project."""
    return _registered(settings_file().resolve(), "player")


@contextmanager
def _exclusive(folder: Path, role: str, timeout_ms: int) -> Iterator[bool]:
    if sys.platform != "win32":
        with _locked(_lock_file(folder, role), wait=timeout_ms / 1000) as acquired:
            yield acquired
        return
    handle = _create_mutex(_name(folder) + "." + role)
    if not handle:
        if role == "writer":
            yield False
            return
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        wait = _function("kernel32", "WaitForSingleObject", wintypes.DWORD, wintypes.HANDLE, wintypes.DWORD)
        acquired = wait(handle, timeout_ms) in (0, 0x80)  # acquired or abandoned
        try:
            yield acquired
        finally:
            if acquired:
                _function("kernel32", "ReleaseMutex", wintypes.BOOL, wintypes.HANDLE)(handle)
    finally:
        _close(handle)


def watched(folder: Path) -> bool:
    """Tell whether an open player shows this folder."""
    return _registered(folder.resolve(), "open")


def _registered(folder: Path, role: str) -> bool:
    if sys.platform != "win32":
        path = _lock_file(folder, role)
        if not path.is_file():
            return False
        with _locked(path) as free:
            return not free
    open_mutex = _function(
        "kernel32", "OpenMutexW", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR
    )
    name = _name(folder) if role == "open" else _name(folder) + "." + role
    handle = open_mutex(0x00100000, False, name)  # SYNCHRONIZE
    if not handle:
        return False
    _close(handle)
    return True
