"""Local Windows signals for ClipFlow Live. No socket, polling or resident service."""

import ctypes
import hashlib
import os
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path


def _function(library, name, result, *arguments):
    function = getattr(ctypes.WinDLL(library, use_last_error=True), name)
    function.restype = result
    function.argtypes = arguments
    return function


def _name(folder: Path) -> str:
    identity = hashlib.sha256(os.fsencode(os.path.normcase(str(folder)))).hexdigest()
    return "Local\\ClipFlow.Live." + identity


@contextmanager
def listener(folder: Path):
    """Keep an OS-owned registration alive only while the viewer is open."""
    create = _function(
        "kernel32", "CreateMutexW", wintypes.HANDLE, ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR
    )
    handle = create(None, False, _name(folder))
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        _close(handle)


def _close(handle):
    _function("kernel32", "CloseHandle", wintypes.BOOL, wintypes.HANDLE)(handle)


@contextmanager
def writer(folder: Path):
    """Serialize short activity updates across MCP processes for an open viewer."""
    if os.name != "nt":
        yield False
        return
    open_mutex = _function(
        "kernel32", "OpenMutexW", wintypes.HANDLE, wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR
    )
    handle = open_mutex(0x00100001, False, _name(folder))  # SYNCHRONIZE | MUTEX_MODIFY_STATE
    if not handle:
        yield False
        return
    try:
        wait = _function("kernel32", "WaitForSingleObject", wintypes.DWORD, wintypes.HANDLE, wintypes.DWORD)
        acquired = wait(handle, 500) in (0, 0x80)  # acquired or abandoned
        try:
            yield acquired
        finally:
            if acquired:
                _function("kernel32", "ReleaseMutex", wintypes.BOOL, wintypes.HANDLE)(handle)
    finally:
        _close(handle)


@contextmanager
def wake_event():
    """Yield an auto-reset event handle and a function that signals it from any thread."""
    create = _function(
        "kernel32", "CreateEventW", wintypes.HANDLE, ctypes.c_void_p, wintypes.BOOL, wintypes.BOOL, wintypes.LPCWSTR
    )
    handle = create(None, False, False, None)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    signal = _function("kernel32", "SetEvent", wintypes.BOOL, wintypes.HANDLE)
    try:
        yield handle, lambda: signal(handle)
    finally:
        _close(handle)


@contextmanager
def changes(folder: Path, wake=None):
    """Wake on a directory change, an optional event or child exit, including changes during startup."""
    create = _function(
        "kernel32",
        "FindFirstChangeNotificationW",
        wintypes.HANDLE,
        wintypes.LPCWSTR,
        wintypes.BOOL,
        wintypes.DWORD,
    )
    rearm = _function("kernel32", "FindNextChangeNotification", wintypes.BOOL, wintypes.HANDLE)
    close = _function("kernel32", "FindCloseChangeNotification", wintypes.BOOL, wintypes.HANDLE)
    wait = _function(
        "kernel32",
        "WaitForMultipleObjects",
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.BOOL,
        wintypes.DWORD,
    )
    signal = create(str(folder), False, 0x19)  # file name, size, last write
    if signal == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())

    def changed(process):
        items = [int(process._handle), signal] + ([wake] if wake else [])
        handles = (wintypes.HANDLE * len(items))(*items)
        result = wait(len(items), handles, False, 0xFFFFFFFF)
        if result == 0:
            return False
        if result == 2 and wake:
            return True  # Auto-reset: the caller rereads its target.
        if result != 1 or not rearm(signal):
            raise ctypes.WinError(ctypes.get_last_error())
        return True

    try:
        yield changed
    finally:
        close(signal)


def notify(hwnd: int, pid: int):
    """Wake only the WPF window that belongs to this child."""
    owner = wintypes.DWORD()
    identify = _function(
        "user32", "GetWindowThreadProcessId", wintypes.DWORD, wintypes.HWND, ctypes.POINTER(wintypes.DWORD)
    )
    identify(hwnd, ctypes.byref(owner))
    if owner.value == pid:
        post = _function(
            "user32",
            "PostMessageW",
            wintypes.BOOL,
            wintypes.HWND,
            wintypes.UINT,
            wintypes.WPARAM,
            wintypes.LPARAM,
        )
        if not post(hwnd, 0x8043, 0, 0):
            raise ctypes.WinError(ctypes.get_last_error())
