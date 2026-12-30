"""Watch audio folders and check that changed files are ready for decoding."""

import ctypes
import os
from contextlib import contextmanager
from pathlib import Path

from clipflow.core.files import direct
from clipflow.core.workspace import AUDIO_SUFFIXES


@contextmanager
def notifications(folders):
    """Return a nonblocking change probe, falling back to periodic scans on errors."""
    handles = []
    if os.name == "nt":
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        first = kernel.FindFirstChangeNotificationW
        first.argtypes = (wintypes.LPCWSTR, wintypes.BOOL, wintypes.DWORD)
        first.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.FindNextChangeNotification.argtypes = (wintypes.HANDLE,)
        kernel.FindCloseChangeNotification.argtypes = (wintypes.HANDLE,)
        for folder in folders:
            # File and directory names, file size and last write time.
            handle = first(str(folder), True, 0x1B)
            if handle and handle != ctypes.c_void_p(-1).value:
                handles.append(handle)

    def changed():
        dirty = False
        for handle in handles.copy():
            status = kernel.WaitForSingleObject(handle, 0)
            if status == 258:
                continue
            dirty = True
            if status != 0 or not kernel.FindNextChangeNotification(handle):
                kernel.FindCloseChangeNotification(handle)
                handles.remove(handle)
        return dirty

    try:
        yield changed
    finally:
        for handle in handles:
            kernel.FindCloseChangeNotification(handle)


def _raise(error):
    raise error


def inventory(folders):
    """Read names, sizes and timestamps only, ignoring redirected subtrees."""
    snapshot = {}
    for folder in folders:
        for base, dirs, files in os.walk(direct(folder), onerror=_raise):
            parent = Path(base)
            dirs[:] = [d for d in dirs if (parent / d).resolve() == parent / d]
            for name in files:
                if os.path.splitext(name)[1].lower() not in AUDIO_SUFFIXES:
                    continue
                path = parent / name
                if not path.is_symlink():
                    st = path.stat()
                    snapshot[str(path)] = (st.st_size, st.st_mtime_ns)
    return snapshot


def writable_by_others(path):
    """Detect open Windows writers before handing a changed file to the decoder."""
    if os.name != "nt":
        return False
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create.restype = wintypes.HANDLE
    # Metadata-only opens bypass Windows share checks even with a writer present.
    handle = create(path, 0x80000000, 1, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        return ctypes.get_last_error() in (2, 3, 32, 33)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel.CloseHandle(handle)
    return False


def has_open_writers(current, previous):
    """Probe only files added or modified since the previous indexing pass."""
    return any(
        writable_by_others(path)
        for path, stamp in current.items()
        if previous is None or previous.get(path) != stamp
    )
