"""Ask what this computer has: a usable CUDA card and free memory."""

import os
import re
import sys
from threading import RLock
from typing import Optional

# Transformers replaces a method of every torch module while it loads a model. A model that another thread builds
# at that moment gets empty weights and fails with "Cannot copy out of meta tensor", so models are built in turn.
MODEL_BUILD = RLock()


def is_cuda_runtime_failure(error: BaseException) -> bool:
    """Return whether a known CUDA runtime failure permits one CPU retry."""
    if not isinstance(error, (RuntimeError, OSError)) or isinstance(error, PermissionError):
        return False
    message = str(error).lower()
    if any(
        marker in message
        for marker in (
            "cuda out of memory",
            "cuda error: out of memory",
            "cuda failed with error out of memory",
            "no kernel image is available for execution on the device",
            "cuda error: invalid device function",
            "cuda driver version is insufficient for cuda runtime version",
            "cuda driver initialization failed",
        )
    ):
        return True
    return bool(re.search(r"(?:cublas(?:lt)?64_\d+|cudnn[\w]*64_\d+)\.dll", message)) and any(
        marker in message
        for marker in (
            "not found",
            "cannot be loaded",
            "could not load",
            "could not locate",
            "failed to load",
        )
    )


def available_memory() -> Optional[int]:
    """Return the bytes programs can use now, or `None` when the system does not say."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (name, ctypes.c_ulonglong) for name in (
                        "total", "available", "total_page", "available_page",
                        "total_virtual", "available_virtual", "available_extended")]

            status = Status(length=ctypes.sizeof(Status))
            return status.available if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)) else None
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None
