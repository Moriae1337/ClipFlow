"""FFmpeg command execution for dialogue audio excerpts."""

import re
import subprocess
from typing import List


def _run(command: List[str]) -> None:
    """Run an audio command, retaining the tail of stderr on failure.

    :raises RuntimeError: If the command exits with a nonzero status.
    """
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr[-4000:]
        raise RuntimeError(f"Audio processing command failed: {' '.join(command[:4])}\n{detail}")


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
