"""FFmpeg command execution for dialogue audio excerpts."""

import subprocess
from typing import List

from clipflow.infrastructure.cuda import is_cuda_runtime_failure as is_cuda_runtime_failure


def _run(command: List[str]) -> None:
    """Run an audio command, retaining the tail of stderr on failure.

    :raises RuntimeError: If the command exits with a nonzero status.
    """
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        detail = result.stderr[-4000:]
        raise RuntimeError(f"Audio processing command failed: {' '.join(command[:4])}\n{detail}")
