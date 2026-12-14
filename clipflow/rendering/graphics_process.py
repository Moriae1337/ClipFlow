"""Stop local graphics processes on timeout or cancellation."""

import os
import signal
import subprocess
from pathlib import Path


def stop_render(proc: subprocess.Popen) -> None:
    """Attempt to stop the spawned render tree and reap its parent."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            taskkill = Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"
            subprocess.run(
                [str(taskkill), "/PID", str(proc.pid), "/T", "/F"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, subprocess.TimeoutExpired):
        pass
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()
