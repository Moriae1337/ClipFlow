"""Time operations and start child programs without inheriting the caller's console or MCP protocol input.

Every ClipFlow subprocess goes through this module. Without an explicit `stdin` or `input` a child
reads the null device, and each finished `run` or `check_output` is timed with `record_operation`
as `process.<program>` when `CLIPFLOW_PROFILE` is set.
"""

import json
import os
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Iterator

# Keeps a child's console window off the screen on Windows; other systems open none.
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_profile_lock = Lock()


def isolated_python(script: str, *args: str) -> list[str]:
    """Build an isolated command using this copy of ClipFlow and the supplied script."""
    root = Path(__file__).resolve().parents[2]
    # Isolated mode ignores PYTHONPATH and the workspace. Prefer this checkout over site-packages.
    bootstrap = "import sys; sys.path.insert(0, sys.argv.pop(1)); "
    return [sys.executable, "-I", "-c", bootstrap + script, str(root), *args]


@contextmanager
def timed_operation(name: str, **metrics) -> Iterator[dict]:
    """Record the wall time of a `with` block as `name`; add metrics to the yielded dict.

    Like `record_operation` it writes only when `CLIPFLOW_PROFILE` is set, and it records even when
    the block raises.
    """
    clock = time.monotonic()
    try:
        yield metrics
    finally:
        record_operation(name, time.monotonic() - clock, **metrics)


def record_operation(name, seconds, **metrics):
    """Append opt-in local timing data without collecting prompts, paths or media."""
    path = os.environ.get("CLIPFLOW_PROFILE")
    if not path:
        return
    try:
        line = json.dumps(dict(operation=name, end=time.time(), seconds=round(seconds, 6),
                               pid=os.getpid(), **metrics), allow_nan=False)
        with _profile_lock, open(path, "a", encoding="utf-8") as stream:
            stream.write(line + "\n")
    except (OSError, ValueError, TypeError):
        # Diagnostics must not obscure the operation's result or exception.
        return


def _isolated(command, options: dict) -> dict:
    """Isolate stdin and keep system media tools independent of the frozen player."""
    if program_name(command) in {"ffprobe", "ffmpeg"}:
        if HIDDEN:
            options.setdefault("creationflags", HIDDEN)
        if sys.platform == "linux" and getattr(sys, "frozen", False):
            # The distro's FFmpeg must not load Qt's bundled libav libraries.
            source = options.get("env")
            env = dict(os.environ if source is None else source)
            if "LD_LIBRARY_PATH_ORIG" in env:
                env["LD_LIBRARY_PATH"] = env["LD_LIBRARY_PATH_ORIG"]
            else:
                env.pop("LD_LIBRARY_PATH", None)
            options["env"] = env
    if "stdin" not in options and "input" not in options:
        options["stdin"] = subprocess.DEVNULL
    return options


def program_name(command: Any) -> str:
    """Return the lowercase program stem of a command, such as `ffmpeg`, for timing labels."""
    first = command if isinstance(command, (str, bytes, os.PathLike)) else (command[0] if command else "")
    text = os.fsdecode(first).strip()
    if isinstance(command, str):
        text = text.split(maxsplit=1)[0] if text else ""
    return os.path.splitext(os.path.basename(text.strip('"')))[0].lower() or "unknown"


def _timed(launch, command, options: dict):
    """Run `launch` and record its wall time even when it raises."""
    clock = time.monotonic()
    returncode = None
    try:
        result = launch(command, **_isolated(command, options))
        returncode = getattr(result, "returncode", 0)
        return result
    except subprocess.CalledProcessError as error:
        returncode = error.returncode
        raise
    finally:
        record_operation(f"process.{program_name(command)}", time.monotonic() - clock, returncode=returncode)


def run(command, **options) -> subprocess.CompletedProcess:
    """Call `subprocess.run` with an isolated stdin; see the module docstring."""
    return _timed(subprocess.run, command, options)


def check_output(command, **options):
    """Call `subprocess.check_output` with an isolated stdin; see the module docstring."""
    return _timed(subprocess.check_output, command, options)


def popen(command, **options) -> subprocess.Popen:
    """Start `subprocess.Popen` with an isolated stdin; the caller owns the process lifetime."""
    return subprocess.Popen(command, **_isolated(command, options))


def run_checked(command: list[str]) -> None:
    """Run a media command, keeping the end of its messages when it fails.

    Raises:
        RuntimeError: If the command exits with a nonzero status.
    """
    result = run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"Audio processing command failed: {' '.join(command[:4])}\n{result.stderr[-4000:]}")
