"""Local run diagnostics shared by CLI and editor integrations."""

import json
import logging
import os
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Iterator, Optional

_profile_lock = Lock()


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


class ProgressReporter:
    """Publish progress without letting diagnostic I/O interrupt generation."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path.resolve() if path else None
        self._write_failed = False

    def __call__(self, percent: int, message: str, state: str = "running") -> None:
        """Log and atomically publish progress; disable file writes after I/O failure.

        :param percent: Frontend completion percentage, normally 0–100.
        """
        logging.info("[%d%%] %s", percent, message)
        if self.path is None or self._write_failed:
            return
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            descriptor, temporary = tempfile.mkstemp(prefix="progress-", suffix=".tmp", dir=self.path.parent)
            with os.fdopen(descriptor, "w", encoding="utf-8") as output:
                json.dump({"state": state, "percent": percent, "message": message}, output)
            os.replace(temporary, self.path)
        except OSError:
            self._write_failed = True
            logging.exception("Could not publish progress to %s; continuing generation", self.path)
        finally:
            if temporary and os.path.exists(temporary):
                try:
                    os.unlink(temporary)
                except OSError:
                    logging.debug("Could not remove temporary progress file %s", temporary)


@contextmanager
def run_logging(path: Path, run_id: str, level: str = "INFO") -> Iterator[None]:
    """Temporarily set console verbosity and attach a per-run debug file.

    Log-file I/O failures are logged; previous handler levels are restored on exit.
    """
    root = logging.getLogger()
    project = logging.getLogger("clipflow")
    previous_level = project.level
    console_levels = [
        (handler, handler.level) for handler in root.handlers if isinstance(handler, logging.StreamHandler)
    ]
    handler = None
    try:
        for console, _ in console_levels:
            console.setLevel(level)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            handler = logging.FileHandler(path, mode="w", encoding="utf-8")
            handler.setLevel(logging.DEBUG)
            handler.setFormatter(
                logging.Formatter(f"%(asctime)s | %(levelname)s | run={run_id} | %(name)s | %(message)s")
            )
            root.addHandler(handler)
        except OSError:
            logging.exception("Could not open run log %s; continuing with console logging", path)
        project.setLevel(logging.DEBUG)
        logging.info("Run %s | detailed log: %s", run_id, path if handler else "unavailable")
        try:
            yield
        except BaseException as error:
            # The job status shows the error only to the agent; keep it in the run log too.
            logging.error("Run %s stopped: %s: %s", run_id, type(error).__name__, error, exc_info=True)
            raise
    finally:
        if handler is not None:
            root.removeHandler(handler)
            handler.close()
        project.setLevel(previous_level)
        for console, previous in console_levels:
            console.setLevel(previous)
