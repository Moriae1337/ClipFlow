"""Own disposable render and experiment files for the lifetime of a job."""

import logging
import re
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from clipflow.core.files import direct
from clipflow.source.catalog.catalog_cache import catalog_lock

logger = logging.getLogger(__name__)
_DAY = 24 * 3600
_OWNER = "owner.scratch.lock"


def _discard(job: Path) -> None:
    """Remove only the private payload while holding the same lock as its writer."""
    lock = direct(job / _OWNER)
    if not lock.is_file() or lock.stat().st_nlink != 1:
        return
    if lock.stat().st_size != len(job.name) or lock.read_bytes() != job.name.encode("ascii"):
        return
    with catalog_lock(job / "owner", "scratch"):
        files = direct(job / "files")
        if files.is_dir():
            shutil.rmtree(files)
    lock.unlink(missing_ok=True)
    job.rmdir()


def _reap(parent: Path) -> None:
    """Retry interrupted jobs after a day, skipping running jobs even if older."""
    cutoff = time.time() - _DAY
    for job in parent.iterdir():
        if not re.fullmatch(r"run-[0-9a-f]{32}", job.name):
            continue
        try:
            if direct(job).is_dir() and job.stat().st_mtime < cutoff:
                _discard(job)
        except (OSError, RuntimeError, ValueError):
            continue


@contextmanager
def temporary_work(workspace: str | Path = ".") -> Iterator[Path]:
    """Yield a disposable folder under `output` for one render or experiment.

    Keep sources, scripts, final outputs and dependencies for revisions outside it.
    Cleanup runs on success and failure. Wait for all child processes before exiting.
    """
    root = Path(workspace).resolve(strict=True)
    parent = direct(root / "output" / ".clipflow-tmp")
    parent.mkdir(parents=True, exist_ok=True)
    _reap(parent)
    job = parent / ("run-" + uuid4().hex)
    job.mkdir()
    with (job / _OWNER).open("xb") as marker:
        marker.write(job.name.encode("ascii"))
    try:
        with catalog_lock(job / "owner", "scratch"):
            files = job / "files"
            files.mkdir()
            yield files
    finally:
        try:
            _discard(job)
        except (OSError, RuntimeError, ValueError) as error:
            logger.warning("Could not clear temporary job %s: %s", job.name, error)
