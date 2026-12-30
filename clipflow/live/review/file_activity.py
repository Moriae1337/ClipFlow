"""Keep a bounded log of project file events while Live is watching."""

import logging
import os
import sqlite3
import sys
import threading
import time
from collections import defaultdict
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Optional

from clipflow.live.edits.versions import session_start

# Changing the agent journal's mtime would falsely mark the agent as active.
DB = ".file-activity.sqlite3"
KEPT = 1000
QUIET = 0.75
_TYPES = {
    suffix: label
    for label, extensions in {
        "SCRIPT": "py pyw js jsx mjs ts tsx html css glsl frag vert",
        "VIDEO": "mp4 mov mkv webm avi m4v mxf mpg mpeg",
        "AUDIO": "wav mp3 aac m4a ogg flac opus aiff aif",
        "IMAGE": "png jpg jpeg webp gif avif tif tiff bmp svg exr psd",
        "TEXT": "srt vtt ass ssa txt md",
        "DATA": "json yaml yml csv xml edl fcpxml otio",
    }.items()
    for suffix in extensions.split()
}
_SKIP = {"__pycache__", "node_modules", "venv", "tmp", "temp", "cache", "caches", "build", "dist"}
_LOG = logging.getLogger(__name__)


def entries(folder: Path, session: Optional[str]) -> list[dict]:
    """Read file events for a single session without creating a database."""
    path = folder / DB
    if not path.is_file() or path.is_symlink():
        return []
    started = session_start(folder) if session is None else float(session)
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=0.2)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row, kind="file") for row in db.execute(
                "SELECT at, source, phase, text FROM events WHERE session=? ORDER BY at", (started,))]
    except sqlite3.Error:
        return []


def forget(folder: Path, session: float) -> None:
    """Remove file activity with its session."""
    path = folder / DB
    if path.is_file() and not path.is_symlink():
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("DELETE FROM events WHERE session=?", (session or 0,))


def _save(folder: Path, rows: list[tuple]) -> None:
    path = folder / DB
    if not rows or path.is_symlink():
        return
    folder.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=0.2)) as db, db:
        # Reusing the sidecar avoids waking the directory watcher for new versions on every batch.
        db.execute("PRAGMA journal_mode=PERSIST")
        db.execute("CREATE TABLE IF NOT EXISTS events (session REAL, at REAL, source TEXT, phase TEXT, text TEXT)")
        db.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?)", rows)
        db.execute("DELETE FROM events WHERE rowid <= (SELECT max(rowid) FROM events) - ?", (KEPT,))


def _relative(root: Path, path: Path) -> Optional[Path]:
    if path.suffix[1:].lower() not in _TYPES or not path.is_relative_to(root):
        return None
    relative = path.relative_to(root)
    parts = tuple(part.lower() for part in relative.parts)
    if any(part.startswith((".", "~")) or part in _SKIP for part in parts):
        return None
    if any(pair in {("output", "live"), ("output", "mcp")} for pair in zip(parts, parts[1:])):
        return None
    if parts[0] in {"clipflow", "tests"} and (root / "clipflow/cli.py").is_file():
        return None
    return relative


def _rows(folder: Path, batch: dict) -> list[tuple]:
    """Group large bursts such as image sequences and exclude nested Live projects."""
    root = folder.parent.parent
    nested = {}
    groups = defaultdict(list)
    for (started, path), (at, phase, _) in batch.items():
        for parent in path.parents[:-1]:
            if parent not in nested:
                nested[parent] = (root / parent / "output/live").is_dir()
            if nested[parent]:
                break
        else:
            groups[started, _TYPES[path.suffix[1:].lower()], phase].append((at, path))
    rows = []
    for (started, source, phase), changes in groups.items():
        if len(changes) > 8:
            directory = os.path.commonpath([str(path.parent) for _, path in changes])
            prefix = f"{Path(directory).as_posix()}/  ·  " if directory else ""
            rows.append((started, max(at for at, _ in changes), source, phase, f"{prefix}{len(changes)} files"))
        else:
            rows.extend((started, at, source, phase, path.as_posix()) for at, path in changes)
    return sorted(rows)


class _Batch:
    """Drain quiet paths on a worker that sleeps when the project is idle."""

    def __init__(self, folder: Path):
        self.folder = folder
        self.session_file = folder / ".session.json"
        self.session: float | None = None
        self.pending: dict[tuple[float, Path], tuple[float, str, float]] = {}
        self.last_change = 0.0
        self.condition = threading.Condition()
        self.closed = False

    def add(self, name: str, phase: str):
        absolute = Path(name)
        if absolute == self.session_file:
            self.session = None
            return
        path = _relative(self.folder.parent.parent, absolute)
        if path is None:
            return
        if self.session is None:
            self.session = session_start(self.folder)
        key = self.session, path
        with self.condition:
            if key in self.pending:
                _, previous, _ = self.pending[key]
                if previous == "created" and phase == "deleted":
                    del self.pending[key]
                    return
                if previous == "deleted" and phase == "created":
                    phase = "modified"
                elif phase == "modified":
                    phase = previous
            elif len(self.pending) >= KEPT:
                return
            if not self.pending:
                self.condition.notify()
            self.last_change = time.monotonic()
            self.pending[key] = time.time(), phase, self.last_change

    def drain(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.pending or self.closed)
                # Allow short sequences to settle together without waiting forever for a long render.
                deadline = time.monotonic() + 2 * QUIET
                while not self.closed:
                    delay = min(deadline, self.last_change + QUIET) - time.monotonic()
                    if delay <= 0:
                        break
                    self.condition.wait(delay)
                closed = self.closed
                cutoff = time.monotonic() - QUIET
                ready = {key: row for key, row in self.pending.items() if closed or row[2] <= cutoff}
                for key in ready:
                    del self.pending[key]
            if ready:
                try:
                    _save(self.folder, _rows(self.folder, ready))
                except (OSError, sqlite3.Error, UnicodeError):
                    _LOG.warning("Could not store Live file activity", exc_info=True)
            if closed:
                return


@contextmanager
def watch(folder: Path):
    """Follow a standard Live project using native notifications only."""
    from watchdog.events import (
        FileCreatedEvent,
        FileDeletedEvent,
        FileModifiedEvent,
        FileMovedEvent,
        FileSystemEventHandler,
    )
    from watchdog.observers import Observer
    from watchdog.observers.api import BaseObserver
    from watchdog.observers.polling import PollingObserver

    folder = folder.resolve()
    root = folder.parent.parent
    if folder != root / "output/live" or root == root.parent or root == Path.home() or Observer is PollingObserver:
        yield
        return
    batch = _Batch(folder)
    started = time.time()

    class Handler(FileSystemEventHandler):
        def on_any_event(self, event):
            if event.event_type == "moved":
                batch.add(os.fsdecode(event.src_path), "deleted")
                batch.add(os.fsdecode(event.dest_path), "created")
                return
            name = os.fsdecode(event.src_path)
            phase = event.event_type
            # FSEvents can replay creation and writes from before the watch.
            # Check only reported files instead of snapshotting the whole project.
            if sys.platform == "darwin" and phase in {"created", "modified"}:
                try:
                    info = os.stat(name, follow_symlinks=False)
                except OSError:
                    pass
                else:
                    if max(info.st_ctime, info.st_mtime) < started:
                        return
                    if getattr(info, "st_birthtime", started) < started:
                        phase = "modified"
            batch.add(name, phase)

    observer: BaseObserver
    if os.name == "nt":
        from watchdog.observers.read_directory_changes import WindowsApiObserver
        from watchdog.observers.winapi import (
            FILE_NOTIFY_CHANGE_FILE_NAME,
            FILE_NOTIFY_CHANGE_LAST_WRITE,
            FILE_NOTIFY_CHANGE_SIZE,
        )

        # Opening a video and reading its frames must not count as editing it.
        observer = WindowsApiObserver(
            notify_filter=FILE_NOTIFY_CHANGE_FILE_NAME | FILE_NOTIFY_CHANGE_LAST_WRITE | FILE_NOTIFY_CHANGE_SIZE)
    else:
        observer = Observer()
    try:
        observer.schedule(Handler(), root, recursive=True,
                          event_filter=[FileCreatedEvent, FileDeletedEvent, FileModifiedEvent, FileMovedEvent])
        observer.start()
    except (OSError, RuntimeError):
        observer.stop()
        _LOG.warning("Project file notifications unavailable", exc_info=True)
        yield
        return
    worker = threading.Thread(target=batch.drain, name="Live file activity", daemon=True)
    worker.start()
    try:
        yield
    finally:
        observer.stop()
        observer.join()
        with batch.condition:
            batch.closed = True
            batch.condition.notify()
        worker.join()
