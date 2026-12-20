"""Publish complete snapshots and enumerate immutable local preview revisions."""

import hashlib
import json
import os
import shutil
import struct
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from clipflow.application import live_activity


@lru_cache(maxsize=256)
def _complete(path: Path, size: int, modified: int) -> bool:
    """Check top-level MP4 box boundaries without reading the video payload."""
    boxes = set()
    with path.open("rb") as f:
        while f.tell() < size:
            offset = f.tell()
            header = f.read(8)
            if len(header) != 8:
                return False
            length, kind = struct.unpack(">I4s", header)
            if length == 1:
                length = int.from_bytes(f.read(8), "big")
            if length == 0:
                length = size - offset
            if length < f.tell() - offset or offset + length > size:
                return False
            boxes.add(kind)
            f.seek(offset + length)
    return {b"ftyp", b"moov", b"mdat"} <= boxes


@contextmanager
def staged_snapshot(source: Path, folder: Path):
    """Copy before taking the event lock, exposing only a validated, complete MP4."""

    if source.suffix.lower() != ".mp4" or not source.is_file():
        raise ValueError("Choose a finished MP4 file.")
    before = live_activity.revision_key(source)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".part") as temp:
        staging = Path(temp.name)
    try:
        shutil.copyfile(source, staging)
        info = staging.stat()
        if live_activity.revision_key(source) != before or info.st_size != source.stat().st_size:
            raise ValueError("The source changed during publication.")
        if not _complete(staging, info.st_size, info.st_mtime_ns):
            raise ValueError("Incomplete MP4 container.")

        def commit():
            if live_activity.revision_key(source) != before:
                raise ValueError("Source changed before publication.")
            final = folder / f"{source.stem}-{staging.stem}.mp4"
            staging.rename(final)
            live_activity.link_snapshot(source, final)
            from clipflow.application.live_changes import save_plan

            try:
                save_plan(source, final)
            except OSError:
                pass  # The change list is optional; the published video stays valid.
            if source.name == "preview.mp4" and source.with_name("project.json").is_file():
                from clipflow.application.live_feedback import save_navigation

                try:
                    save_navigation(source, final)
                except OSError:
                    pass  # Optional navigation must not invalidate a published video.
            return final

        yield commit
    finally:
        staging.unlink(missing_ok=True)


def revisions(folder: Path) -> dict[str, Path]:
    """Return immutable media URLs in publication order, skipping incomplete writes."""
    files = []
    for path in folder.iterdir():
        if path.suffix.lower() != ".mp4" or path.name.startswith("."):
            continue
        try:
            if path.is_symlink() or not path.is_file():
                continue
            info = path.stat()
            if not _complete(path, info.st_size, info.st_mtime_ns):
                continue
        except OSError:
            continue
        identity = f"{path.name}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
        url = "/media/" + hashlib.sha256(os.fsencode(identity)).hexdigest()
        files.append((info.st_mtime_ns, path.name, url, path))
    return {url: path for _, _, url, path in sorted(files)}


def publish(source: Path, folder: Path) -> Path:
    """Snapshot one finished render under a unique name in the watched directory."""
    with staged_snapshot(source, folder) as commit:
        return commit()


def session_files(folder: Path) -> dict[str, Path]:
    """Hide earlier projects from a new session without deleting any media."""
    session = folder / ".session.json"
    previous = set()
    if session.is_file() and not session.is_symlink():
        previous.update(json.loads(session.read_text(encoding="utf8"))["previous"])
    return {key: path for key, path in revisions(folder).items() if key not in previous}
