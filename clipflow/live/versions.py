"""Publish complete snapshots and enumerate immutable local preview revisions."""

import json
import os
import re
import shutil
import struct
import tempfile
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Optional

from clipflow.core.files import StagingDirectory, move_settled
from clipflow.live import activity as live_activity

SESSIONS = ".sessions.json"  # Earlier sessions of a Live folder; `.session.json` is the one the agent works in.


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
            revisions(folder)  # Record the lasting identity before anything refers to it.
            live_activity.link_snapshot(source, final)
            from clipflow.live.version_changes import save_plan

            try:
                save_plan(source, final)
            except OSError:
                pass  # The change list is optional; the published video stays valid.
            from clipflow.live.feedback import save_navigation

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
    files = {}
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
        files[path] = info
    rows = live_activity.identify(folder, files)
    return {row["id"]: path for path, row in sorted(rows.items(), key=lambda item: (item[1]["published"], item[0].name))}


def existing_snapshot(workspace, folder: Path, video: Path) -> Optional[Path]:
    """Find this exact render in the current session, ignoring archived copies."""
    match = live_activity.target(workspace, folder, video)
    if not match:
        return None
    return next((file for file in session_files(folder).values()
                 if live_activity.revision_key(file) == match[1]), None)


def publish(source: Path, folder: Path, *, why: str) -> Path:
    """Snapshot one finished render under a unique name in the watched directory.

    Args:
        why: What changed, where (seconds) and why; the player's replay shows it for this version.

    Raises:
        ValueError: Before copying anything, when `why` is missing or too short.
    """
    from clipflow.live import descriptions as live_descriptions

    why = live_descriptions.check(why)
    with staged_snapshot(source, folder) as commit:
        final = commit()
    live_descriptions.describe(final, why)
    return final


def file_name(title: str) -> str:
    """Turn a title into an MP4 name that Windows, macOS and Linux all accept."""
    name = " ".join(re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title).split()).strip(". ")
    return f"{name or 'video'}.mp4"


def save_copy(version: Path, target: Path) -> Path:
    """Copy one version to where the user wants it, unchanged. An interrupted copy leaves nothing under `target`.

    Raises:
        ValueError: For a target that is not an MP4, lies in the folder of versions or is in use.
    """
    version, target = version.resolve(), target.resolve()
    if target.suffix.lower() != ".mp4":
        raise ValueError("Save the video as an MP4 file.")
    if target.parent == version.parent:
        raise ValueError("Choose another folder. This one holds the player's versions.")
    if target.exists():
        try:
            target.open("ab").close()
        except OSError as error:
            raise ValueError(f"{target.name} cannot be replaced. Close the program that uses it or pick another name.") from error
    with StagingDirectory(target.parent, ".clipflow-save-") as staging:
        copy = Path(staging) / "video.mp4"
        shutil.copyfile(version, copy)
        move_settled(os.replace, copy, target)
    return target


def session_id(started) -> str:
    """Text ids survive the player's JSON round trip, unlike long floats."""
    return repr(float(started or 0))


def current_session(folder: Path) -> str:
    """The id of the session the agent works in now."""
    try:
        return session_id(json.loads((folder / ".session.json").read_text(encoding="utf8")).get("started"))
    except (OSError, ValueError, TypeError, AttributeError):
        return session_id(0)


def session_files(folder: Path, session: Optional[str] = None) -> dict[str, Path]:
    """Return one session's versions; versions of other sessions in the folder stay hidden, not deleted.

    Args:
        session: An id made by `session_id`. None is the session the agent works in now.
    """
    if session is not None and session != current_session(folder):
        saved = json.loads((folder / SESSIONS).read_text(encoding="utf8")) if (folder / SESSIONS).is_file() else []
        own = next((s["revisions"] for s in saved if session_id(s.get("started")) == session), ())
        return {key: path for key, path in revisions(folder).items() if key in own}
    current = folder / ".session.json"
    previous: set[str] = set()
    if current.is_file() and not current.is_symlink():
        previous.update(json.loads(current.read_text(encoding="utf8"))["previous"])
    return {key: path for key, path in revisions(folder).items() if key not in previous}
