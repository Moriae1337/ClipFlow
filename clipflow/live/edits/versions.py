"""Publish finished videos as immutable versions whose identities survive copying or moving their folder."""

import hashlib
import json
import os
import re
import shutil
import stat
import struct
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

from clipflow.core.files import StagingDirectory, digest_json, move_settled, write_json_atomic
from clipflow.core.workspace import Workspace

VERSIONS = ".versions.json"  # Lasting identities of the published files in a Live folder.
SESSIONS = ".sessions.json"  # Earlier sessions of a Live folder; `.session.json` is the one the agent works in.


def _place(folder: Path) -> str:
    return os.path.normcase(str(folder.resolve()))


@lru_cache(maxsize=64)
def _ledger(path: Path, inode: int, size: int, modified: int) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        return {name: row for name, row in data.items()
                if re.fullmatch("/media/[a-f0-9]{64}", row["id"]) and re.fullmatch("[a-f0-9]{64}", row["key"])
                and isinstance(row["place"], str) and all(isinstance(row[field], int) for field in ("size", "modified", "published"))}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _versions(folder: Path) -> dict:
    path = folder / VERSIONS
    try:
        info = path.lstat()
    except OSError:
        return {}
    if not stat.S_ISREG(info.st_mode):
        return {}
    return _ledger(path, info.st_ino, info.st_size, info.st_mtime_ns)


def _kept(ledger: dict, folder: Path, name: str, info: os.stat_result) -> Optional[dict]:
    """Return a file's recorded identity, or None for a new or replaced file.

    A copied or moved folder gives its files new inodes and often new times, so there the name and size decide.
    """
    row = ledger.get(name)
    if not row or row["size"] != info.st_size:
        return None
    return row if row["modified"] == info.st_mtime_ns or row["place"] != _place(folder) else None


def revision_key(path: Path) -> str:
    """Identify a published file or its original without reading video bytes."""
    info = path.stat()
    row = _kept(_versions(path.parent), path.parent, path.name, info)
    if row:
        return row["key"]
    return digest_json([os.path.normcase(str(path.resolve())), info.st_ino, info.st_size, info.st_mtime_ns])


def identify(folder: Path, files: dict[Path, os.stat_result]) -> dict[Path, dict]:
    """Give published files lasting identities and record new ones in the folder.

    Notes, descriptions and sessions refer to these, so they survive copying or moving the whole folder.

    Returns:
        For each file its `id` (media URL), `key` and `published` time in nanoseconds.
    """
    ledger, place = _versions(folder), _place(folder)
    rows = {}
    for path, info in files.items():
        row = _kept(ledger, folder, path.name, info)
        if row is None:
            identity = f"{path.name}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}"
            row = dict(id="/media/" + hashlib.sha256(os.fsencode(identity)).hexdigest(), key=revision_key(path),
                       published=info.st_mtime_ns)
        rows[path] = dict(row, size=info.st_size, modified=info.st_mtime_ns, place=place)
    found = {path.name: row for path, row in rows.items()}
    if any(ledger.get(name) != row for name, row in found.items()):
        try:
            # Entries of files not seen now stay: a folder may be opened while it is still being copied.
            write_json_atomic(folder / VERSIONS, {**ledger, **found})
        except OSError:
            pass  # A read-only folder still plays; its files keep their identities while they stay in place.
    return rows


def link_snapshot(source: Path, snapshot: Path) -> None:
    """Associate later observations of this exact source with its newest snapshot."""
    write_json_atomic(snapshot.parent / f".origin-{revision_key(source)}.json", revision_key(snapshot))


def target(workspace: Workspace, folder: Path, reference: str) -> Optional[tuple[Path, str]]:
    """Return the immutable preview key only when the exact input was published."""
    path = workspace.video(reference, allow_generated=True)
    key = revision_key(path)
    if path.parent != folder:
        alias = folder / f".origin-{key}.json"
        if not alias.is_file() or alias.is_symlink():
            return None
        key = json.loads(alias.read_text(encoding="utf8"))
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        return None
    return path, key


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
def staged_snapshot(source: Path, folder: Path) -> Iterator[Callable[[], Path]]:
    """Copy before taking the event lock, exposing only a validated, complete MP4."""

    if source.suffix.lower() != ".mp4" or not source.is_file():
        raise ValueError("Choose a finished MP4 file.")
    before = revision_key(source)
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".part") as temp:
        staging = Path(temp.name)
    try:
        shutil.copyfile(source, staging)
        info = staging.stat()
        if revision_key(source) != before or info.st_size != source.stat().st_size:
            raise ValueError("The source changed during publication.")
        if not _complete(staging, info.st_size, info.st_mtime_ns):
            raise ValueError("Incomplete MP4 container.")

        def commit():
            if revision_key(source) != before:
                raise ValueError("Source changed before publication.")
            final = folder / f"{source.stem}-{staging.stem}.mp4"
            staging.rename(final)
            revisions(folder)  # Record the lasting identity before anything refers to it.
            link_snapshot(source, final)
            return final

        yield commit
    finally:
        staging.unlink(missing_ok=True)


def revisions(folder: Path) -> dict[str, Path]:
    """Return immutable media URLs in publication order, skipping incomplete writes."""
    files = {}
    with os.scandir(folder) as entries:
        for entry in entries:
            if not entry.name.lower().endswith(".mp4") or entry.name.startswith("."):
                continue
            path = folder / entry.name
            try:
                # DirEntry.stat can omit the file identity on Windows.
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or not _complete(path, info.st_size, info.st_mtime_ns):
                    continue
            except OSError:
                continue
            files[path] = info
    rows = identify(folder, files)
    return {row["id"]: path for path, row in sorted(rows.items(), key=lambda item: (item[1]["published"], item[0].name))}


def existing_snapshot(workspace: Workspace, folder: Path, video: Path) -> Optional[Path]:
    """Find this exact render in the current session, ignoring archived copies."""
    match = target(workspace, folder, str(video))
    if not match:
        return None
    return next((file for file in session_files(folder).values()
                 if revision_key(file) == match[1]), None)


def publish(source: Path, folder: Path, *, why: str) -> Path:
    """Snapshot one finished render under a unique name in the watched directory.

    Args:
        why: What changed, where (seconds) and why; the player's replay shows it for this version.

    Raises:
        ValueError: Before copying anything, when `why` is missing or too short.
    """
    from clipflow.live.review import descriptions as live_descriptions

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


def session_id(started: Optional[float]) -> str:
    """Text ids survive the player's JSON round trip, unlike long floats."""
    return repr(float(started or 0))


def session_start(folder: Path) -> float:
    """Read the start time in seconds, using zero until a named session starts."""
    try:
        return float(json.loads((folder / ".session.json").read_text(encoding="utf8")).get("started") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0


def current_session(folder: Path) -> str:
    """The id of the session the agent works in now."""
    return session_id(session_start(folder))


def session_files(folder: Path, session: Optional[str] = None) -> dict[str, Path]:
    """Return one session's versions; versions of other sessions in the folder stay hidden, not deleted.

    Args:
        session: An id made by `session_id`. None is the session the agent works in now.
    """
    if session is not None and session != current_session(folder):
        saved = json.loads((folder / SESSIONS).read_text(encoding="utf8")) if (folder / SESSIONS).is_file() else []
        own = next((s["revisions"] for s in saved if session_id(s.get("started")) == session), ())
        return {key: path for key, path in revisions(folder).items() if key in own}
    return active_files(folder)


def active_files(folder: Path, available: Optional[dict[str, Path]] = None) -> dict[str, Path]:
    """Filter a folder's publication list to the active session, reusing a scan when supplied."""
    current = folder / ".session.json"
    previous: set[str] = set()
    if current.is_file() and not current.is_symlink():
        previous.update(json.loads(current.read_text(encoding="utf8"))["previous"])
    files = revisions(folder) if available is None else available
    return {key: path for key, path in files.items() if key not in previous}
