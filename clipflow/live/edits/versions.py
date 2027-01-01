"""Publish finished videos as immutable versions whose identities survive copying or moving their folder."""

import hashlib
import json
import math
import os
import re
import shutil
import stat
import struct
import tempfile
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from typing import Callable, Optional

from clipflow.core.files import (
    StagingDirectory,
    digest_json,
    file_lock,
    move_settled,
    publish_new,
    write_json_atomic,
)
from clipflow.core.workspace import Workspace
from clipflow.live.edits import segments

VERSIONS = ".versions.json"  # Lasting identities of the published files in a Live folder.
SESSIONS = ".sessions.json"  # Earlier sessions of a Live folder; `.session.json` is the one the agent works in.


def _place(folder: Path) -> str:
    return os.path.normcase(str(folder.resolve()))


@lru_cache(maxsize=64)
def _ledger(path: Path, inode: int, size: int, modified: int) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf8"))
        return {name: row for name, row in data.items()
                if isinstance(row, dict) and isinstance(row.get("id"), str)
                and re.fullmatch("/media/[a-f0-9]{64}", row["id"])
                and isinstance(row.get("key"), str) and re.fullmatch("[a-f0-9]{64}", row["key"])
                and isinstance(row.get("place"), str)
                and all(type(row.get(field)) is int for field in ("size", "modified", "published"))}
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
    if row["place"] != _place(folder):
        return row
    if row["modified"] != info.st_mtime_ns or row.get("inode", info.st_ino) != info.st_ino:
        return None
    return row


def revision_key(path: Path) -> str:
    """Identify a published file or its original without reading video bytes."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return archived(path)["key"]
    row = _kept(_versions(path.parent), path.parent, path.name, info)
    if row:
        return row["key"]
    return digest_json([os.path.normcase(str(path.resolve())), info.st_ino, info.st_size, info.st_mtime_ns])


def identify(folder: Path, files: dict[Path, os.stat_result], *, snapshot: Optional[Path] = None) -> dict[Path, dict]:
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
        if path == snapshot:
            latest = max((v["published"] for v in ledger.values()), default=0)
            row = dict(row, snapshot=True, adaptive=True, published=max(time.time_ns(), latest + 1))
        rows[path] = dict(row, size=info.st_size, modified=info.st_mtime_ns, inode=info.st_ino, place=place)
    found = {path.name: row for path, row in rows.items()}
    if any(ledger.get(name) != row for name, row in found.items()):
        try:
            # Entries of files not seen now stay: a folder may be opened while it is still being copied.
            write_json_atomic(folder / VERSIONS, {**ledger, **found})
        except OSError:
            if snapshot is not None:
                raise  # Publishing requires a durable timestamp even for a shared file.
            # A read-only folder still plays while its files stay in place.
    return rows


def link_snapshot(source: Path, snapshot: Path) -> None:
    """Associate later observations of this exact source with its newest snapshot."""
    write_json_atomic(snapshot.parent / f".origin-{revision_key(source)}.json", revision_key(snapshot))


def target(workspace: Workspace, folder: Path, reference: str) -> Optional[tuple[Path, str]]:
    """Return the immutable preview key only when the exact input was published."""
    path = workspace_video(workspace, reference)
    key = revision_key(path)
    if path.parent != folder:
        alias = folder / f".origin-{key}.json"
        if not alias.is_file() or alias.is_symlink():
            return None
        try:
            key = json.loads(alias.read_text(encoding="utf8"))
        except (ValueError, FileNotFoundError):
            return None
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        return None
    return path, key


@lru_cache(maxsize=256)
def _complete(path: Path, inode: int, size: int, modified: int) -> bool:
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
                extended = f.read(8)
                if len(extended) != 8:
                    return False
                length = int.from_bytes(extended, "big")
            elif length == 0:
                length = size - offset
            if length < f.tell() - offset or offset + length > size:
                return False
            boxes.add(kind)
            f.seek(offset + length)
    return {b"ftyp", b"moov", b"mdat"} <= boxes


def published_at(path: Path) -> float:
    """Return publication time in seconds, independent of shared MP4 timestamps."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return archived(path)["published"] / 1e9
    row = _kept(_versions(path.parent), path.parent, path.name, info)
    return row["published"] / 1e9 if row else info.st_mtime


def _share(staged: Path, final: Path) -> bool:
    """Link identical managed snapshots only. Never link a mutable work file."""
    folder = final.parent
    size = staged.stat().st_size
    ledger = _versions(folder)
    candidates = []
    for name, row in ledger.items():
        if (row.get("snapshot") is not True or row["size"] != size or Path(name).name != name
                or not name.lower().endswith(".mp4") or ":" in name):
            continue
        path = folder / name
        try:
            info = path.lstat()
        except OSError:
            continue
        if stat.S_ISREG(info.st_mode) and _kept(ledger, folder, name, info):
            candidates.append((path, info))
    links = Counter(info.st_ino for _, info in candidates)
    seen = set()
    for path, info in candidates:
        if info.st_ino in seen or info.st_nlink != links[info.st_ino]:
            continue
        seen.add(info.st_ino)
        try:
            with staged.open("rb") as left, path.open("rb") as right:
                while block := left.read(1024 * 1024):
                    if block != right.read(len(block)):
                        break
                else:
                    if right.read(1) or not _kept(ledger, folder, path.name, path.lstat()):
                        continue
                    os.link(path, final)
                    return True
        except FileExistsError:
            raise
        except OSError:
            continue  # Unsupported links, busy file or a concurrent removal.
    return False


def _commit(staged: Path, final: Path, why: Optional[str], source: Optional[Path]) -> Path:
    """Install a private finished render or an independent copy of an external source."""
    from clipflow.live.review import descriptions

    folder = final.parent
    with file_lock(folder / VERSIONS, "publish", wait_seconds=30):
        if not _share(staged, final):
            publish_new(staged, final)
        try:
            if why is not None:
                descriptions.describe(final, why)
            if source is not None:
                link_snapshot(source, final)
            identify(folder, {final: final.stat()}, snapshot=final)
        except (OSError, ValueError):
            try:
                if why is not None:
                    descriptions.discard(final)
            finally:
                final.unlink(missing_ok=True)
            raise
        return final


def render_snapshot(folder: Path, draw: Callable[[Path], dict], why: str) -> dict:
    """Render inside a private directory and publish without a persistent working copy."""
    from clipflow.live.review import descriptions

    why = descriptions.check(why)
    folder.mkdir(parents=True, exist_ok=True)
    with StagingDirectory(folder, ".render-") as scratch:
        staged = Path(scratch) / "preview.mp4"
        report = draw(staged)
        info = staged.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                or not _complete(staged, info.st_ino, info.st_size, info.st_mtime_ns)):
            raise ValueError("Incomplete MP4 container.")
        final = folder / f"preview-{Path(scratch).name.removeprefix('.render-')}.mp4"
        return report | dict(video=_commit(staged, final, why, None))


@contextmanager
def staged_snapshot(source: Path, folder: Path, *, why: Optional[str] = None) -> Iterator[Callable[[], Path]]:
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
        if not _complete(staging, info.st_ino, info.st_size, info.st_mtime_ns):
            raise ValueError("Incomplete MP4 container.")

        def commit():
            if revision_key(source) != before:
                raise ValueError("Source changed before publication.")
            final = folder / f"{source.stem}-{staging.stem}.mp4"
            return _commit(staging, final, why, source)

        yield commit
    finally:
        staging.unlink(missing_ok=True)


def revisions(folder: Path) -> dict[str, Path]:
    """Return immutable media URLs in publication order, skipping incomplete writes."""
    files = {}
    packs = set()
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name.startswith(".cfv-"):
                packs.add(entry.name[5:])
                continue
            if not entry.name.lower().endswith(".mp4") or entry.name.startswith("."):
                continue
            path = folder / entry.name
            try:
                # DirEntry.stat can omit the file identity on Windows.
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode) or not _complete(path, info.st_ino, info.st_size, info.st_mtime_ns):
                    continue
            except OSError:
                continue
            files[path] = info
    rows = identify(folder, files)
    if packs:
        known = _versions(folder)
        absent = packs.difference(row["key"] for row in known.values())
        if absent:
            known = _recover(folder, absent)
        for name, row in known.items():
            if (row["key"] in packs and _eligible_name(name, row) and folder / name not in rows
                    and segments.available(folder, row)):
                rows[folder / name] = row
    return {row["id"]: path for path, row in sorted(rows.items(), key=lambda item: (item[1]["published"], item[0].name))}


def existing_snapshot(workspace: Workspace, folder: Path, video: Path) -> Optional[Path]:
    """Find this exact render in the current session, ignoring archived copies."""
    match = target(workspace, folder, str(video))
    if not match:
        return None
    return next((materialize(file) for file in session_files(folder).values()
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
    with staged_snapshot(source, folder, why=why) as commit:
        return commit()


def file_name(title: str) -> str:
    """Turn a title into an MP4 name that Windows, macOS and Linux all accept."""
    name = " ".join(re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title).split()).strip(". ")
    filename = f"{name or 'video'}.mp4"
    return "_" + filename if PureWindowsPath(filename).is_reserved() else filename


def save_copy(version: Path, target: Path) -> Path:
    """Copy one version to where the user wants it, unchanged. An interrupted copy leaves nothing under `target`.

    Raises:
        ValueError: For a target that is not an MP4, lies in the folder of versions or is in use.
    """
    version, target = materialize(version).resolve(), target.resolve()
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


def history(folder: Path) -> list[dict]:
    """Refuse to silently replace or delete unreadable session history."""
    path = folder / SESSIONS
    try:
        if path.is_symlink():
            raise ValueError
        rows = json.loads(path.read_text(encoding="utf8"))
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) and isinstance(row.get("started"), (float, int)) and math.isfinite(row["started"])
            and isinstance(row.get("revisions"), list) and all(isinstance(key, str) for key in row["revisions"])
            for row in rows
        ):
            raise ValueError
        return rows
    except FileNotFoundError:
        return []
    except (OSError, ValueError, OverflowError) as error:
        raise ValueError(f"Cannot read Live history. Check {path} before changing projects.") from error


def session_files(folder: Path, session: Optional[str] = None) -> dict[str, Path]:
    """Return one session's versions; versions of other sessions in the folder stay hidden, not deleted.

    Args:
        session: An id made by `session_id`. None is the session the agent works in now.
    """
    if session is not None and session != current_session(folder):
        saved = history(folder)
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


def _eligible_name(name: str, row: dict) -> bool:
    return (row.get("adaptive") is True and row.get("snapshot") is True and name.endswith(".mp4")
            and Path(name).name == name and not name.startswith(".") and ":" not in name and "\\" not in name)


def _recover(folder: Path, keys: set[str]) -> dict:
    """Recover missing history rows from self-contained archives, without overriding local edits."""
    recovered = {}
    for key in keys:
        if not re.fullmatch("[a-f0-9]{64}", key):
            continue
        try:
            pack = segments.archive_path(folder, {"key": key})
            if not segments.available(folder, {"key": key}):
                continue
            recipe = json.loads((pack / segments.MANIFEST).read_text(encoding="utf8"))
            name, row = recipe["name"], recipe["row"]
            if (isinstance(name, str) and isinstance(row, dict) and _eligible_name(name, row)
                    and row["key"] == key and re.fullmatch("/media/[a-f0-9]{64}", row["id"])
                    and all(type(row.get(field)) is int for field in ("modified", "published", "size", "inode"))
                    and isinstance(row["place"], str) and not os.path.lexists(folder / name)):
                recovered[name] = row
        except (ValueError, TypeError, OSError, KeyError):
            continue
    if recovered:
        try:
            with file_lock(folder / VERSIONS, "publish"):
                write_json_atomic(folder / VERSIONS, {**recovered, **_versions(folder)})
        except (OSError, RuntimeError):
            pass
    return _versions(folder)


def archived(path: Path) -> dict:
    """Find a registered cold snapshot without decoding or restoring its media."""
    row = _versions(path.parent).get(path.name)
    if row and _eligible_name(path.name, row) and segments.available(path.parent, row):
        return row
    raise FileNotFoundError(f"Missing Live version: {path.name}")


def storage_files(path: Path) -> list[Path]:
    """Return the complete physical inventory for one version, including a warm MP4."""
    row = _versions(path.parent).get(path.name)
    if row and _eligible_name(path.name, row) and segments.available(path.parent, row):
        return [segments.archive_path(path.parent, row), *([path] if path.is_file() else [])]
    return [path]


def workspace_video(workspace: Workspace, reference: str) -> Path:
    """Allow explicit references to archived MP4s under the project Live folder."""
    path = workspace.contained(workspace.root / reference)
    if path.parent.name == "live" and path.suffix.lower() == ".mp4" and not path.exists():
        materialize(path)
    return workspace.video(reference, allow_generated=True)


def materialize(path: Path) -> Path:
    """Restore a cold snapshot on a worker, preserving its immutable identity and publication order."""
    if path.is_file():
        return path
    folder = path.parent
    row = archived(path)
    archive = segments.archive_path(folder, row)
    with file_lock(archive / "play", "restore", wait_seconds=30):
        if path.is_file():
            return path
        with StagingDirectory(folder, ".restore-") as stage:
            staged = Path(stage) / "preview.part"
            recipe = segments.assemble(archive / segments.MANIFEST, staged)
            info = staged.stat()
            if (recipe["name"] != path.name or recipe["row"]["id"] != row["id"]
                    or recipe["row"]["key"] != row["key"] or info.st_size != row["size"]
                    or not _complete(staged, info.st_ino, info.st_size, info.st_mtime_ns)):
                raise ValueError("Cannot verify this archived version")
            with file_lock(folder / VERSIONS, "publish", wait_seconds=10):
                ledger = _versions(folder)
                if ledger.get(path.name) != row or not segments.available(folder, row):
                    raise ValueError("Live history changed during restore")
                updated = dict(row, inode=info.st_ino, modified=info.st_mtime_ns, place=_place(folder))
                write_json_atomic(folder / VERSIONS, {**ledger, path.name: updated})
                publish_new(staged, path)
    return path


def compact(folder: Path, session: Optional[str] = None, *, protected: Optional[set[Path]] = None,
            cancelled: Callable[[], bool] = lambda: False, trim_only: bool = False) -> int:
    """Archive idle managed versions. Never touch imports, earlier builds or the two latest snapshots."""
    if cancelled() or not folder.is_dir() or folder.resolve() != folder.absolute():
        return 0
    removed = 0

    def check() -> None:
        if cancelled():
            raise InterruptedError("Live is busy")

    try:
        with file_lock(folder / VERSIONS, "compact"):
            paths = list(session_files(folder, session).values())
            ledger = _versions(folder)
            blocks: dict[str, Path] = {}
            batch: dict[Path, dict] = {}
            for path in paths[:-2]:
                check()
                row = ledger.get(path.name)
                if not row or not _eligible_name(path.name, row):
                    continue
                packed = segments.available(folder, row)
                if packed and not trim_only:
                    for item in segments.archive_path(folder, row).iterdir():
                        if re.fullmatch("[a-f0-9]{64}", item.name):
                            blocks[item.name] = item
                if (protected and path in protected) or not path.exists():
                    continue
                info = path.lstat()
                if (row["place"] != _place(folder) or not _kept(ledger, folder, path.name, info)
                        or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1):
                    continue
                if packed:
                    removed += int(segments.retire(path, row, check))
                elif not trim_only and info.st_size >= 128 * 1024:
                    batch[path] = row
            pending = list(batch)
            while pending:
                check()
                pair = pending[:2]
                del pending[:2]
                if len(pair) == 1 and not blocks:
                    break
                with StagingDirectory(folder, ".packing-") as temp:
                    stage = Path(temp)
                    if not segments.prepare({p: batch[p] for p in pair}, stage, blocks, check):
                        continue
                    check()
                    for path in pair:
                        row = batch[path]
                        if _versions(folder).get(path.name) != row:
                            break
                        dest = segments.archive_path(folder, row)
                        if os.path.lexists(dest):
                            break
                        segments.archive_path(stage, row).rename(dest)
                        for item in dest.iterdir():
                            if len(item.name) == 64:
                                blocks[item.name] = item
                        removed += int(segments.retire(path, row, check, verified=True))
    except InterruptedError:
        pass
    return removed
