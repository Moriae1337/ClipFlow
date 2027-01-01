"""Find the files that belong to one edit, and delete an edit."""

import hashlib
import os
import re
import sqlite3
import stat
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Callable, Optional, Sequence

from clipflow.core.files import direct, write_json_atomic
from clipflow.live.edits.projects import OUTPUT_FOLDERS, sessions, stored
from clipflow.live.edits.versions import (
    SESSIONS,
    VERSIONS,
    file_name,
    history,
    revision_key,
    revisions,
    session_id,
    storage_files,
)
from clipflow.live.review import feedback as live_feedback
from clipflow.live.review import journal

# A run of ClipFlow has a folder of its own; shared caches have plain names and never match.
_RUN = re.compile(r"(?<![A-Za-z0-9-])[A-Za-z][A-Za-z0-9-]*[-_][0-9a-f]{12,32}")
_LIMIT = 8_000_000  # Bytes of one text file worth searching for names.


def inventory(paths: Sequence[Path]) -> tuple[int, str]:
    """Count bytes and fingerprint the reviewed tree without following redirected entries."""
    digest = hashlib.sha256()
    total = 0
    remaining: dict[tuple[int, int], int] = {}
    left = sorted(paths)
    while left:
        path = left.pop()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Cannot review redirected project files: {path.name}")
        digest.update(os.fsencode(path) + b"\0")
        digest.update(str((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_nlink)).encode())
        if stat.S_ISDIR(info.st_mode):
            left.extend(sorted(path.iterdir()))
        else:
            # Space stays in use while a different version still owns a link.
            key = (info.st_dev, info.st_ino)
            remaining[key] = remaining.get(key, info.st_nlink) - 1
            if remaining[key] == 0:
                total += info.st_size
    return total, digest.hexdigest()


def _work_references(output: Path, exclude: Optional[Path] = None) -> list[str]:
    """Include scripts and saved plans even for edits that have no published version."""
    work = output / "work"
    if not work.is_dir() or work.resolve() != work:
        return []
    texts = []
    for folder, dirs, files in os.walk(work):
        parent = Path(folder)
        dirs[:] = [d for d in dirs if parent / d != exclude and (parent / d).resolve() == parent / d]
        for name in files:
            path = parent / name
            if path.suffix.lower() in {".py", ".json", ".otio", ".html", ".jsx"} and not path.is_symlink():
                texts.append(_text(path))
    return texts


def _text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf8", errors="ignore") if path.stat().st_size <= _LIMIT else ""
    except OSError:
        return ""


def _texts(paths: list[Path]) -> list[str]:
    """Read many small files at once: one by one, the first read after a restart takes many seconds."""
    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(_text, paths))


def _calls(folder: Path) -> list[tuple[float, float, float, str]]:
    """Return the session, start, end and opened files of every recorded agent call."""
    path = folder / journal.DB
    if not path.is_file():
        return []
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=5)) as db:
            return db.execute("SELECT session, started, started + COALESCE(ms, 0) / 1000.0, COALESCE(files, '') "
                              "FROM calls").fetchall()
    except sqlite3.Error:
        return []


def _runs(root: Path) -> dict[str, Path]:
    folder = root / "output/mcp"
    return {path.name: path for path in folder.iterdir()
            if _RUN.fullmatch(path.name) and path.is_dir() and path.resolve() == path} if folder.is_dir() else {}


def _run_names(texts: Sequence[str]) -> set[str]:
    return {name for text in texts for name in _RUN.findall(text)}


def _made(runs: dict[str, Path], folder: Path, started: float) -> set[str]:
    """Name the runs that appeared during a call of this session and of no other one."""
    calls, found = _calls(folder), set()
    for name, path in runs.items():
        info = path.stat()
        at = min(info.st_ctime, info.st_mtime)
        if {session for session, begin, end, _ in calls if begin - 1 <= at <= end + 1} == {started}:
            found.add(name)
    return found


def _sidecars(folder: Path, but: set[str]) -> list[str]:
    """Read the JSON files kept beside every version of a Live folder, except the versions in `but`."""
    if not folder.is_dir():
        return []
    mine = {revision_key(path) for key, path in revisions(folder).items() if key in but}
    # Every kind of file counts, because any of them can name a run that its edit still needs.
    paths = []
    for path in folder.glob(".*-*.json"):
        key = path.stem.rsplit("-", 1)[-1]
        if re.fullmatch("[a-f0-9]{64}", key) and key not in mine and not path.is_symlink():
            paths.append(path)
    return _texts(paths)


def working_files(folder: Path, key: str, base: Path, listed: list[dict]) -> Optional[dict]:
    """Find what only this edit uses: its whole folder, or its runs in a workspace shared with other edits.

    A run counts as the edit's own when it was made during one of its recorded agent calls. Anything that a file,
    a call or a run of another edit names is left out, and so are runs nobody can attribute.

    Args:
        listed: Every edit of the workspace, as `clipflow.live.edits.projects.scan` returns them.

    Returns:
        `paths` and `whole`, the folder's place when all of it goes; None when nothing is known.
    """
    folder, base = direct(folder), base.resolve()
    rows = sessions(folder)
    row = next((s for s in rows if s["id"] == key), None)
    if row is None:
        return None
    root, output = folder.parent.parent, base / "output"
    others = {Path(r["live"]).resolve() for r in listed} - {folder}
    alone = len(rows) == 1 and root != base
    if (alone and root.parent in (output, output / "work") and not (root.parent == output and root.name in OUTPUT_FOLDERS)
            and not any(root in other.parents for other in others)):
        place = root.relative_to(base).as_posix()
        texts = _work_references(output, root)
        texts.extend(text for other in others for text in _sidecars(other, set()))
        texts += [files for other in others for *_, files in _calls(other)]
        for other in {base, *(other.parent.parent for other in others)}:
            texts += _texts([path for run in _runs(other).values() for path in run.glob("*.json")])
        named = re.compile(re.escape(place).replace("/", r"[\\/]+") + r"[\\/]", re.IGNORECASE)
        if not any(named.search(text) for text in texts):
            return dict(paths=[root], whole=place)
    runs = _runs(root)
    own = set(runs) if alone else _made(runs, folder, row["started"])
    if not own:
        return None
    used = _run_names(_sidecars(folder, set(row["revisions"])))
    used.update(_run_names(_work_references(output)))
    for other in others:
        used |= _run_names(_sidecars(other, set()))
    for session, _, _, files in _calls(folder):
        if session != row["started"]:
            used |= set(_RUN.findall(files))
    names: dict[str, set[str]] = {name: set() for name in runs}
    saved = [path for run in runs.values() for path in run.glob("*.json")]
    for path, text in zip(saved, _texts(saved)):
        names[path.parent.name].update(_RUN.findall(text))
    left = [name for name in runs if name not in own or name in used]
    kept = set(left)
    while left:  # What a kept run was made from stays too.
        for name in names[left.pop()] & own - kept:
            kept.add(name)
            left.append(name)
    paths = [runs[name] for name in sorted(own - kept)]
    return dict(paths=paths, whole=None) if paths else None


def deletion_files(folder: Path, key: str) -> tuple[dict, dict[str, Path], list[Path]]:
    """Collect the session, unshared versions and their metadata for preview or removal."""
    rows = sessions(folder)
    row = next((s for s in rows if s["id"] == key), None)
    if row is None:
        raise ValueError("This project is no longer available.")
    shared = {revision for other in rows if other is not row for revision in other["revisions"]}
    files = {revision: path for revision, path in revisions(folder).items()
             if revision in row["revisions"] and revision not in shared}
    videos = list(files.values())
    keys = {revision_key(path) for path in videos}
    short = {key[:16] for key in keys}
    metadata = [entry for video in videos for entry in storage_files(video) if entry != video]
    for path in folder.glob(".*-*.json"):
        kind, *parts = path.stem.split("-")
        if (kind == ".origin" and stored(path, None) in keys) or (kind == ".diff" and short & set(parts)) or keys & set(parts):
            metadata.append(path)
    return row, files, sorted(metadata)


def delete(folder: Path, key: str, trash: Callable[[Path], bool], working: Sequence[Path] = (),
           expected: Optional[dict] = None) -> None:
    """Delete one session: its versions go to the system trash, its notes and history are erased.

    Versions that another session also lists stay. Source media and videos outside the folder are never touched.

    Args:
        trash: Moves a folder to the system trash and tells whether it did.
        working: Folders of working files that go with the versions.
        expected: Previewed version and metadata paths, checked before moving anything.

    Raises:
        OSError: When the versions cannot be moved; everything is then left as it was.
    """
    row, files, metadata = deletion_files(folder, key)
    if expected is not None and (expected["videos"] != list(map(str, files.values())) or
                                 expected["metadata"] != list(map(str, metadata))):
        raise ValueError("Project files changed. Review them again before deleting.")
    _trash(folder, row["title"], list(files.values()), trash, [*working, *metadata])
    if row["active"]:
        write_json_atomic(folder / ".session.json",
                          dict(title="Live", previous=list(revisions(folder)), started=time.time()))
    else:
        write_json_atomic(folder / SESSIONS, [
            s for s in history(folder) if session_id(s.get("started")) != key])
    live_feedback.forget(folder, list(files))
    journal.forget(folder, row["started"])


def _trash(folder: Path, title: str, videos: list[Path], trash: Callable[[Path], bool],
           working: Sequence[Path]) -> None:
    """Move versions and the files kept beside them to the trash as one folder, or put everything back."""
    if not videos and not working:
        return
    own = [*(path for path in videos if path.is_file()), *working]
    if len({os.path.normcase(path.name) for path in own}) != len(own):
        raise ValueError("Review the project files again. Two items have the same name.")
    # One named folder is easy to find in the trash, and the player ignores it if it is put back.
    box = Path(tempfile.mkdtemp(prefix=file_name(title)[:-4][:40] + "-", dir=folder))
    moved = []
    try:
        for path in own:
            path.replace(box / path.name)
            moved.append(path)
        if not trash(box):
            raise OSError("The system trash did not take the videos.")
    except BaseException as error:
        for path in reversed(moved):
            if os.path.lexists(path):
                raise OSError(f"Original path is occupied. Recover remaining files from {box}.") from error
            (box / path.name).rename(path)
        box.rmdir()
        if isinstance(error, OSError):
            raise OSError(f"Nothing was deleted. {error.strerror or error}") from error
        raise
    names = {path.name for path in videos}
    write_json_atomic(folder / VERSIONS,
                      {name: row for name, row in stored(folder / VERSIONS, {}).items() if name not in names})
