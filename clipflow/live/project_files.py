"""Find the working files that belong to one edit alone, so they can be deleted with it."""

import os
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Optional

from clipflow.live import journal
from clipflow.live.activity import revision_key
from clipflow.live.projects import OUTPUT_FOLDERS, sessions
from clipflow.live.versions import revisions

# A run of ClipFlow has a folder of its own; shared caches have plain names and never match.
_RUN = re.compile(r"(?<![A-Za-z0-9-])[A-Za-z][A-Za-z0-9-]*[-_][0-9a-f]{12,32}")
_LIMIT = 8_000_000  # Bytes of one text file worth searching for names.


def _size(folder: Path) -> int:
    total, left = 0, [str(folder)]
    while left:
        try:
            with os.scandir(left.pop()) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        left.append(entry.path)
                    else:
                        total += entry.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return total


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
            if _RUN.fullmatch(path.name) and path.is_dir() and not path.is_symlink()} if folder.is_dir() else {}


def _made(runs: dict[str, Path], folder: Path, started: float) -> set[str]:
    """Name the runs that appeared during a call of this session and of no other one."""
    calls, found = _calls(folder), set()
    for name, path in runs.items():
        info = path.stat()
        at = min(info.st_ctime, info.st_mtime)
        if {session for session, begin, end, _ in calls if begin - 1 <= at <= end + 1} == {started}:
            found.add(name)
    return found


def _plans(folder: Path, but: set[str]) -> list[str]:
    """Read the plans kept beside every version of a Live folder, except the versions in `but`."""
    if not folder.is_dir():
        return []
    mine = {revision_key(path) for key, path in revisions(folder).items() if key in but}
    return _texts([path for kind in ("plan", "cuts") for path in folder.glob(f".{kind}-*.json")
                   if path.stem.split("-", 1)[1] not in mine])


def working_files(folder: Path, key: str, base: Path, listed: list[dict]) -> Optional[dict]:
    """Find what only this edit uses: its whole folder, or its runs in a workspace shared with other edits.

    A run counts as the edit's own when it was made during one of its recorded agent calls. Anything that a plan,
    a call or a run of another edit names is left out, and so are runs nobody can attribute.

    Args:
        listed: Every edit of the workspace, as `clipflow.live.projects.scan` returns them.

    Returns:
        `paths`, their `size` in bytes and `whole`, the folder's place when all of it goes; None when nothing is known.
    """
    folder, base = folder.resolve(), base.resolve()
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
        texts = [text for other in others for text in _plans(other, set())]
        texts += [files for other in others for *_, files in _calls(other)]
        for other in {base, *(other.parent.parent for other in others)}:
            texts += _texts([path for run in _runs(other).values() for path in run.glob("*.json")])
        named = re.compile(re.escape(place).replace("/", r"[\\/]+") + r"[\\/]", re.IGNORECASE)
        if not any(named.search(text) for text in texts):
            return dict(paths=[root], size=_size(root), whole=place)
    runs = _runs(root)
    own = set(runs) if alone else _made(runs, folder, row["started"])
    if not own:
        return None
    used = {name for text in _plans(folder, set(row["revisions"])) for name in _RUN.findall(text)}
    for other in others:
        used |= {name for text in _plans(other, set()) for name in _RUN.findall(text)}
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
    return dict(paths=paths, size=sum(map(_size, paths)), whole=None) if paths else None
