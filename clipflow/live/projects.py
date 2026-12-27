"""Find every edit made in a workspace, keep each one restorable and delete the ones the user drops.

One edit is one Live session. Several can share an `output/live` folder, and only one is active there.
"""

import json
import logging
import os
import re
import sqlite3
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from typing import Callable, Optional, Sequence

from clipflow.core.files import write_json_atomic
from clipflow.live import feedback as live_feedback
from clipflow.live import journal
from clipflow.live.activity import VERSIONS, revision_key
from clipflow.live.versions import (
    SESSIONS,
    current_session,
    file_name,
    publish,
    revisions,
    session_files,
    session_id,
)

logger = logging.getLogger(__name__)

AGENT_ACTIVE = 300  # Seconds after its last call during which an agent counts as working.
# The fixed places under output/: player versions, ClipFlow runs, finished videos and the agent's own files.
OUTPUT_FOLDERS = ("live", "mcp", "final", "work")


def previews(root: Path) -> list[Path]:
    """Completed MCP project previews, oldest first."""
    found = [p for p in (root / "output/mcp").glob("project-*/preview.mp4") if p.with_name("report.json").is_file()]
    return sorted(found, key=lambda p: p.stat().st_mtime_ns)


def seed(root: Path) -> Path:
    """Create a Live history from finished previews when a workspace has none."""
    folder = root / "output/live"
    if not folder.exists():
        for video in previews(root):
            publish(video, folder, why="An earlier preview, found when this project opened in Live.")
    return folder


def _read(path: Path, default):
    try:
        if path.is_file() and not path.is_symlink():
            return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        pass
    return default


def _current(folder: Path) -> dict:
    data = _read(folder / ".session.json", {})
    return data if isinstance(data, dict) else {}


def details(folder: Path, session: Optional[str] = None) -> dict:
    """Return what is stored about a session (None: the active one), or an empty dict."""
    if session is None or session == current_session(folder):
        return _current(folder)
    return next((s for s in _read(folder / SESSIONS, [])
                 if isinstance(s, dict) and session_id(s.get("started")) == session), {})


def title(folder: Path, session: Optional[str] = None) -> str:
    """Return a session's own title (None: the active one), or an empty string for the default one."""
    name = str(details(folder, session).get("title") or "")[:70]
    return "" if name == "Live" else name


def announce(folder: Path, title: Optional[str] = None, phrase: Optional[str] = None,
             status: Optional[str] = None) -> None:
    """Show the agent's words in the player without opening it.

    Args:
        title: Starts a new session and hides earlier versions. Omit it to update the active session.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ".session.json"
    if title is not None:
        # A size picked before the first version is meant for the edit that starts now.
        picked = {} if session_files(folder) else _picked(_current(folder))
        archive(folder)
        session = dict(title=title[:70], previous=list(revisions(folder)), started=time.time(), **picked)
    else:
        session = json.loads(path.read_text(encoding="utf8")) if path.is_file() else dict(title="Live", previous=[])
    if title is not None or status is not None:
        session["message"] = (status or "")[:240]
    if phrase is not None:
        session["phrase"] = " ".join(phrase.split())[:80]
    session["updated"] = time.time()
    write_json_atomic(path, session)


def _picked(row: dict) -> dict:
    """The size and frame rate the user picked for a session; see `clipflow.live.edit_format`."""
    return {key: row[key] for key in ("size", "size_note", "fps") if row.get(key)}


def archive(folder: Path) -> None:
    """Remember the active session before another one hides it."""
    if not folder.is_dir():
        return
    active = list(session_files(folder))
    if not active:
        return
    current = _current(folder)
    started = float(current.get("started") or 0)
    saved = [s for s in _read(folder / SESSIONS, []) if isinstance(s, dict) and s.get("started") != started]
    saved.append(dict(started=started, title=str(current.get("title") or "Live")[:70],
                      phrase=str(current.get("phrase") or "")[:80],
                      revisions=active, archived=time.time(), **_picked(current)))
    write_json_atomic(folder / SESSIONS, saved[-50:])


def sessions(folder: Path) -> list[dict]:
    """List restorable sessions, newest first. The active one is marked and always current."""
    available = revisions(folder) if folder.is_dir() else {}
    current = _current(folder)
    active = list(session_files(folder)) if available else []
    rows = {}
    for item in _read(folder / SESSIONS, []):
        if not isinstance(item, dict):
            continue
        kept = [r for r in item.get("revisions", []) if r in available]
        if kept:
            rows[item.get("started")] = dict(id=session_id(item.get("started")), started=item.get("started"),
                                             title=item.get("title", "Live"), versions=len(kept), active=False,
                                             revisions=kept)
    if active:
        started = float(current.get("started") or 0)
        rows[started] = dict(id=session_id(started), started=started, title=str(current.get("title") or "Live")[:70],
                             versions=len(active), active=True, revisions=active)
    return sorted(rows.values(), key=lambda s: s["started"] or 0, reverse=True)


def agent_seen(folder: Path) -> Optional[float]:
    """When an agent last called ClipFlow for this folder's active session, or None."""
    times = []
    for name in (".activity.json", ".journal.sqlite3"):
        try:
            times.append((folder / name).stat().st_mtime)
        except OSError:
            continue
    return max(times, default=None)


def restore(folder: Path, key: str) -> None:
    """Make a saved session the one the agent works in. Its original start time keeps agent events accepted."""
    match = next((s for s in _read(folder / SESSIONS, []) if isinstance(s, dict) and session_id(s.get("started")) == key),
                 None)
    if not match:
        raise ValueError("This session is no longer available.")
    started = match["started"]
    archive(folder)
    hidden = [r for r in revisions(folder) if r not in match["revisions"]]
    write_json_atomic(folder / ".session.json", dict(title=match["title"], previous=hidden, started=started,
                                                    updated=time.time(), message="Reopened",
                                                    phrase=match.get("phrase", ""), **_picked(match)))


def change(folder: Path, key: str, **values) -> None:
    """Store values such as the title of one saved or active session; its videos and notes stay untouched."""
    row = next((s for s in sessions(folder) if s["id"] == key), None)
    if row is None:
        raise ValueError("This project is no longer available.")
    if row["active"]:
        write_json_atomic(folder / ".session.json", {"previous": [], **_current(folder), **values})
        return
    write_json_atomic(folder / SESSIONS, [
        {**s, **values} if isinstance(s, dict) and session_id(s.get("started")) == key else s
        for s in _read(folder / SESSIONS, [])])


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
    metadata = []
    for path in folder.glob(".*-*.json"):
        kind, *parts = path.stem.split("-")
        if (kind == ".origin" and _read(path, None) in keys) or (kind == ".diff" and short & set(parts)) or keys & set(parts):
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
            s for s in _read(folder / SESSIONS, []) if not isinstance(s, dict) or session_id(s.get("started")) != key])
    live_feedback.forget(folder, list(files))
    journal.forget(folder, row["started"])


def _trash(folder: Path, title: str, videos: list[Path], trash: Callable[[Path], bool],
           working: Sequence[Path]) -> None:
    """Move versions and the files kept beside them to the trash as one folder, or put everything back."""
    if not videos and not working:
        return
    own = [*videos, *working]
    # One named folder is easy to find in the trash, and the player ignores it if it is put back.
    box = Path(tempfile.mkdtemp(prefix=file_name(title)[:-4][:40] + "-", dir=folder))
    moved = []
    try:
        for path in own:
            path.replace(box / path.name)
            moved.append(path)
        if not trash(box):
            raise OSError("The system trash did not take the videos.")
    except OSError as error:
        for path in moved:
            (box / path.name).replace(path)
        box.rmdir()
        raise OSError(f"Nothing was deleted. {error.strerror or error}") from error
    names = {path.name for path in videos}
    write_json_atomic(folder / VERSIONS,
                      {name: row for name, row in _read(folder / VERSIONS, {}).items() if name not in names})


def _edits(name: str, root: Path, base: Path) -> list[dict]:
    """Describe each edit in one folder; `name` is empty for the workspace itself."""
    folder = root / "output/live"
    common = dict(live=str(folder), root=str(root), place=(root if name else folder).relative_to(base).as_posix(), kind="live", session=None,
                  active=True, versions=0, modified=0, to_check=0, waiting=0, agent=None,
                  latest=None)
    try:
        if not folder.is_dir():
            found = previews(root)
            return [dict(common, name=name or "Untitled", kind="previews", versions=len(found), latest=str(found[-1]),
                         modified=found[-1].stat().st_mtime)] if found else []
        files = revisions(folder)
        try:
            notes = live_feedback.states(folder)
        except Exception as error:  # Unreadable notes do not hide the videos.
            logger.warning("Notes in %s were not read: %s", folder, error)
            notes = []
        rows = []
        for entry in sessions(folder):
            own = [files[r] for r in entry["revisions"] if r in files]
            stats = [p.stat() for p in own]
            states = [status for revision, status in notes if revision in entry["revisions"]]
            # "Live" is the default title, so the folder says more.
            title = entry["title"] if entry["title"] not in ("", "Live") else name or "Untitled"
            rows.append(dict(
                common, name=title, session=entry["id"], active=entry["active"],
                versions=len(own), size=sum(s.st_size for s in stats), latest=str(own[-1]) if own else None,
                modified=max((s.st_mtime for s in stats), default=0),
                to_check=sum(s in ("addressed", "needs_review") for s in states),
                waiting=sum(s in ("pending", "in_progress") for s in states),
                agent=agent_seen(folder) if entry["active"] else None))
        return rows
    except Exception as error:  # A broken project must not hide the others.
        logger.warning("Project %s was not read: %s", folder, error)
        return [dict(common, name=name or "Untitled", kind="unreadable")]


def scan(base: Path) -> list[dict]:
    """List every edit in the workspace and in folders under output/, most recently changed first."""
    base = base.resolve()
    rows = _edits("", base, base)
    output = base / "output"
    for parent in (output, output / "work"):
        for root in parent.iterdir() if parent.is_dir() else ():
            if root.is_dir() and not root.is_symlink() and (parent != output or root.name not in OUTPUT_FOLDERS):
                rows.extend(_edits(root.name, root, base))
    return sorted(rows, key=lambda r: r["modified"], reverse=True)
