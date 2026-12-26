"""Find every edit made in a workspace, keep each one restorable and delete the ones the user drops.

One edit is one Live session. Several can share an `output/live` folder, and only one is active there.
"""

import json
import logging
import tempfile
import time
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
