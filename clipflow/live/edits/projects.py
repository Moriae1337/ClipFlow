"""Find every edit made in a workspace and keep each one restorable.

One edit is one Live session. Several can share an `output/live` folder, and only one is active there.
"""

import json
import logging
import time
from pathlib import Path
from typing import Optional

from clipflow.core.files import write_json_atomic
from clipflow.live.edits.versions import (
    SESSIONS,
    active_files,
    current_session,
    publish,
    revisions,
    session_files,
    session_id,
)
from clipflow.live.review import feedback as live_feedback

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


def stored(path: Path, default):
    """Read a JSON file of a Live folder, or return `default` when it is missing or damaged."""
    try:
        if path.is_file() and not path.is_symlink():
            return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        pass
    return default


def _current(folder: Path) -> dict:
    data = stored(folder / ".session.json", {})
    return data if isinstance(data, dict) else {}


def details(folder: Path, session: Optional[str] = None) -> dict:
    """Return what is stored about a session (None: the active one), or an empty dict."""
    if session is None or session == current_session(folder):
        return _current(folder)
    return _saved_session(folder, session)


def _saved_session(folder: Path, session: str) -> dict:
    return next((s for s in stored(folder / SESSIONS, [])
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
    """The size and frame rate the user picked for a session; see `clipflow.live.edits.edit_format`."""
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
    saved = [s for s in stored(folder / SESSIONS, []) if isinstance(s, dict) and s.get("started") != started]
    saved.append(dict(started=started, title=str(current.get("title") or "Live")[:70],
                      phrase=str(current.get("phrase") or "")[:80],
                      revisions=active, archived=time.time(), **_picked(current)))
    write_json_atomic(folder / SESSIONS, saved[-50:])


def sessions(folder: Path) -> list[dict]:
    """List restorable sessions, newest first. The active one is marked and always current."""
    return _sessions(folder, revisions(folder) if folder.is_dir() else {})


def _sessions(folder: Path, available: dict[str, Path]) -> list[dict]:
    current = _current(folder)
    active = list(active_files(folder, available)) if available else []
    rows = {}
    for item in stored(folder / SESSIONS, []):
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


def working(seen: Optional[float]) -> bool:
    """Tell whether an agent last seen at `seen` still counts as working."""
    return bool(seen and time.time() - seen < AGENT_ACTIVE)


def restore(folder: Path, key: str) -> None:
    """Make a saved session the one the agent works in. Its original start time keeps agent events accepted."""
    match = _saved_session(folder, key)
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
        for s in stored(folder / SESSIONS, [])])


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
        for entry in _sessions(folder, files):
            own = [files[r] for r in entry["revisions"]]
            stats = [p.stat() for p in own]
            states = [status for revision, status in notes if revision in entry["revisions"]]
            # "Live" is the default title, so the folder says more.
            title = entry["title"] if entry["title"] not in ("", "Live") else name or "Untitled"
            rows.append(dict(
                common, name=title, session=entry["id"], active=entry["active"],
                versions=len(own), size=sum(s.st_size for s in stats), latest=str(own[-1]),
                modified=max(s.st_mtime for s in stats),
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
