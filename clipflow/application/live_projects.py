"""Find local Live projects and keep every review session restorable without deleting media."""

import json
import re
import time
from pathlib import Path

from clipflow.application import live_feedback
from clipflow.application.live_media import publish, revisions, session_files
from clipflow.infrastructure.json_io import write_json_atomic

SESSIONS = ".sessions.json"
# Throwaway folders from tests, probes and caches stay hidden unless asked for.
_SCRATCH = re.compile(r"^(pytest-|tmp)|(-cache|probe)", re.IGNORECASE)


def previews(root: Path) -> list[Path]:
    """Completed MCP project previews, oldest first."""
    found = [p for p in (root / "output/mcp").glob("project-*/preview.mp4") if p.with_name("report.json").is_file()]
    return sorted(found, key=lambda p: p.stat().st_mtime_ns)


def seed(root: Path) -> Path:
    """Create a Live history from finished previews when a workspace has none."""
    folder = root / "output/live"
    if not folder.exists():
        for video in previews(root):
            publish(video, folder)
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
                      revisions=active, archived=time.time()))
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
            rows[item.get("started")] = dict(id=_key(item.get("started")), started=item.get("started"),
                                             title=item.get("title", "Live"), versions=len(kept), active=False)
    if active:
        started = float(current.get("started") or 0)
        rows[started] = dict(id=_key(started), started=started, title=str(current.get("title") or "Live")[:70],
                             versions=len(active), active=True)
    return sorted(rows.values(), key=lambda s: s["started"] or 0, reverse=True)


def _key(started) -> str:
    # Text ids survive the player's JSON round trip, unlike long floats.
    return repr(float(started or 0))


def restore(folder: Path, key: str) -> None:
    """Show a saved session again. Its original start time keeps agent events accepted."""
    match = next((s for s in _read(folder / SESSIONS, []) if isinstance(s, dict) and _key(s.get("started")) == key),
                 None)
    if not match:
        raise ValueError("This session is no longer available.")
    started = match["started"]
    archive(folder)
    hidden = [r for r in revisions(folder) if r not in match["revisions"]]
    write_json_atomic(folder / ".session.json", dict(title=match["title"], previous=hidden, started=started,
                                                    updated=time.time(), message="Reopened"))


def _summary(name: str, root: Path, base: Path) -> dict:
    folder = root / "output/live"
    row = dict(name=name, root=str(root), live=str(folder), hidden=bool(_SCRATCH.search(root.name)) and root != base)
    try:
        if folder.is_dir():
            files = session_files(folder)
            stamps = [p.stat().st_mtime for p in files.values()]
            activity = folder / ".activity.json"
            try:
                notes = len([n for n in live_feedback.notes(folder) if n["status"] != "resolved"])
            except Exception:
                notes = None  # Unreadable notes do not hide the videos.
            row.update(kind="live", versions=len(files), open_notes=notes,
                       sessions=len(sessions(folder)), modified=max(stamps, default=folder.stat().st_mtime),
                       agent=activity.stat().st_mtime if activity.is_file() else None)
        else:
            found = previews(root)
            if not found:
                return {}
            row.update(kind="previews", versions=len(found), open_notes=0, sessions=0,
                       modified=found[-1].stat().st_mtime, agent=None)
    except Exception:  # A broken project must not hide the others.
        row.update(kind="unreadable", versions=0, open_notes=0, sessions=0, modified=0, agent=None)
    return row


def scan(base: Path) -> list[dict]:
    """List the workspace and its nested projects under output/, most recently changed first."""
    base = base.resolve()
    rows = [_summary("(workspace)", base, base)]
    output = base / "output"
    if output.is_dir():
        for root in output.iterdir():
            if root.is_dir() and not root.is_symlink() and root.name not in ("live", "mcp"):
                rows.append(_summary(root.name, root, base))
    rows = [r for r in rows if r]
    return sorted(rows, key=lambda r: r["modified"], reverse=True)
