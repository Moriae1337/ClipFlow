"""Find every edit made in a workspace, keep each one restorable and start one from a video.

One edit is one Live session. Several can share an `output/live` folder, and only one is active there.
"""

import json
import logging
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from clipflow.core import processes
from clipflow.core.files import write_json_atomic
from clipflow.core.workspace import VIDEO_SUFFIXES
from clipflow.live.edits.versions import (
    SESSIONS,
    active_files,
    current_session,
    history,
    materialize,
    publish,
    published_at,
    revision_key,
    revisions,
    session_id,
    storage_files,
)
from clipflow.live.review import feedback as live_feedback

logger = logging.getLogger(__name__)

AGENT_ACTIVE = 300  # Seconds after its last call during which an agent counts as working.
# The fixed places under output/: player versions, ClipFlow runs, finished videos and the agent's own files.
OUTPUT_FOLDERS = ("live", "mcp", "final", "work")


def stored(path: Path, default: Any) -> Any:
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
    return next((s for s in history(folder)
                 if session_id(s.get("started")) == session), {})


def title(folder: Path, session: Optional[str] = None) -> str:
    """Return a session's own title (None: the active one), or an empty string for the default one."""
    name = str(details(folder, session).get("title") or "")[:70]
    return "" if name == "Live" else name


def announce(folder: Path, title: Optional[str] = None, phrase: Optional[str] = None,
             *, previous: Optional[dict[str, Path]] = None) -> None:
    """Show the agent's words in the player without opening it.

    Args:
        title: Starts a new session and hides earlier versions. Omit it to update the active session.
        previous: Versions visible on disk before publishing the first video of the new edit.
    """
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ".session.json"
    if title is not None:
        # A size picked before the first version is meant for the edit that starts now.
        available = revisions(folder) if previous is None else previous
        picked = {} if active_files(folder, available) else _picked(_current(folder))
        archive(folder, available)
        session = dict(title=title[:70], previous=list(available), started=time.time(), **picked)
    else:
        session = json.loads(path.read_text(encoding="utf8")) if path.is_file() else dict(title="Live", previous=[])
    if phrase is not None:
        session["phrase"] = " ".join(phrase.split())[:80]
    session["updated"] = time.time()
    write_json_atomic(path, session)


def _picked(row: dict) -> dict:
    """The size and frame rate the user picked for a session; see `clipflow.live.edits.edit_format`."""
    return {key: row[key] for key in ("size", "size_note", "fps") if row.get(key)}


def _kept(row: dict) -> dict:
    """What a session keeps while another one is active: the picked format and the video it was opened from."""
    return _picked(row) | {key: row[key] for key in ("input", "initial") if row.get(key)}


def archive(folder: Path, available: Optional[dict[str, Path]] = None) -> None:
    """Remember the active session before another one hides it."""
    if not folder.is_dir():
        return
    active = list(active_files(folder, available))
    if not active:
        return
    current = _current(folder)
    started = float(current.get("started") or 0)
    saved = [s for s in history(folder) if s.get("started") != started]
    saved.append(dict(started=started, title=str(current.get("title") or "Live")[:70],
                      phrase=str(current.get("phrase") or "")[:80],
                      revisions=active, **_kept(current)))
    write_json_atomic(folder / SESSIONS, saved)


def sessions(folder: Path) -> list[dict]:
    """List restorable sessions, newest first. The active one is marked and always current."""
    return _sessions(folder, revisions(folder) if folder.is_dir() else {})


def _sessions(folder: Path, available: dict[str, Path]) -> list[dict]:
    current = _current(folder)
    active = list(active_files(folder, available)) if available else []
    rows = {}
    for item in history(folder):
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
    try:
        return (folder / ".journal.sqlite3").stat().st_mtime
    except OSError:
        return None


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
                                                    updated=time.time(),
                                                    phrase=match.get("phrase", ""), **_kept(match)))


def reopen(folder: Path, source: str) -> Optional[Path]:
    """Return to the session opened from a video and give its first version, or None when there is none.

    Args:
        source: The `revision_key` of the video.
    """
    files = {path.name: path for path in revisions(folder).values()}
    current = _current(folder)
    for row in (current, *reversed(history(folder))):
        if isinstance(row, dict) and row.get("input") == source and row.get("initial") in files:
            if row is not current:
                restore(folder, session_id(row["started"]))
            return materialize(files[row["initial"]])
    return None


def change(folder: Path, key: str, **values) -> None:
    """Store values such as the title of one saved or active session; its videos and notes stay untouched."""
    row = next((s for s in sessions(folder) if s["id"] == key), None)
    if row is None:
        raise ValueError("This project is no longer available.")
    if row["active"]:
        write_json_atomic(folder / ".session.json", {"previous": [], **_current(folder), **values})
        return
    write_json_atomic(folder / SESSIONS, [
        {**s, **values} if session_id(s.get("started")) == key else s
        for s in history(folder)])


def _edits(name: str, root: Path, base: Path) -> list[dict]:
    """Describe each edit in one folder; `name` is empty for the workspace itself."""
    folder = root / "output/live"
    common = dict(live=str(folder), place=(root if name else folder).relative_to(base).as_posix(), kind="live",
                  session=None, active=True, versions=0, modified=0, to_check=0, waiting=0, agent=None, latest=None)
    try:
        if not folder.is_dir():
            return []
        files = revisions(folder)
        try:
            notes = live_feedback.states(folder)
        except Exception as error:  # Unreadable notes do not hide the videos.
            logger.warning("Notes in %s were not read: %s", folder, error)
            notes = []
        rows = []
        for entry in _sessions(folder, files):
            own = [files[r] for r in entry["revisions"]]
            stats = [file.stat() for p in own for root_path in storage_files(p)
                     for file in (root_path.iterdir() if root_path.is_dir() else [root_path])]
            states = [status for revision, status in notes if revision in entry["revisions"]]
            # "Live" is the default title, so the folder says more.
            title = entry["title"] if entry["title"] not in ("", "Live") else name or "Untitled"
            rows.append(dict(
                common, name=title, session=entry["id"], active=entry["active"],
                versions=len(own), size=sum({(s.st_dev, s.st_ino): s.st_size for s in stats}.values()), latest=str(own[-1]),
                modified=max(published_at(p) for p in own),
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


OPENED = "The video opened in the player as the starting version."


def open_video(source: Path, folder: Path) -> Path:
    """Start a V0 session, preserving older snapshots. Reopening the same source returns to its session."""
    import av

    source = source.resolve(strict=True)
    if not source.is_file() or source.suffix.lower() not in VIDEO_SUFFIXES:
        raise ValueError("Choose a local MP4, M4V, MOV, MKV, WebM or AVI video.")
    folder.mkdir(parents=True, exist_ok=True)
    session = folder / ".session.json"
    key = revision_key(source)
    if item := reopen(folder, key):
        return item
    previous = revisions(folder)
    with av.open(str(source), options={"protocol_whitelist": "file"}) as movie:
        if not movie.streams.video:
            raise ValueError("No video stream.")
        stream = movie.streams.video[0]
        # Rotated phone footage needs a rendered copy with the displayed dimensions.
        compatible = (stream.codec_context.name == "h264"
                      and stream.codec_context.pix_fmt in ("yuv420p", "yuvj420p")
                      and (not movie.streams.audio or movie.streams.audio[0].codec_context.name == "aac")
                      and not getattr(next(movie.decode(stream), None), "rotation", 0))
    archive(folder)  # Before the copy, which would join the old session.
    if compatible and source.suffix.lower() == ".mp4":
        snapshot = publish(source, folder, why=OPENED)
    else:
        if not shutil.which("ffmpeg"):
            raise ValueError("This video needs FFmpeg for a playback copy. Install FFmpeg and add it to PATH.")
        with tempfile.TemporaryDirectory(prefix="live-import-") as tmp:
            output = Path(tmp) / "V0.mp4"

            def convert(*codecs: str) -> bool:
                result = processes.run([
                    "ffmpeg", "-nostdin", "-y", "-v", "error", "-protocol_whitelist", "file", "-i", str(source),
                    "-map", "0:v:0", "-map", "0:a:0?", *codecs, "-movflags", "+faststart", str(output),
                ], capture_output=True, creationflags=processes.HIDDEN)
                return result.returncode == 0

            copied = compatible and source.suffix.lower() in (".mov", ".m4v", ".mkv") and convert("-c", "copy")
            if not copied and not convert(
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-crf", "17", "-preset", "veryfast", "-fps_mode", "passthrough", "-c:a", "aac",
            ):
                raise ValueError("FFmpeg could not prepare a local playback copy.")
            snapshot = publish(output, folder, why=OPENED)
    now = time.time()
    write_json_atomic(session, dict(title=source.stem, previous=list(previous), input=key,
                                    initial=snapshot.name, started=now, updated=now))
    return snapshot
