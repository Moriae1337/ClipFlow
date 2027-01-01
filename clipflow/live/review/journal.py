"""Keep a lasting local record of what the agent did, in plain words, beside each Live project.

One row is one MCP or Python operation: when it ran, what it worked on and how it ended. Rows are written whether or
not a player is open. Only the fields named here are kept; prompts, scripts and results are not, except the names
of the files a call opened and of what a search found.
"""

import json
import os
import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

from clipflow.core.sqlite import connect_sqlite
from clipflow.live.edits.versions import published_at, revision_key, session_files, session_start
from clipflow.live.review import descriptions, feedback

DB = ".journal.sqlite3"
KEPT = 5000  # Rows per Live folder; the oldest go first.
STALE_SECONDS = 2400  # Longer than any tool call may take, so its server stopped without an answer.
WORKING = frozenset(("started", "rendering"))
_COLUMNS = ("call", "session", "started", "ms", "route", "phase", "text", "note", "version", "seconds", "files", "found")
# Searches whose answer is kept: where their rows are, and the Library tab that shows them.
SEARCHES = {"edit_visuals.catalog": ("items", "visual"),
            "prepare_audio.search": ("results", "audio")}
_MEDIA = re.compile(r"\.(?:mp4|mov|mkv|webm|m4v|avi|mp3|wav|flac|m4a|ogg)$", re.IGNORECASE)

# What each call did, by tool and action. An action missing here is named as it is.
WORDS = {
    "python": {"render": "Render video", "render_page": "Render graphics",
               "create_graphics_scene": "Create graphics scene", "prepare_graphics_scene": "Check graphics scene",
               "save_graphics_overlay": "Save graphics overlay"},
    "prepare_audio": {"search": "Searched for sounds", "lines": "Searched the spoken lines",
                      "separate": "Separated voice from background", "narrate": "Recorded a voice-over"},
    "edit_visuals": {"catalog": "Searched for overlays", "prepare_video": "Prepared video",
                     "segment": "Cut out a subject",
                     "sequence": "Checked a mask over time", "enhance": "Enhanced the picture",
                     "compare_enhancement": "Compared picture enhancement"},
    "review_edit": {"workflow": "Updated the review"},
    "search_online": {"search": "Searched for media online", "inspect_provider": "Checked an online video",
                      "import_provider": "Downloaded an online video", "compare_enhancement": "Downloaded enhancement weights",
                      "narrate": "Recorded a cloud voice-over", "elevenlabs_voices": "Listed the ElevenLabs voices",
                      "fish_status": "Checked the Fish Audio account"},
}
_WORKFLOW = dict(event="Synchronized Live", open_live="Opened Live", announce="Named the edit", publish="Published a version",
                 library="Updated the library selection", remember="Updated Agent Memory")
_FILES = ("video", "path")
_NAMES = ("query", "asset_id", "provider", "mask_id")


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _short(value: object, limit: int = 240) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[:limit - 1] + "\u2026"


def _details(options: dict) -> list[str]:
    """Name the query, file, time or frame that a call works on."""
    details = [f"\u201c{_short(value, 60)}\u201d" if key == "query" else _short(value, 60)
               for key in _NAMES if isinstance(value := options.get(key), str) and value]
    file = next((value for key in _FILES if isinstance(value := options.get(key), str) and value), None)
    if file:
        details.append(re.split(r"[\\/]", file)[-1][:60])
    start, end = options.get("start"), options.get("end")
    if _number(start) and _number(end):
        details.append(f"{start:.2f}\u2013{end:.2f} s")
    frame = next((options[key] for key in ("seed_frame", "start_frame") if _number(options.get(key))), None)
    if frame is not None:
        details.append(f"frame {frame}")
    if isinstance(options.get("phrases"), list):
        count = len(options["phrases"])
        details.append(f"{count} phrase{'s' if count != 1 else ''}")
    return details


def describe(route: str, options: dict) -> tuple[str, str]:
    """Say in plain words what a call does.

    Returns:
        One line with its subject, and the agent's own words when the call carries them.
    """
    tool, _, action = route.partition(".")
    options = {**options, **options["request"]} if isinstance(options.get("request"), dict) else options
    if route == "edit_visuals.catalog" and not options.get("query"):
        options = dict(options, query=options.get("intent"))
    words = WORDS.get(tool, {})
    text = words.get(action) or (f"{tool} {action}".replace("_", " ").strip() if route != "unknown"
                                 else "Called an unknown action")
    note = ""
    if route == "review_edit.workflow":
        text = _WORKFLOW.get(options.get("op", ""), text)
        note = options.get("rule") or options.get("replace") or ""
        if options.get("op") == "feedback":
            text, note = ("Replied to your note", options["reply"]) if options.get("reply") else ("Checked for your notes", "")
    return " \u00b7 ".join([text, *_details(options)]), _short(note)


def _seconds(options: dict) -> Optional[float]:
    if _number(options.get("start")) and _number(options.get("end")):
        return float(options["start"])
    return None


def _strings(arguments: Any) -> Iterator[str]:
    """Yield the short texts inside a call's arguments."""
    stack = [arguments]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value[:50])
        elif isinstance(value, str) and 0 < len(value) < 400 and "\n" not in value:
            yield value


def opened(arguments: Any) -> list[str]:
    """The media files a call names, as written, without ClipFlow's own renders."""
    return sorted({value for value in _strings(arguments)
                   if _MEDIA.search(value) and ":" not in value[2:] and "output/mcp/" not in value.replace("\\", "/")})[:20]


def results(route: str, report: dict) -> list[dict]:
    """Name the first things a search found: `title` and `key`, the id or path that scripts use."""
    place, tab = SEARCHES.get(route, ("", ""))
    rows = report.get(place)
    found = []
    for row in rows if isinstance(rows, list) else ():
        key = isinstance(row, dict) and (row.get("path") or row.get("id"))
        if isinstance(key, str):
            title = row.get("name") or row.get("title") or (Path(key).stem if row.get("path") else key.split(":")[-1])
            title = re.sub(r"__\d+$", "", str(title)) if tab == "audio" else str(title).replace("_", " ")
            found.append(dict(title=_short(title, 80), key=key))
    return found[:10]


def project_folder(root: Path, arguments: Any) -> Path:
    """The Live folder a call belongs to: of the project its paths lie in, else of the workspace."""
    root = root.resolve()
    found = []
    for value in _strings(arguments):
        if not re.search(r"[\\/]", value):
            continue
        try:
            path = (root / value).resolve()
            for parent in (path, *path.parents):
                if root not in parent.parents:
                    break
                if (parent / "output/live").is_dir():
                    found.append(parent / "output/live")
                    break
        except (OSError, ValueError):
            continue
    return max(set(found), key=found.count) if found else root / "output/live"


def _read(folder: Path, session: Optional[str]) -> list[dict]:
    """Read one session's calls, oldest first."""
    started = session_start(folder) if session is None else float(session)
    path = folder / DB
    if not path.is_file():
        return []
    try:
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(
                f"SELECT {', '.join(_COLUMNS)} FROM calls WHERE session = ? ORDER BY started", (started,))]
    except sqlite3.Error:
        return []


def files(folder: Path, session: Optional[str] = None) -> list[str]:
    """The media files the agent opened in one session (None: its current one), in the order it met them."""
    rows = _read(folder, session)
    return list(dict.fromkeys(name for row in rows for name in json.loads(row["files"] or "[]")))


def forget(folder: Path, session: float) -> None:
    """Erase session activity while preserving the agent's last call time."""
    path = folder / DB
    if not path.is_file():
        return
    before = path.stat()
    with closing(connect_sqlite(path)) as db, db:
        db.execute("DELETE FROM calls WHERE session=?", (session or 0,))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def begin(folder: Path, call: str, route: str, options: dict, started: float) -> None:
    """Record that a call started."""
    script = route.startswith("python.")
    with closing(connect_sqlite(folder / DB)) as db, db:
        if script:
            db.execute("PRAGMA busy_timeout=50")
        db.execute("CREATE TABLE IF NOT EXISTS calls (call TEXT PRIMARY KEY, session REAL, started REAL, ms INTEGER, "
                   "route TEXT, phase TEXT, text TEXT, note TEXT, version TEXT, seconds REAL, files TEXT, found TEXT)")
        text, note = describe(route, options)
        db.execute(
            f"INSERT OR IGNORE INTO calls ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
            (call, session_start(folder), started, 0, route, "started", text, note, None, _seconds(options),
             "[]" if script else json.dumps(opened(options), ensure_ascii=False), None),
        )
        db.execute("DELETE FROM calls WHERE rowid <= (SELECT MAX(rowid) FROM calls) - ?", (KEPT,))


def finish(folder: Path, call: str, phase: str, ms: int, error: str = "", version: Optional[str] = None,
           found: Optional[list[dict]] = None) -> None:
    """Record how a call ended.

    Args:
        found: What a search returned; see `results`.
    """
    error = re.sub(r"^(?:Error executing tool \w+:\s*)+", "", error)  # The line already names the action.
    with closing(connect_sqlite(folder / DB)) as db, db:
        db.execute("UPDATE calls SET phase = ?, ms = MAX(ms, ?), version = COALESCE(?, version), found = COALESCE(?, found), "
                   "note = CASE WHEN ? = '' THEN note ELSE ? END WHERE call = ?",
                   (phase, ms, version, json.dumps(found, ensure_ascii=False) if found else None, error, _short(error), call))


@contextmanager
def script_activity(workspace: str | Path, action: str,
                    subject: object = None) -> Iterator[Callable[[int, int], None]]:
    """Record a script operation in its Live project and yield a completed-frame callback.

    Only the file name is displayed. A missing or busy journal must never interrupt an edit.
    """
    call, clock = uuid4().hex, time.monotonic()
    recorded = False
    try:
        root = Path(workspace).resolve(strict=True)
        path = str(subject) if isinstance(subject, (str, Path)) else ""
        folder = project_folder(root, [path]) if path else root / "output/live"
        db_path = folder / DB
        if folder.is_dir() and db_path.resolve() == db_path:
            # Output names are labels, not input footage for the Library.
            label = re.split(r"[\\/]", path)[-1]
            begin(folder, call, "python." + action, {"asset_id": label}, time.time())
            recorded = True
    except (OSError, TypeError, ValueError, RuntimeError, sqlite3.Error):
        pass
    if not recorded:
        yield lambda done, total: None
        return

    def update(phase: str, note: str):
        with suppress(sqlite3.Error, OSError), closing(sqlite3.connect(db_path, timeout=0.05)) as db, db:
            db.execute("UPDATE calls SET phase=?, ms=?, note=? WHERE call=?",
                       (phase, round((time.monotonic() - clock) * 1000), note, call))

    last = None

    def progress(done: int, total: int):
        nonlocal last
        now = time.monotonic()
        if last is None or now - last >= 0.5:
            last = now
            update("rendering", f"{done * 100 // total}%  ({done}/{total} frames)" if done < total else "Finalizing video")

    try:
        yield progress
    except BaseException as error:
        update("failed" if isinstance(error, Exception) else "cancelled", type(error).__name__)
        raise
    else:
        update("done", "")


def stamp(folder: Path) -> tuple:
    """Change whenever `entries` may return something else."""
    found: list[Optional[int]] = []
    for name in (DB, ".session.json", "."):  # The folder itself changes with a new description.
        try:
            found.append((folder / name).stat().st_mtime_ns)
        except OSError:
            found.append(None)
    return (str(folder), *found)


def entries(folder: Path, session: Optional[str] = None) -> list[dict]:
    """Return calls and versions for one session, oldest first.

    Repeated identical calls in a row become one entry.
    """
    rows = _read(folder, session)
    now, found = time.time(), []
    for row in rows:
        if row["phase"] in WORKING:
            row["phase"] = "working" if now - row["started"] - row["ms"] / 1000 < STALE_SECONDS else "unfinished"
        found.append(dict(kind="call", at=row["started"], text=row["text"], note=row["note"] or "", phase=row["phase"],
                          source="Python" if row["route"].startswith("python.") else "MCP",
                          ms=row["ms"], count=1, version=row["version"], seconds=row["seconds"],
                          found=json.loads(row["found"] or "[]"), tab=SEARCHES.get(row["route"], ("", ""))[1]))
    try:
        for path in session_files(folder, session).values():
            found.append(dict(kind="version", at=published_at(path), text="", note=descriptions.read(path) or "",
                              phase="done", ms=0, count=1, version=revision_key(path), seconds=None, found=[], tab=""))
    except OSError:
        pass
    found.sort(key=lambda entry: entry["at"])
    merged: list[dict] = []
    for item in found:
        last = merged[-1] if merged else None
        if last and item["kind"] == last["kind"] == "call" and all(
                item[key] == last[key] for key in ("source", "text", "note", "phase", "version", "found")):
            last.update(count=last["count"] + 1, ms=last["ms"] + item["ms"])
        else:
            merged.append(item)
    return merged


# A run of numbers after "at" counts as seconds only when one has a fraction or a unit follows:
# "at 12.92", "at 2 and 29.5 seconds". Bare integers ("inspected at 0, 81, 162") may be frames.
_RUN = re.compile(r"\bat\s+(\d+(?:\.\d+)?(?:\s*(?:,|and|to|-)\s*\d+(?:\.\d+)?)*)\s*(s\b|sec\b|seconds?\b)?",
                  re.IGNORECASE)


def mentioned_seconds(text: str) -> list[float]:
    """Seconds the agent names in its own words, in order and without repeats."""
    found: list[float] = []
    for match in _RUN.finditer(text or ""):
        numbers = re.findall(r"\d+(?:\.\d+)?", match.group(1))
        if match.group(2) or any("." in n for n in numbers):
            found.extend(value for value in map(float, numbers) if value not in found)
    return found


def steps(folder: Path, session: Optional[str] = None) -> list[dict]:
    """Read descriptions, the times they name and comment replies in publication order."""
    try:
        files = session_files(folder, session)
        keys = {url: revision_key(path) for url, path in files.items()}
    except OSError:
        return []
    replies: dict[str, list[str]] = {}
    try:
        answered = feedback.answered(folder, session)
        for note in feedback.notes(folder, session=session):
            url = answered.get(note["id"])
            if url in files and note.get("reply"):
                replies.setdefault(url, []).append(f"Your note \u201c{note['text'][:80]}\u201d: {note['reply']}")
    except (OSError, ValueError, sqlite3.Error):
        pass
    result = []
    for url, path in files.items():
        key = keys[url]
        text = descriptions.read(path)
        result.append(dict(version=key, text=text or "", seconds=mentioned_seconds(text or ""), notes=replies.get(url, [])))
    return result
