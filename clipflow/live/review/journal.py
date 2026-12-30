"""Keep a lasting local record of what the agent did, in plain words, beside each Live project.

One row is one MCP or SDK operation: when it ran, what it worked on and how it ended. Rows are written whether or
not a player is open. Only the fields named here are kept; prompts, plans and results are not, except the names
of the files a call opened and of what a search found.
"""

import json
import os
import re
import sqlite3
import time
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Optional
from uuid import uuid4

from clipflow.core.sqlite import connect_sqlite
from clipflow.live.edits.identity import revision_key
from clipflow.live.edits.versions import session_files, session_start
from clipflow.live.review import file_activity
from clipflow.live.review.descriptions import read
from clipflow.live.review.version_changes import read_plan

DB = ".journal.sqlite3"
KEPT = 5000  # Rows per Live folder; the oldest go first.
STALE_SECONDS = 2400  # Longer than any tool call may take, so its server stopped without an answer.
WORKING = frozenset(("started", "preparing", "rendering", "queued", "running", "pending"))
_COLUMNS = ("call", "session", "started", "ms", "route", "phase", "text", "note", "version", "seconds", "files", "found")
# Searches whose answer is kept: where their rows are, and the Library tab that shows them.
SEARCHES = {"edit_visuals.catalog": ("items", "visual"),
            "prepare_audio.search": ("results", "audio")}
_MEDIA = re.compile(r"\.(?:mp4|mov|mkv|webm|m4v|avi|mp3|wav|flac|m4a|ogg)$", re.IGNORECASE)

# What each call did, by tool and action. An action missing here is named as it is.
WORDS = {
    "sdk": {"index_assets": "Index visual files", "save_style": "Save a style",
            "render": "Render video", "finish": "Save edit sources", "audition": "Preview effects",
            "visual_catalog": "Search visual library", "render_page": "Render graphics",
            "create_graphics_scene": "Create graphics scene", "prepare_graphics_scene": "Check graphics scene",
            "prepare_python_trial": "Preview Python effect", "render_overlay_variant": "Render overlay variant",
            "checkout_overlay_source": "Open overlay source", "save_graphics_overlay": "Save graphics overlay",
            "save_overlay_generator": "Save overlay generator", "render_sfx_draft": "Render sound draft",
            "checkout_sfx_source": "Open sound source", "save_sfx_generator": "Check or save sound generator"},
    "prepare_audio": {"search": "Searched for sounds", "lines": "Searched the spoken lines",
                      "separate": "Separated voice from background", "narrate": "Recorded a voice-over"},
    "edit_visuals": {"catalog": "Searched for effects", "render": "Rendered a speed change",
                     "segment": "Cut out a subject", "correct": "Corrected a mask",
                     "sequence": "Checked a mask over time", "enhance": "Enhanced the picture",
                     "compare_enhancement": "Compared picture enhancement"},
    "review_edit": {"workflow": "Updated the review"},
    "search_online": {"search": "Searched for media online", "inspect_provider": "Checked an online video",
                      "import_provider": "Downloaded an online video", "compare_enhancement": "Downloaded enhancement weights",
                      "narrate": "Recorded a cloud voice-over", "elevenlabs_voices": "Listed the ElevenLabs voices",
                      "fish_status": "Checked the Fish Audio account"},
}
_WORKFLOW = dict(event="Synchronized Live", announce="Named the edit", publish="Published a version",
                 library="Updated the library selection", remember="Updated Agent Memory")
_FILES = ("video", "path", "plan")
_NAMES = ("query", "recipe_id", "asset_id", "provider", "mask_id")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _short(value, limit: int = 240) -> str:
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
    elif isinstance(options.get("timestamps"), list):
        times = [value for value in options["timestamps"] if _number(value)]
        details.append(", ".join(f"{value:.2f}" for value in times[:6]) + (" s" if len(times) <= 6 else " s \u2026"))
    frame = next((options[key] for key in ("seed_frame", "cut_frame", "start_frame", "frame") if _number(options.get(key))), None)
    if frame is not None:
        details.append(f"frame {frame}")
    if isinstance(options.get("phrases"), list):
        details.append(f"{(size := len(options['phrases']))} phrase{'s' if size != 1 else ''}")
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
    times = options.get("timestamps")
    return float(times[0]) if isinstance(times, list) and times and _number(times[0]) else None


def _strings(arguments):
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


def opened(arguments) -> list[str]:
    """The media files a call names, as written, without ClipFlow's own renders."""
    return sorted({value for value in _strings(arguments)
                   if _MEDIA.search(value) and ":" not in value[2:] and "output/mcp/" not in value.replace("\\", "/")})[:20]


def results(route: str, report: dict) -> list[dict]:
    """Name the first things a search found: `title` and `key`, the id or path that plans use."""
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


def project_folder(root: Path, arguments) -> Path:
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
    file_activity.forget(folder, session)
    path = folder / DB
    if not path.is_file():
        return
    before = path.stat()
    with closing(connect_sqlite(path)) as db, db:
        db.execute("DELETE FROM calls WHERE session=?", (session or 0,))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def begin(folder: Path, call: str, route: str, options: dict, started: float) -> None:
    """Record that a call started."""
    script = route.startswith("sdk.")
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
    """Record how a call ended. A late "still working" answer never hides a finished background job.

    Args:
        found: What a search returned; see `results`.
    """
    error = re.sub(r"^(?:Error executing tool \w+:\s*)+", "", error)  # The line already names the action.
    with closing(connect_sqlite(folder / DB)) as db, db:
        done = "" if phase not in WORKING else f" AND phase IN ({', '.join(repr(p) for p in sorted(WORKING))})"
        db.execute("UPDATE calls SET phase = ?, ms = MAX(ms, ?), version = COALESCE(?, version), found = COALESCE(?, found), "
                   f"note = CASE WHEN ? = '' THEN note ELSE ? END WHERE call = ?{done}",
                   (phase, ms, version, json.dumps(found, ensure_ascii=False) if found else None, error, _short(error), call))


@contextmanager
def sdk_activity(workspace, action: str, subject=None):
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
            begin(folder, call, "sdk." + action, {"asset_id": label}, time.time())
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
    for name in (DB, file_activity.DB, ".session.json", "."):  # The folder itself changes with a new description.
        try:
            found.append((folder / name).stat().st_mtime_ns)
        except OSError:
            found.append(None)
    return (str(folder), *found)


def entries(folder: Path, session: Optional[str] = None) -> list[dict]:
    """Return calls, versions and local file events for one session, oldest first.

    Repeated identical calls in a row become one entry. File events have only
    `kind`, `at` (wall-clock seconds), `source`, `phase` and `text`.
    """
    rows = _read(folder, session)
    now, found = time.time(), []
    for row in rows:
        if row["phase"] in WORKING:
            row["phase"] = "working" if now - row["started"] - row["ms"] / 1000 < STALE_SECONDS else "unfinished"
        found.append(dict(kind="call", at=row["started"], text=row["text"], note=row["note"] or "", phase=row["phase"],
                          source="SDK" if row["route"].startswith("sdk.") else "MCP",
                          ms=row["ms"], count=1, version=row["version"], seconds=row["seconds"],
                          found=json.loads(row["found"] or "[]"), tab=SEARCHES.get(row["route"], ("", ""))[1]))
    try:
        for path in session_files(folder, session).values():
            found.append(dict(kind="version", at=path.stat().st_mtime, text="", note=read(path) or "", phase="done", ms=0,
                              count=1, version=revision_key(path), seconds=None, found=[], tab="", path=path))
    except OSError:
        pass
    found.sort(key=lambda entry: entry["at"])
    snapshot, plan = None, ""
    for item in reversed(found):
        if item["kind"] == "version":
            snapshot, plan = item.pop("path"), ""
        if item["found"] and snapshot and not plan:
            plan = json.dumps(read_plan(snapshot), ensure_ascii=False)
        for row in item["found"]:
            row["used"] = ": " + json.dumps(row["key"], ensure_ascii=False) in plan
    merged: list[dict] = []
    for item in found:
        last = merged[-1] if merged else None
        if last and item["kind"] == last["kind"] == "call" and all(
                item[key] == last[key] for key in ("source", "text", "note", "phase", "version", "found")):
            last.update(count=last["count"] + 1, ms=last["ms"] + item["ms"])
        else:
            merged.append(item)
    merged.extend(file_activity.entries(folder, session))
    return sorted(merged, key=lambda entry: entry["at"])
