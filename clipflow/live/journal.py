"""Keep a lasting local record of what the agent did, in plain words, beside each Live project.

One row is one tool call: when it ran, what it worked on and how it ended. Rows are written whether or
not a player is open. Only the fields named here are kept; prompts, plans and results are not, except the names
of the files a call opened and of what a search found.
"""

import json
import os
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Optional

from clipflow.core.sqlite import connect_sqlite
from clipflow.live.activity import revision_key
from clipflow.live.descriptions import read
from clipflow.live.version_changes import read_plan
from clipflow.live.versions import current_session, session_files

DB = ".journal.sqlite3"
KEPT = 5000  # Rows per Live folder; the oldest go first.
STALE_SECONDS = 2400  # Longer than any tool call may take, so its server stopped without an answer.
WORKING = frozenset(("started", "preparing", "rendering", "queued", "running", "pending"))
_COLUMNS = ("call", "session", "started", "ms", "route", "phase", "text", "note", "version", "seconds", "files", "found")
# Searches whose answer is kept: where their rows are, and the Library tab that shows them.
SEARCHES = {"compose_layers.catalog": ("items", "visual"), "compose_layers.overlays": ("results", "visual"),
            "design_sound.search": ("results", "audio")}
_MEDIA = re.compile(r"\.(?:mp4|mov|mkv|webm|m4v|avi|mp3|wav|flac|m4a|ogg)$", re.IGNORECASE)

# What each call did, by tool and action. An action missing here is named as it is.
WORDS = {
    "project_context": {"": "Read the ClipFlow guide"},
    "plan_cut": {"": "Planned the cut"},
    "check_cut": {"": "Checked the cut plan"},
    "preview_edit": {"": "Rendered a draft"},
    "inspect_scene": {"view": "Looked at the source", "lines": "Searched the spoken lines",
                      "streams": "Checked the audio tracks", "reel": "Reviewed selected shots",
                      "prepare": "Prepared the source"},
    "inspect_music": {"structure": "Studied the music", "cues": "Found accents in the music"},
    "prepare_audio": {"compare": "Compared voice recordings", "separate": "Separated voice from background",
                      "align": "Aligned the dialogue", "revise": "Changed the dialogue lines",
                      "voices": "Listed the voice-over voices", "narrate": "Recorded a voice-over"},
    "design_sound": {"search": "Searched for sounds", "browse": "Browsed the sound library",
                     "compare": "Compared sounds", "index": "Checked the sound index",
                     "synthesize": "Created a sound", "overlay": "Added a sound", "apply": "Applied a sound recipe",
                     "save": "Saved a sound recipe", "recipes": "Listed the sound recipes",
                     "recipe": "Opened a sound recipe", "publish": "Saved a custom sound",
                     "source": "Opened a custom sound", "providers": "Listed the sound sources"},
    "mix_audio": {"render": "Mixed the audio", "from_cut": "Took the audio plan from the cut",
                  "inspect": "Checked the audio plan", "gain": "Changed the volume",
                  "effect": "Changed an audio effect", "effects": "Looked up audio effects",
                  "save_dsp": "Saved an audio process", "dsp": "Opened an audio process",
                  "process": "Processed a sound", "place": "Placed a voice in the mix"},
    "explore_motion": {"inspect": "Studied the movement", "compare": "Compared speeds", "render": "Rendered a speed change"},
    "design_graphics": {"render": "Rendered graphics", "preview": "Previewed graphics", "revise": "Changed graphics",
                        "inspect": "Inspected graphics", "animate": "Created an animation",
                        "change": "Changed an animation", "encode": "Rendered an animation",
                        "catalog": "Looked through animations", "sample": "Previewed an animation",
                        "compare": "Compared animations", "check": "Checked an animation",
                        "open": "Opened Blender", "step": "Worked in Blender", "close": "Closed Blender",
                        "scene": "Inspected a Blender scene", "edit": "Changed a Blender scene",
                        "recipe": "Opened an animation recipe",
                        "animation": "Inspected an animation"},
    "compose_layers": {"catalog": "Searched for effects", "audition": "Tried an effect on the video",
                       "segment": "Cut out a subject", "key": "Cut out a background colour",
                       "refine": "Refined a mask", "correct": "Corrected a mask", "combine": "Combined masks",
                       "masks": "Listed the masks", "mask": "Checked a mask", "sequence": "Checked a mask over time",
                       "activate": "Chose a mask", "adjust": "Added an effect layer", "add": "Added a layer",
                       "update": "Changed a layer", "replace": "Replaced a layer", "stack": "Stacked layers",
                       "animate": "Animated the cut", "color": "Measured the colours", "grade": "Previewed a colour grade",
                       "preview": "Previewed the composition", "inspect": "Checked the composition",
                       "render": "Rendered the composition", "flatten": "Merged layers",
                       "overlays": "Searched for overlays", "overlay": "Checked an overlay",
                       "import": "Imported an overlay",
                       "overlay_source": "Opened an overlay's source", "index_assets": "Indexed the visual files",
                       "save_graphics": "Saved graphics", "preset": "Applied an effect preset",
                       "save_preset": "Saved an effect preset", "program": "Saved an effect program",
                       "recipes": "Listed the visual recipes", "recipe": "Opened a visual recipe",
                       "save_recipe": "Saved a visual recipe", "enhancement_models": "Listed the enhancement models",
                       "compare_enhancement": "Compared picture enhancement"},
    "review_edit": {"cut": "Reviewed the finished cut", "frames": "Looked at frames", "listen": "Listened to the audio",
                    "measure": "Measured the audio", "sync": "Checked picture and sound together",
                    "timeline": "Read the timeline", "compare": "Compared two versions",
                    "record": "Recorded a comparison", "memory": "Read earlier reviews",
                    "workflow": "Updated the review"},
    "export_edit": {"project": "Rendered the project", "timeline": "Rendered the timeline", "changes": "Tried local changes",
                    "enhance": "Enhanced the picture", "deliver": "Saved the finished video"},
    "search_online": {"provider": "Searched for sounds online", "openverse": "Searched for sounds online",
                      "search_provider": "Searched for video online", "inspect_provider": "Checked an online video",
                      "import_provider": "Downloaded an online video", "compare_enhancement": "Downloaded enhancement weights",
                      "narrate": "Recorded a cloud voice-over", "elevenlabs_voices": "Listed the ElevenLabs voices",
                      "fish_status": "Checked the Fish Audio account"},
}
_WORKFLOW = dict(start="Started the review", advance="Finished a review step", status="Checked the review progress",
                 pause="Paused the review", resume="Resumed the review", event="Synchronized the review",
                 announce="Named the edit", publish="Published a version",
                 remember="Updated Agent Memory")
_FILES = ("video", "path", "audio", "baseline", "plan", "base", "composition", "render")
_NAMES = ("query", "effect_id", "recipe_id", "asset_id", "provider", "guide_for", "stage")


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _short(value, limit: int = 240) -> str:
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[:limit - 1] + "\u2026"


def _details(options: dict) -> list[str]:
    """Name what a call works on: a query, a file, a time, frames or shots."""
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
    frame = next((options[key] for key in ("seed_frame", "cut_frame", "start_frame") if _number(options.get(key))), None)
    if frame is not None:
        details.append(f"frame {frame}")
    if isinstance(options.get("shot"), str) or isinstance(options.get("shots"), list):
        shots = options["shots"] if isinstance(options.get("shots"), list) else [options["shot"]]
        details.append("shot " + ", ".join(str(shot)[:20] for shot in shots[:4]))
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
    if route == "compose_layers.catalog" and not options.get("query"):
        options = dict(options, query=options.get("intent"))
    elif isinstance(options.get("search"), dict):
        options = dict(options, query=options["search"].get("query"))
    words = WORDS.get(tool, {})
    text = words.get(action) or (f"{tool} {action}".replace("_", " ").strip() if route != "unknown"
                                 else "Called an unknown action")
    note = ""
    if route == "review_edit.workflow":
        text = _WORKFLOW.get(options.get("op", ""), text)
        note = options.get("observation") or options.get("intent") or options.get("rule") or options.get("replace") or ""
        if options.get("op") == "feedback":
            text, note = ("Replied to your note", options["reply"]) if options.get("reply") else ("Checked for your notes", "")
    elif route in ("review_edit.compare", "review_edit.record"):
        note = " - ".join(str(options[key]) for key in ("focus", "intent", "observation") if options.get(key))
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


def _session(folder: Path) -> float:
    try:
        return float(json.loads((folder / ".session.json").read_text(encoding="utf8")).get("started") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0.0


def _recent(folder: Path) -> list[dict]:
    """Calls the older 64-event status file still holds, one row per call."""
    try:
        events = json.loads((folder / ".activity.json").read_text(encoding="utf8"))
    except (OSError, ValueError):
        return []
    rows: dict[str, dict] = {}
    session = _session(folder)
    for event in events if isinstance(events, list) else []:
        try:
            if event["started"] >= session:
                rows[event["call"]] = dict(call=event["call"], session=session, started=event["started"],
                                           ms=event.get("ms") or 0, route=event["route"], phase=event["phase"],
                                           text=describe(event["route"], {})[0], note="",
                                           version=event.get("render") or event.get("marker"), seconds=None,
                                           files=None, found=None)
        except (KeyError, TypeError):
            continue
    return list(rows.values())


def _columns(db) -> set[str]:
    return {row[1] for row in db.execute("PRAGMA table_info(calls)")}


def _read(folder: Path, started: float) -> list[dict]:
    """One session's calls, oldest first. Columns an older journal lacks are None."""
    if not (folder / DB).is_file():
        return []
    with closing(sqlite3.connect(f"{(folder / DB).resolve().as_uri()}?mode=ro", uri=True)) as db:
        names = [name for name in _COLUMNS if name in _columns(db)]
        return [{**dict.fromkeys(_COLUMNS), **dict(zip(names, row))} for row in db.execute(
            f"SELECT {', '.join(names)} FROM calls WHERE session = ? ORDER BY started", (started,))]


def files(folder: Path, session: Optional[str] = None) -> list[str]:
    """The media files the agent opened in one session (None: its current one), in the order it met them."""
    try:
        rows = _read(folder, _session(folder) if session is None else float(session))
    except sqlite3.Error:
        return []
    return list(dict.fromkeys(name for row in rows for name in json.loads(row["files"] or "[]")))


def forget(folder: Path, session: float) -> None:
    """Erase the calls of a deleted session. The file's time stays: it tells when an agent last worked."""
    path = folder / DB
    if not path.is_file():
        return
    before = path.stat()
    with closing(connect_sqlite(path)) as db, db:
        db.execute("DELETE FROM calls WHERE session=?", (session or 0,))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))


def _insert(db, row: dict) -> None:
    db.execute(f"INSERT OR IGNORE INTO calls ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})",
               [row[key] for key in _COLUMNS])


def begin(folder: Path, call: str, route: str, options: dict, started: float) -> None:
    """Record that a call started."""
    fresh = not (folder / DB).exists()
    with closing(connect_sqlite(folder / DB)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS calls (call TEXT PRIMARY KEY, session REAL, started REAL, ms INTEGER, "
                   "route TEXT, phase TEXT, text TEXT, note TEXT, version TEXT, seconds REAL, files TEXT, found TEXT)")
        for column in {"files", "found"} - _columns(db):  # A journal from before searches were kept.
            db.execute(f"ALTER TABLE calls ADD COLUMN {column} TEXT")
        for row in _recent(folder) if fresh else ():
            _insert(db, row)
        text, note = describe(route, options)
        _insert(db, dict(call=call, session=_session(folder), started=started, ms=0, route=route, phase="started",
                         text=text, note=note, version=None, seconds=_seconds(options),
                         files=json.dumps(opened(options), ensure_ascii=False), found=None))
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


def stamp(folder: Path) -> tuple:
    """Change whenever `entries` may return something else."""
    found: list[Optional[int]] = []
    for name in (DB, ".activity.json", ".session.json", "."):  # The folder itself changes with a new description.
        try:
            found.append((folder / name).stat().st_mtime_ns)
        except OSError:
            found.append(None)
    return (str(folder), *found)


def entries(folder: Path, session: Optional[str] = None) -> list[dict]:
    """What the agent did in one session (None: its current one), oldest first, with its published versions in between.

    Repeated identical calls in a row become one entry. :returns: Dicts with `kind` ("call" or
    "version"), `at` (wall-clock seconds), `text`, `note`, `phase`, `ms` (summed), `count`,
    `version` (a snapshot key or None), `seconds` (a time on that version or None), `found` (what a search
    returned, each with `used`: whether the next version's plan has it) and `tab` (its Library tab).
    """
    rows, started = [], _session(folder) if session is None else float(session)
    try:
        if (folder / DB).is_file():
            rows = _read(folder, started)
        elif session in (None, current_session(folder)):
            rows = _recent(folder)
    except sqlite3.Error:
        pass
    now, found = time.time(), []
    for row in rows:
        if row["phase"] in WORKING:
            row["phase"] = "working" if now - row["started"] < STALE_SECONDS else "unfinished"
        found.append(dict(kind="call", at=row["started"], text=row["text"], note=row["note"] or "", phase=row["phase"],
                          ms=row["ms"], count=1, version=row["version"], seconds=row["seconds"],
                          found=json.loads(row["found"] or "[]"), tab=SEARCHES.get(row["route"], ("", ""))[1]))
    try:
        for path in session_files(folder, session).values():
            found.append(dict(kind="version", at=path.stat().st_mtime, text="", note=read(path) or "", phase="done", ms=0,
                              count=1, version=revision_key(path), seconds=None, found=[], tab="", path=path))
    except OSError:
        pass
    found.sort(key=lambda entry: entry["at"])
    plan = ""  # Of the version published next.
    for item in reversed(found):
        if item["kind"] == "version":
            plan = json.dumps(read_plan(item.pop("path")), ensure_ascii=False)
        for row in item["found"]:
            row["used"] = ": " + json.dumps(row["key"], ensure_ascii=False) in plan
    merged: list[dict] = []
    for item in found:
        last = merged[-1] if merged else None
        if last and item["kind"] == last["kind"] == "call" and all(
                item[key] == last[key] for key in ("text", "note", "phase", "version", "found")):
            last.update(count=last["count"] + 1, ms=last["ms"] + item["ms"])
        else:
            merged.append(item)
    return merged
