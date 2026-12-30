"""Keep user review notes on immutable Live revisions, independently of the agent cursor."""

import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Optional

from clipflow.core.files import write_json_atomic
from clipflow.live.edits.identity import revision_key
from clipflow.live.edits.versions import session_files
from clipflow.live.review.sketch import check

DB = ".feedback.sqlite3"
AGENT_STATES = ("in_progress", "addressed", "needs_review")


def navigation(video: Path) -> dict:
    """Map source positions for notes on linear project shots."""
    report = video.with_name("report.json")
    plan = video.with_name("project.json")
    if not report.is_file() or not plan.is_file():
        return {}
    from clipflow.editing.project.script_render import is_script_render

    # A script may replace a render while the previous project plan still exists.
    if is_script_render(video):
        return {}
    try:
        if any(p.is_symlink() or p.stat().st_size > 16_777_216 for p in (report, plan)):
            return {}
        meta = json.loads(report.read_text(encoding="utf8"))
        if meta["start"] or meta["end"] != meta["total"] or Path(meta["output"]).name != video.name:
            return {}
        data = json.loads(plan.read_text(encoding="utf8"))
        fps = data["fps"]
        from clipflow.core.contracts.plan import EditPlan
        from clipflow.picture.rendering.frame_timeline import timeline_video_parts

        edit = EditPlan.model_validate(data["edit"])
        parts, total = timeline_video_parts(edit, fps)
        if total != meta["total"]:
            return {}
        segments, start = [], 0
        for part in parts:
            end = start + part.frame_count
            if part.input_index is not None and not edit.transitions:
                clip = edit.clips[part.input_index]
                if clip.time_map is None:
                    segments.append(dict(first=start, stop=end, source=clip.asset_path,
                                         origin=clip.source_start, step=clip.speed / fps))
            start = end
        return dict(segments=segments, frames=total, fps=fps)
    except (OSError, ValueError, LookupError, TypeError, AttributeError, ArithmeticError):
        return {}


def save_navigation(source: Path, snapshot: Path) -> None:
    """Keep source links for review notes beside the snapshot."""
    info = navigation(source)
    if info.get("segments"):
        write_json_atomic(snapshot.parent / f".anchors-{revision_key(snapshot)}.json", info)


def read_navigation(snapshot: Path) -> dict:
    """Read note anchors, including those stored with markers in older versions."""
    key = revision_key(snapshot)
    path = snapshot.parent / f".anchors-{key}.json"
    try:
        if not path.exists():
            path = snapshot.parent / f".cuts-{key}.json"
        if path.is_file() and not path.is_symlink() and path.stat().st_size <= 16_777_216:
            info = json.loads(path.read_text(encoding="utf8"))
            if isinstance(info, dict) and info.get("segments"):
                return {k: info[k] for k in ("segments", "frames", "fps")}
    except (OSError, ValueError, KeyError):
        pass
    return {}


def anchor(info, first, last):
    """Map a point or inclusive range only when contained in a single linear shot."""
    for shot in info.get("segments", []):
        if shot["first"] <= first <= last < shot["stop"]:
            start = shot["origin"] + (first - shot["first"]) * shot["step"]
            return dict(source=shot["source"], start=start, end=start + (last - first) * shot["step"])


def locate(info, mark):
    """Suggest a target only for one unambiguous source match. Never rewrite the original."""
    if not mark:
        return None
    matches = []
    for shot in info.get("segments", []):
        if shot["source"] != mark["source"] or shot["step"] <= 0:
            continue
        start, end = [shot["first"] + round((mark[key] - shot["origin"]) / shot["step"])
                      for key in ("start", "end")]
        if shot["first"] <= start <= end < shot["stop"]:
            matches.append(dict(frame=start, end_frame=end))
    return matches[0] if len(matches) == 1 else None


def _open(folder):
    path = folder / DB
    if path.is_symlink():
        raise ValueError("Invalid feedback store")
    db = sqlite3.connect(path, timeout=2)
    db.row_factory = sqlite3.Row
    return db


def add(folder, revision, text, first, last, seconds, end_seconds, info, *, session=None, sketch=None):
    """Add a user note to a revision of `session` (None: the agent's current one). Frames are zero-based and inclusive.

    Args:
        sketch: The user's drawing on one frame of the revision; see `clipflow.live.review.sketch.check`.
    """
    if not text.strip() or len(text) > 2000:
        raise ValueError("Enter a comment of 1 to 2000 characters.")
    if revision not in session_files(folder, session) or not 0 <= first <= last or not 0 <= seconds <= end_seconds:
        raise ValueError("Invalid revision or range")
    sketch = check(sketch) if sketch else None
    key = uuid.uuid4().hex
    with closing(_open(folder)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS notes (
            id TEXT PRIMARY KEY, revision TEXT, frame INTEGER, end_frame INTEGER,
            seconds REAL, end_seconds REAL, text TEXT, anchor TEXT,
            status TEXT, reply TEXT, updated REAL, version INTEGER)""")
        db.execute("INSERT INTO notes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                   (key, revision, first, last, seconds, end_seconds, text.strip(),
                    json.dumps(anchor(info, first, last)), "pending", "", time.time(), 1))
        if sketch:
            db.execute("CREATE TABLE IF NOT EXISTS sketches (note TEXT PRIMARY KEY, drawing TEXT)")
            db.execute("INSERT INTO sketches VALUES (?,?)", (key, json.dumps(sketch)))
    return key


def notes(folder, *, include_resolved=True, info=None, session=None):
    """Return notes from one session only (None: the agent's current one), including their original file names."""
    if not (folder / DB).is_file():
        return []
    files = session_files(folder, session)
    rows = []
    with closing(_open(folder)) as db:
        drawings = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='sketches'").fetchone():
            drawings = dict(db.execute("SELECT note, drawing FROM sketches").fetchall())
        # Creation order keeps offset pages stable while replies update notes.
        for row in db.execute("SELECT * FROM notes ORDER BY rowid"):
            if row["revision"] not in files or (not include_resolved and row["status"] == "resolved"):
                continue
            item = dict(row)
            item["video"] = files[row["revision"]].name
            item["anchor"] = json.loads(item["anchor"])
            if item["id"] in drawings:
                item["sketch"] = json.loads(drawings[item["id"]])
            if info is not None:
                item["suggestion"] = locate(info, item["anchor"])
            rows.append(item)
    return rows


def states(folder) -> list[tuple[str, str]]:
    """Return `(revision, status)` of every note in the folder, whichever session it belongs to."""
    if not (folder / DB).is_file():
        return []
    with closing(_open(folder)) as db:
        return [(row["revision"], row["status"]) for row in db.execute("SELECT revision, status FROM notes")]


def update(folder, key, version, status, reply=None, *, user=False, session=None):
    """Apply a version-checked decision. Only a viewer may resolve or reopen a note."""
    if user:
        if status not in ("resolved", "pending") or reply is not None:
            raise ValueError("Invalid viewer decision")
    elif status not in AGENT_STATES or not reply or not reply.strip() or len(reply) > 1000:
        raise ValueError("Supply a brief reply and an agent status.")
    item = next((n for n in notes(folder, session=session) if n["id"] == key), None)
    if not item or (not user and item["status"] == "resolved"):
        raise ValueError("No active comment for this request")
    with closing(_open(folder)) as db, db:
        result = db.execute("""UPDATE notes SET status=?, reply=coalesce(?,reply), updated=?, version=version+1
                               WHERE id=? AND version=?""", (status, reply, time.time(), key, version))
        if result.rowcount != 1:
            raise ValueError("Comment changed. Refresh before responding.")
        if not user:
            # Agents reply after publishing their fix, so the newest revision is the one that answers.
            newest = next(reversed(session_files(folder)), None)
            db.execute("CREATE TABLE IF NOT EXISTS answers (note TEXT, revision TEXT, status TEXT, at REAL)")
            db.execute("INSERT INTO answers VALUES (?,?,?,?)", (key, newest, status, time.time()))


def forget(folder: Path, revisions: list[str]) -> None:
    """Erase the notes of deleted revisions, with their drawings and logged replies."""
    if not (folder / DB).is_file():
        return
    with closing(_open(folder)) as db, db:
        found = [row["id"] for row in db.execute("SELECT id, revision FROM notes") if row["revision"] in revisions]
        kept = {row["name"] for row in db.execute("SELECT name FROM sqlite_master")}
        for table, column in (("notes", "id"), ("sketches", "note"), ("answers", "note")):
            if table in kept:
                db.executemany(f"DELETE FROM {table} WHERE {column}=?", [(key,) for key in found])


def answered(folder: Path, session: Optional[str] = None) -> dict[str, str]:
    """Map each replied note to the revision that answered it, for the viewer only.

    Replies logged before the answers table existed fall back to the newest later revision
    published before the reply. A viewer's resolve moves `updated`, so those may stay unlinked.
    """
    if not (folder / DB).is_file():
        return {}
    files = session_files(folder, session)
    order = list(files)
    result = {}
    with closing(_open(folder)) as db:
        logged = {}
        if db.execute("SELECT 1 FROM sqlite_master WHERE name='answers'").fetchone():
            for row in db.execute("SELECT note, revision FROM answers WHERE status != 'in_progress' ORDER BY rowid"):
                logged[row["note"]] = row["revision"]
        for note in notes(folder, session=session):
            if note["id"] in logged:
                if logged[note["id"]] in files and logged[note["id"]] != note["revision"]:
                    result[note["id"]] = logged[note["id"]]
                continue
            if note["status"] not in ("addressed", "needs_review") or not note["reply"]:
                continue
            later = order[order.index(note["revision"]) + 1:]
            try:
                fitting = [key for key in later if files[key].stat().st_mtime <= note["updated"]]
            except OSError:
                continue
            if fitting:
                result[note["id"]] = fitting[-1]
    return result
