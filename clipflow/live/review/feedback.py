"""Keep user review notes on immutable Live revisions, independently of the agent cursor."""

import json
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path
from typing import Optional

from clipflow.live.edits.versions import session_files
from clipflow.live.review.sketch import check

DB = ".feedback.sqlite3"
AGENT_STATES = ("in_progress", "addressed", "needs_review")
_COLUMNS = "id, revision, frame, end_frame, seconds, end_seconds, text, status, reply, updated, version"


def _open(folder: Path) -> sqlite3.Connection:
    path = folder / DB
    if path.is_symlink():
        raise ValueError("Invalid feedback store")
    db = sqlite3.connect(path, timeout=2)
    db.row_factory = sqlite3.Row
    return db


def add(folder: Path, revision: str, text: str, first: int, last: int, seconds: float, end_seconds: float, *,
        session: Optional[str] = None, sketch: Optional[dict] = None) -> str:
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
            seconds REAL, end_seconds REAL, text TEXT,
            status TEXT, reply TEXT, updated REAL, version INTEGER)""")
        db.execute(f"INSERT INTO notes ({_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   (key, revision, first, last, seconds, end_seconds, text.strip(), "pending", "", time.time(), 1))
        if sketch:
            db.execute("CREATE TABLE IF NOT EXISTS sketches (note TEXT PRIMARY KEY, drawing TEXT)")
            db.execute("INSERT INTO sketches VALUES (?,?)", (key, json.dumps(sketch)))
    return key


def notes(folder: Path, *, include_resolved: bool = True, session: Optional[str] = None) -> list[dict]:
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
        for row in db.execute(f"SELECT {_COLUMNS} FROM notes ORDER BY rowid"):
            if row["revision"] not in files or (not include_resolved and row["status"] == "resolved"):
                continue
            item = dict(row)
            item["video"] = files[row["revision"]].name
            if item["id"] in drawings:
                item["sketch"] = json.loads(drawings[item["id"]])
            rows.append(item)
    return rows


def states(folder: Path) -> list[tuple[str, str]]:
    """Return `(revision, status)` of every note in the folder, whichever session it belongs to."""
    if not (folder / DB).is_file():
        return []
    with closing(_open(folder)) as db:
        return [(row["revision"], row["status"]) for row in db.execute("SELECT revision, status FROM notes")]


def update(folder: Path, key: str, version: Optional[int], status: Optional[str], reply: Optional[str] = None, *,
           user: bool = False, session: Optional[str] = None) -> None:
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
    """Map each replied note to the later revision that answered it, for the viewer only."""
    if not (folder / DB).is_file():
        return {}
    files = session_files(folder, session)
    with closing(_open(folder)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE name='answers'").fetchone():
            return {}
        rows = db.execute("SELECT note, answers.revision, notes.revision AS written FROM answers JOIN notes ON id = note "
                          "WHERE answers.status != 'in_progress' ORDER BY answers.rowid")
        latest = {row["note"]: row for row in rows}
    return {key: row["revision"] for key, row in latest.items()
            if row["revision"] in files and row["written"] in files and row["revision"] != row["written"]}
