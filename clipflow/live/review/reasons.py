"""Build a replay entry for each published Live version."""

import json
import re
import sqlite3
from pathlib import Path
from typing import Optional

from clipflow.live.edits.identity import revision_key
from clipflow.live.edits.versions import session_files
from clipflow.live.review import descriptions, feedback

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
    """Read descriptions, cue times and comment replies in publication order."""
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
        if text:
            seconds = mentioned_seconds(text)
        else:
            text, seconds = _cue(path, key)
        result.append(dict(version=key, text=text, seconds=seconds, notes=replies.get(url, [])))
    return result


def _cue(path: Path, key: str) -> tuple[str, list[float]]:
    """Use the last activity marker for a version awaiting a description."""
    try:
        cue = json.loads((path.parent / f".agent-{key}.json").read_text(encoding="utf8"))
        if isinstance(cue, dict) and cue.get("note"):
            name = path.stem.rsplit("-tmp", 1)[0]
            text = (f"{name}: " if name != "preview" else "") + str(cue["note"])
            return text, [float(cue["seconds"])]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return "", []
