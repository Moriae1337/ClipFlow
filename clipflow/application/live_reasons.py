"""Read what the agent said about each published Live version from its edit workflow journal.

These are the agent's own words, kept apart from the change list ClipFlow computes from plans and
pictures. The journal is read only; a version is matched through the ``.origin`` link written when
it was published, so a render changed since then is not matched.
"""

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Optional

from clipflow.application.live_activity import revision_key

MADE = ("rendered", "compared")  # Outcomes that produce the version they name as ``after``.


def _snapshot(root: Path, folder: Path, relative: Optional[str]) -> Optional[str]:
    """The published snapshot key for a workspace-relative render path, or None."""
    if not relative:
        return None
    try:
        path = (root / relative).resolve()
        if root.resolve() not in path.parents:
            return None
        origin = folder / f".origin-{revision_key(path)}.json"
        if origin.is_file() and not origin.is_symlink():
            key = json.loads(origin.read_text(encoding="utf8"))
            return key if isinstance(key, str) else None
    except (OSError, ValueError):
        pass
    return None


def _critique_text(critique) -> list[str]:
    notes = critique if isinstance(critique, list) else [critique] if critique else []
    lines = []
    for note in notes:
        if isinstance(note, str):
            lines.append(note)
        elif isinstance(note, dict):
            text = " ".join(str(note[k]) for k in ("note", "change", "check") if note.get(k))
            if text:
                lines.append(text + (f" (F{note['frame']})" if note.get("frame") is not None else ""))
    return lines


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
            found.extend(float(n) for n in numbers if float(n) not in found)
    return found


def steps(folder: Path) -> list[dict]:
    """Every workflow step the agent journaled, in run order then step order.

    :param folder: The Live folder, ``<workspace>/output/live``.
    :returns: Items as in :func:`reasons`, plus ``run`` (a short run label), ``version`` (the published
        snapshot key the step produced or looked at, or None), ``seconds`` (times named in its words) and
        ``frames`` (frames its critique names, on that version) and ``published`` (whether its result
        was published).
    """
    root = folder.parent.parent
    journal = root / "output" / "mcp" / "visual-reviews.sqlite3"
    if not journal.is_file() or journal.is_symlink():
        return []
    found: list[dict] = []
    try:
        with closing(sqlite3.connect(f"{journal.resolve().as_uri()}?mode=ro", uri=True)) as db:
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "edit_runs" not in tables:
                return []
            intents = {}
            if "trials" in tables:
                for key, request in db.execute("SELECT id, request FROM trials"):
                    try:
                        intents[key] = json.loads(request).get("intent")
                    except (ValueError, AttributeError):
                        pass
            for number, (state,) in enumerate(db.execute("SELECT state FROM edit_runs ORDER BY rowid"), 1):
                for step in json.loads(state).get("history") or []:
                    made = step.get("outcome") in MADE and step.get("after") != step.get("before")
                    after = _snapshot(root, folder, step.get("after"))
                    # A check names the version it looked at; a render with no published result has none.
                    key = after or (None if made else _snapshot(root, folder, step.get("before")))
                    item = dict(kind="made" if made else "checked", stage=step.get("stage"),
                                outcome=step.get("outcome"), text=step.get("observation") or "")
                    if step.get("comparison") and intents.get(step["comparison"]):
                        item["intent"] = intents[step["comparison"]]
                    if step.get("focus"):
                        item["focus"] = step["focus"]
                    notes = _critique_text(step.get("critique"))
                    if notes:
                        item["notes"] = notes
                    critique = step.get("critique") if isinstance(step.get("critique"), list) else []
                    frames = [n["frame"] for n in critique if isinstance(n, dict) and isinstance(n.get("frame"), int)]
                    found.append(dict(item, run=number, version=key, seconds=mentioned_seconds(item["text"]),
                                      frames=frames, published=after is not None))
    except (sqlite3.Error, ValueError, TypeError, AttributeError):
        return found
    return found


def reasons(folder: Path) -> dict[str, list[dict]]:
    """Agent statements per published snapshot key, oldest first.

    :param folder: The Live folder, ``<workspace>/output/live``.
    :returns: Items with ``kind`` ("made": why the agent produced this version, or "checked": what it
        reviewed on it), ``stage``, ``outcome``, ``text`` (its observation), and optional ``intent``,
        ``focus`` and ``notes``.
    """
    found: dict[str, list[dict]] = {}
    for step in steps(folder):
        if step["published"]:
            item = {k: v for k, v in step.items() if k not in ("run", "version", "seconds", "frames", "published")}
            found.setdefault(step["version"], []).append(item)
    return found
