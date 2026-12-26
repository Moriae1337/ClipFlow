"""Read what the agent said about each published Live version from its edit workflow journal.

These are the agent's own words, kept apart from the change list ClipFlow computes from plans and
pictures. The journal is read only; a version is matched through the `.origin` link written when
it was published, so a render changed since then is not matched.
"""

import json
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

from clipflow.live.activity import revision_key
from clipflow.live.versions import session_files

MADE = ("rendered", "compared")  # Outcomes that produce the version they name as `after`.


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


def _journals(root: Path) -> list[Path]:
    """Journals that may describe this project: its own, then those of the workspaces that contain it.

    An agent connected at a parent folder (such as the repository) keeps one journal there and names the
    project with `live_project` or through the renders it published here.
    """
    found = []
    for base in (root, *root.parents):
        journal = base / "output" / "mcp" / "visual-reviews.sqlite3"
        if journal.is_file() and not journal.is_symlink():
            found.append(journal)
    return found


def _belongs(state: dict, workspace: Path, root: Path, folder: Path, current: set[str]) -> bool:
    """Whether a run worked on this Live session: it names the project or touched one of its versions.

    A Live folder keeps earlier sessions too, and a workspace journal holds runs of other projects, so a
    run counts only through `live_project` or a step linked to a version of the current session.
    """
    project = (state.get("direction") or {}).get("live_project")
    if project:
        try:
            if (workspace / project).resolve() != root.resolve():
                return False
        except OSError:
            return False
        if workspace != root:
            return True
    return any(_snapshot(workspace, folder, step.get(side)) in current
               for step in state.get("history") or [] for side in ("after", "before"))


def steps(folder: Path, session: Optional[str] = None) -> list[dict]:
    """Every workflow step the agent journaled for this project, in run order then step order.

    Args:
        folder: The Live folder, `<project>/output/live`. Runs come from the project's own journal and from
            journals of workspaces that contain it (`_journals`), kept when `_belongs` says they
            worked on the session.
        session: The session to read; None is the one the agent works in now.

    Returns:
        Items as in `reasons`, plus `run` (a short run label, None for a `published` step that
        `_with_publications` adds for a version with no journaled step), `version` (the published
        snapshot key the step produced or looked at, or None), `seconds` (times named in its words) and
        `frames` (frames its critique names, on that version) and `published` (whether its result was
        published).
    """
    root = folder.parent.parent
    found: list[dict] = []
    number = 0
    try:
        current = {revision_key(path) for path in session_files(folder, session).values()}
    except OSError:
        return found
    for journal in _journals(root):
        workspace = journal.parent.parent.parent
        try:
            with closing(sqlite3.connect(f"{journal.resolve().as_uri()}?mode=ro", uri=True)) as db:
                tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "edit_runs" not in tables:
                    continue
                intents = {}
                if "trials" in tables:
                    for key, request in db.execute("SELECT id, request FROM trials"):
                        try:
                            intents[key] = json.loads(request).get("intent")
                        except (ValueError, AttributeError):
                            pass
                for (state,) in db.execute("SELECT state FROM edit_runs ORDER BY rowid"):
                    state = json.loads(state)
                    if not _belongs(state, workspace, root, folder, current):
                        continue
                    number += 1
                    found.extend(_run_steps(state, number, workspace, folder, intents))
        except (sqlite3.Error, ValueError, TypeError, AttributeError):
            continue
    return _with_publications(found, folder, session)


def _run_steps(state: dict, number: int, workspace: Path, folder: Path, intents: dict) -> list[dict]:
    found = []
    for step in state.get("history") or []:
        made = step.get("outcome") in MADE and step.get("after") != step.get("before")
        after = _snapshot(workspace, folder, step.get("after"))
        # A check names the version it looked at; a render with no published result has none.
        key = after or (None if made else _snapshot(workspace, folder, step.get("before")))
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
    return found


def _published_step(folder: Path, key: str, path: Path, why: Optional[str], replies: list[str]) -> dict:
    """A step for a published version: its description, or what ClipFlow saw when nothing describes it."""
    name = path.stem.rsplit("-tmp", 1)[0]
    try:
        when = time.strftime("%d.%m %H:%M", time.localtime(path.stat().st_mtime))
    except OSError:
        when = "earlier"
    named = "" if name == "preview" else f" {name}"
    text = why or f"Published{named} at {when} with no description; the agent journaled no step for this version."
    seconds = []
    try:
        cue = json.loads((folder / f".agent-{key}.json").read_text(encoding="utf8"))
        if cue.get("note") and not why:
            text += f" The agent last looked at {cue['seconds']:.2f}s ({cue.get('action') or 'review'}): {cue['note']}"
            seconds = [float(cue["seconds"])]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    item: dict[str, Any] = dict(kind="published", stage="published", outcome="described" if why else None, text=text, run=None,
                version=key, seconds=mentioned_seconds(why) if why else seconds, frames=[], published=True)
    if replies:
        item["notes"] = replies
    return item


def _with_publications(found: list[dict], folder: Path, session: Optional[str] = None) -> list[dict]:
    """Give every version of the session a step for its description, in version order.

    A described version starts with its description. One with neither a description nor a journaled step
    still gets a step with the agent's last cue on it and the note replies it answered.
    """
    from clipflow.live import feedback as live_feedback

    try:
        files = session_files(folder, session)
        keys = {url: revision_key(path) for url, path in files.items()}
    except OSError:
        return found
    order = {key: index for index, key in enumerate(keys.values())}
    described = {step["version"] for step in found}
    replies: dict[str, list[str]] = {}
    try:
        answered = live_feedback.answered(folder, session)
        for note in live_feedback.notes(folder, session=session):
            url = answered.get(note["id"])
            if url in keys and note.get("reply"):
                replies.setdefault(keys[url], []).append(f"Your note \u201c{note['text'][:80]}\u201d: {note['reply']}")
    except (OSError, ValueError, sqlite3.Error):
        pass
    from clipflow.live.descriptions import read

    result = list(found)
    for url, path in files.items():
        key = keys[url]
        why = read(path)
        if key in described and not why:
            continue
        step = _published_step(folder, key, path, why, replies.get(key, []))
        # Before the version's own journaled steps, or the first step on a later version.
        at = next((i for i, other in enumerate(result)
                   if order.get(other["version"], -1) >= order[key] and other["kind"] != "published"
                   and (other["version"] == key or order.get(other["version"], -1) > order[key])),
                  len(result))
        result.insert(at, step)
    return result


def reasons(folder: Path, session: Optional[str] = None) -> dict[str, list[dict]]:
    """Agent statements per published snapshot key, oldest first.

    Args:
        folder: The Live folder, `<workspace>/output/live`.

    Returns:
        Items with `kind` ("made": why the agent produced this version, or "checked": what it reviewed on
        it), `stage`, `outcome`, `text` (its observation), and optional `intent`, `focus` and
        `notes`.
    """
    found: dict[str, list[dict]] = {}
    for step in steps(folder, session):
        if step["published"] and step["kind"] != "published":
            item = {k: v for k, v in step.items() if k not in ("run", "version", "seconds", "frames", "published")}
            found.setdefault(step["version"], []).append(item)
    return found
